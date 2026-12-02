"""
Training loop: schedule, AMP, early stopping, checkpoint saving
"""
import os
import json
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import to_plain_dict
from src.data.dataset import FoldImageDataset
from src.data.sampler import PKSampler
from src.data.csv_dataset import build_csv_dataset, build_eval_dataset
from src.models.encoder import build_encoder
from src.losses import build_loss
from src.engine.metrics import classification_metrics, retrieval_metrics, format_report


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(cfg, model):
    if cfg.train.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                  weight_decay=cfg.train.weight_decay)
    elif cfg.train.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.train.lr,
                                weight_decay=cfg.train.weight_decay, momentum=0.9)
    raise ValueError(f"ไม่รู้จัก optimizer: {cfg.train.optimizer}")


def build_scheduler(cfg, optimizer, steps_per_epoch):
    total_steps = steps_per_epoch * cfg.train.epochs
    if cfg.train.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    elif cfg.train.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(total_steps // 3, 1), gamma=0.1)
    return None


@torch.no_grad()
def extract_embeddings(model, loader, device, measure_latency: bool = False, return_paths: bool = False):
    """
    measure_latency=True: วัด latency ของ forward pass ต่อ batch เพิ่มเติม
    return_paths=True: เก็บ path ของแต่ละภาพไว้ด้วย (ใช้ตอน build_index เพื่อโชว์ path จริงตอน inference)
    คืนค่า (embeddings, labels) ปกติ, เพิ่ม paths ต่อท้ายถ้า return_paths=True,
    เพิ่ม latency_report ต่อท้ายถ้า measure_latency=True (ลำดับ: embeddings, labels, [paths], [latency_report])
    """
    model.eval()
    all_emb, all_labels, all_paths = [], [], []
    batch_times_ms = []
    total_images = 0

    for i, (imgs, labels, paths) in enumerate(loader):
        imgs = imgs.to(device)

        if measure_latency:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()

        emb = model(imgs, normalize=True)

        if measure_latency:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.time() - t0) * 1000
            if i > 0:  # ตัด batch แรกทิ้ง (ถือเป็น warmup ของ cuDNN autotune)
                batch_times_ms.append(elapsed_ms)
                total_images += imgs.size(0)

        all_emb.append(emb.cpu().numpy())
        all_labels.append(labels.numpy())
        if return_paths:
            all_paths.extend(list(paths))

    embeddings = np.concatenate(all_emb)
    labels_out = np.concatenate(all_labels)

    result = [embeddings, labels_out]
    if return_paths:
        result.append(np.array(all_paths, dtype=object))

    if not measure_latency:
        return tuple(result) if len(result) > 2 else (embeddings, labels_out)

    batch_times_ms = np.array(batch_times_ms) if batch_times_ms else np.array([0.0])
    latency_report = {
        "batch_mean_ms": float(batch_times_ms.mean()),
        "batch_p95_ms": float(np.percentile(batch_times_ms, 95)),
        "per_image_ms": float(batch_times_ms.mean() / max(loader.batch_size, 1)),
        "throughput_images_per_sec": float(
            total_images / (batch_times_ms.sum() / 1000.0)
        ) if batch_times_ms.sum() > 0 else float("nan"),
        "num_batches_measured": len(batch_times_ms),
        "batch_size": loader.batch_size,
    }
    result.append(latency_report)
    return tuple(result)


def evaluate(model, loader, device, cfg):
    emb, labels = extract_embeddings(model, loader, device)
    # emb ถูก normalize มาแล้ว (model(imgs, normalize=True)) -> dot product = cosine similarity
    sim_matrix = emb @ emb.T  # (N, N)
    cls_m = classification_metrics(
        sim_matrix, labels,
        threshold=cfg.eval.fixed_threshold,
        threshold_search=cfg.eval.threshold_search,
    )
    ret_m = retrieval_metrics(sim_matrix, labels, labels, top_k=tuple(cfg.eval.top_k))
    return cls_m, ret_m


def train(cfg):
    set_seed(cfg.train.seed)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    fold = cfg.train.active_fold
    loss_type = cfg.loss.type.lower()
    use_csv = getattr(cfg.data, "use_prepared_csv", True)

    print(f"[INFO] ใช้ fold{fold} | device={device} | loss={loss_type} | use_prepared_csv={use_csv}")

    # --- Training data: จาก CSV ที่เตรียมไว้แล้ว (pairs/triplets) ---
    if use_csv:
        train_ds = build_csv_dataset(cfg, split="train")
        train_loader = DataLoader(train_ds, batch_size=cfg.train.get("csv_batch_size", 64),
                                   shuffle=True, num_workers=cfg.data.num_workers, pin_memory=True)
        print(f"[INFO] โหลด training data จาก CSV: {len(train_ds)} samples ({loss_type})")
    else:
        # fallback แบบเดิม: scan โฟลเดอร์ + PK sampler (ไม่แนะนำถ้ามี CSV พร้อมใช้แล้ว)
        train_ds = FoldImageDataset(cfg, fold_idx=fold, split="train")
        train_sampler = PKSampler(train_ds.labels, cfg.sampler.p_classes, cfg.sampler.k_samples)
        train_loader = DataLoader(train_ds, batch_sampler=train_sampler,
                                   num_workers=cfg.data.num_workers, pin_memory=True)

    # --- Validation: ต้องมี class label จริงของแต่ละภาพ (Classification+Retrieval metrics ต้องใช้)
    #     build_eval_dataset จะเลือกอัตโนมัติ: มีโฟลเดอร์ train/val/test แยกจริง (FoldImageDataset)
    #     หรือไม่มี ก็เดา class จากชื่อโฟลเดอร์แม่ใน val_pairs/val_triplets.csv แทน (CSVDerivedEvalDataset) ---
    val_ds = build_eval_dataset(cfg, split="val")
    val_loader = DataLoader(val_ds, batch_size=cfg.eval.batch_size, shuffle=False,
                             num_workers=cfg.data.num_workers, pin_memory=True)

    # --- Test: ใช้ชุดเดียวกับที่ split_dataset.py เตรียมไว้ (test_pairs.csv / test_triplets.csv
    #     ต่อ fold) ประเมินครั้งเดียวหลังเทรนเสร็จ ด้วย best checkpoint เท่านั้น (ห้ามใช้ตอน tuning) ---
    test_ds = build_eval_dataset(cfg, split="test")
    test_loader = DataLoader(test_ds, batch_size=cfg.eval.batch_size, shuffle=False,
                              num_workers=cfg.data.num_workers, pin_memory=True)

    model = build_encoder(cfg).to(device)
    criterion = build_loss(cfg)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, steps_per_epoch=len(train_loader))
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.amp)

    os.makedirs(cfg.train.ckpt_dir, exist_ok=True)
    os.makedirs(cfg.train.log_dir, exist_ok=True)
    log_path = os.path.join(cfg.train.log_dir, f"train_{cfg.model.backbone}_fold{fold}_{cfg.loss.type}.log")

    best_metric = -1.0
    patience_counter = 0

    train_start_time = time.time()

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch in train_loader:
            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=cfg.train.amp):
                if use_csv and loss_type == "triplet":
                    anchor, positive, negative = batch
                    anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
                    a_emb = model(anchor, normalize=True)
                    p_emb = model(positive, normalize=True)
                    n_emb = model(negative, normalize=True)
                    loss = criterion.forward_triplet(a_emb, p_emb, n_emb)

                elif use_csv and loss_type == "contrastive":
                    img1, img2, label = batch
                    img1, img2, label = img1.to(device), img2.to(device), label.to(device)
                    emb1 = model(img1, normalize=True)
                    emb2 = model(img2, normalize=True)
                    loss = criterion.forward_pair(emb1, emb2, label)

                else:
                    # fallback แบบเดิม: PK sampler batch + class label
                    imgs, labels, _ = batch
                    imgs, labels = imgs.to(device), labels.to(device)
                    emb = model(imgs, normalize=True)
                    loss = criterion(emb, labels)

            scaler.scale(loss).backward()
            if cfg.train.grad_clip_norm:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(len(train_loader), 1)

        cls_m, ret_m = evaluate(model, val_loader, device, cfg)
        current_metric = ret_m.get(cfg.train.save_best_metric, ret_m["mAP"])

        msg = (f"[Epoch {epoch}/{cfg.train.epochs}] loss={avg_loss:.4f} "
               f"| val_mAP={ret_m['mAP']:.2f}% val_R@1={ret_m.get('recall_at_1', float('nan')):.2f}% "
               f"| val_F1={cls_m['f1']:.2f}% | time={time.time()-t0:.1f}s"
               f" | peak_VRAM={torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0:.1f}GB")
        print(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

        ckpt_path = os.path.join(cfg.train.ckpt_dir, f"best_{cfg.model.backbone}_fold{fold}_{cfg.loss.type}.pt")

        if np.isnan(current_metric):
            # metric เป็น NaN (เช่น mAP หา valid query ไม่ได้เลยในรอบนี้) เทียบกับตัวเลขไม่ได้เลย
            # ไม่ถือว่าดีขึ้น แต่ถ้ายังไม่เคยมี checkpoint ใดๆ เลย ให้เซฟ epoch นี้ไว้ก่อนกันพลาด
            # (ไม่งั้น step build_index ต่อไปจะหา checkpoint ไม่เจอทั้ง fold)
            print(f"  [WARN] {cfg.train.save_best_metric}=NaN ที่ epoch {epoch} "
                  f"(val set อาจมีบาง class เหลือรูปเดียว ทำให้ retrieval หา query คู่ไม่ได้)")
            if not os.path.exists(ckpt_path):
                torch.save({
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "config": to_plain_dict(cfg),
                    "metric": float("nan"),
                }, ckpt_path)
                print(f"  -> ยังไม่มี checkpoint มาก่อน เซฟ epoch {epoch} ไว้ชั่วคราวที่ {ckpt_path}")
            patience_counter += 1
            if patience_counter >= cfg.train.early_stopping_patience:
                print(f"[INFO] Early stopping ที่ epoch {epoch} (ไม่ดีขึ้น {patience_counter} epochs)")
                break
        elif current_metric > best_metric:
            best_metric = current_metric
            patience_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "config": to_plain_dict(cfg),
                "metric": best_metric,
            }, ckpt_path)
            print(f"  -> บันทึก best checkpoint ({cfg.train.save_best_metric}={best_metric:.2f}) ที่ {ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= cfg.train.early_stopping_patience:
                print(f"[INFO] Early stopping ที่ epoch {epoch} (ไม่ดีขึ้น {patience_counter} epochs)")
                break

    total_train_time = time.time() - train_start_time

    print("\n=== Final Validation Report (epoch สุดท้าย) ===")
    print(format_report(cls_m, ret_m))
    print(f"[INFO] Total train time: {total_train_time:.2f} sec "
          f"({total_train_time/60:.2f} min)")

    # --- Test: โหลด best checkpoint (ไม่ใช่โมเดล epoch สุดท้าย) แล้วประเมินบน test set
    #     ครั้งเดียวหลังเทรนเสร็จ เพื่อรายงานผลบนข้อมูลที่ไม่เคยใช้ตอน train/tuning เลย ---
    best_ckpt_path = os.path.join(cfg.train.ckpt_dir, f"best_{cfg.model.backbone}_fold{fold}_{cfg.loss.type}.pt")
    if os.path.exists(best_ckpt_path):
        print(f"\n[INFO] โหลด best checkpoint สำหรับ test evaluation: {best_ckpt_path}")
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
    else:
        print(f"\n[WARN] ไม่พบ best checkpoint ที่ {best_ckpt_path} — ใช้โมเดล epoch สุดท้ายแทนสำหรับ test evaluation")

    test_start_time = time.time()
    test_cls_m, test_ret_m = evaluate(model, test_loader, device, cfg)
    total_test_time = time.time() - test_start_time

    test_report = format_report(test_cls_m, test_ret_m)
    test_report += (
        f"\nTotal train time: {total_train_time:.2f} sec ({total_train_time/60:.2f} min)"
        f"\nTotal test time: {total_test_time:.2f} sec ({total_test_time/60:.2f} min)\n"
    )

    print("\n=== Final TEST Report (best checkpoint, ชุด test ที่ไม่เคยเห็นระหว่าง train/val) ===")
    print(test_report)

    os.makedirs(cfg.eval.results_dir, exist_ok=True)
    test_txt_path = os.path.join(
        cfg.eval.results_dir, f"eval_{cfg.model.backbone}_fold{fold}_test_{cfg.loss.type}.txt"
    )
    with open(test_txt_path, "w", encoding="utf-8") as f:
        f.write(test_report)
    test_json_path = test_txt_path.replace(".txt", ".json")
    with open(test_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "classification": test_cls_m,
            "retrieval": test_ret_m,
            "total_train_time_sec": total_train_time,
            "total_test_time_sec": total_test_time,
        }, f, indent=2, ensure_ascii=False)

    # --- บันทึกเวลารวม train/test แยกไฟล์ txt เพิ่มเติม (ตามที่ร้องขอ) ---
    time_txt_path = os.path.join(
        cfg.eval.results_dir, f"time_{cfg.model.backbone}_fold{fold}_{cfg.loss.type}.txt"
    )
    with open(time_txt_path, "w", encoding="utf-8") as f:
        f.write(f"Total train time: {total_train_time:.2f} sec ({total_train_time/60:.2f} min)\n")
        f.write(f"Total test time: {total_test_time:.2f} sec ({total_test_time/60:.2f} min)\n")

    print(f"\n[INFO] บันทึกผล test -> {test_txt_path}")
    print(f"[INFO] บันทึกผล test (json) -> {test_json_path}")
    print(f"[INFO] บันทึกเวลา train/test -> {time_txt_path}")

    return model
