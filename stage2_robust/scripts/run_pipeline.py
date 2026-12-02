"""
Pipeline เดียวจบ: TRAIN -> BUILD FAISS INDEX -> TEST (inference จริงตาม diagram)
ไม่ต้องรัน 3 คำสั่งแยกกันเองอีกต่อไป

การใช้งาน:
    # เทรน + build index อย่างเดียว (ไม่มีรูป query ให้ทดสอบ)
    python scripts/run_pipeline.py

    # เทรน + build index + ทดสอบ query 1 รูปทันที
    python scripts/run_pipeline.py --query_image path/to/query.jpg --top_k 5

    # ข้ามขั้นตอน train (มี checkpoint อยู่แล้ว) ทำแค่ build index + test
    python scripts/run_pipeline.py --skip_train --checkpoint outputs/checkpoints/best_mobilenet_v2_fold1_triplet.pt --query_image path/to/query.jpg

Flow ที่รันจริง (ตรงตาม diagram: input image -> Encoder -> cosine sim กับ FAISS -> threshold/top-K -> Result):
    1) TRAIN   : src.engine.trainer.train(cfg)                      -> ได้ best checkpoint
    2) INDEX   : encode gallery split ทั้งหมด -> build_faiss_index -> save_index
    3) TEST    : encode query image -> FAISS search -> threshold filter + top-K ranking -> Result
"""
import sys
import os
import time
import argparse
import torch
from torch.utils.data import DataLoader

sys.path.append(os.getcwd())

from src.config import load_config
from src.data.csv_dataset import build_eval_dataset
from src.models.encoder import build_encoder
from src.engine.trainer import train as train_model, extract_embeddings
from src.engine.faiss_index import build_faiss_index, save_index, load_index, search, threshold_filter
from scripts.test_inference import encode_image, print_latency_report, _sync, build_result_image


def best_ckpt_path(cfg, fold: int) -> str:
    return os.path.join(
        cfg.train.ckpt_dir, f"best_{cfg.model.backbone}_fold{fold}_{cfg.loss.type}.pt"
    )


def step_train(cfg):
    print("\n" + "=" * 60)
    print("STEP 1/3 — TRAIN")
    print("=" * 60)
    t0 = time.time()
    train_model(cfg)
    elapsed = time.time() - t0
    print(f"[PIPELINE] TRAIN เสร็จแล้ว ใช้เวลา {elapsed:.2f} sec ({elapsed/60:.2f} min)")
    return elapsed


def step_build_index(cfg, checkpoint_path: str, gallery_split: str, device, fold: int):
    print("\n" + "=" * 60)
    print("STEP 2/3 — BUILD FAISS INDEX (Encoder -> embedding -> FAISS)")
    print("=" * 60)
    t0 = time.time()

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"ไม่พบ checkpoint: {checkpoint_path}\n"
            f"(ถ้าเพิ่งเทรนเสร็จ ตรวจว่า cfg.train.active_fold / cfg.model.backbone / cfg.loss.type "
            f"ตรงกับตอนเทรนจริงหรือไม่)"
        )

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_encoder(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ds = build_eval_dataset(cfg, split=gallery_split)
    loader = DataLoader(ds, batch_size=cfg.eval.batch_size, shuffle=False,
                         num_workers=cfg.data.num_workers)

    print(f"[INFO] สกัด gallery embedding จาก {len(ds)} ภาพ (split={gallery_split})...")
    emb, labels, paths = extract_embeddings(model, loader, device, return_paths=True)

    index = build_faiss_index(emb, cfg)
    save_index(index, labels, cfg, paths=paths)  # เดิมส่ง fold เกินมา -> TypeError (ฟังก์ชันอ่าน fold จาก cfg เอง)

    elapsed = time.time() - t0
    print(f"[PIPELINE] BUILD INDEX เสร็จแล้ว: {index.ntotal} vectors, dim={emb.shape[1]}, "
          f"ใช้เวลา {elapsed:.2f} sec ({elapsed/60:.2f} min)")
    return elapsed, model  # คืน model กลับไปด้วย เผื่อ step test เอาไปใช้ต่อไม่ต้องโหลดซ้ำ


def step_test(cfg, model, checkpoint_path: str, query_image: str, top_k: int,
               threshold: float, device, fold: int):
    print("\n" + "=" * 60)
    print("STEP 3/3 — TEST (input image -> Encoder -> cosine sim กับ FAISS -> threshold/top-K -> Result)")
    print("=" * 60)
    t0 = time.time()

    # model ที่ได้จาก step_build_index เป็น best checkpoint เดียวกันอยู่แล้ว ใช้ต่อได้เลย ไม่ต้องโหลดซ้ำ
    query_emb, latency_report = encode_image(model, query_image, cfg, device)

    index, gallery_labels, gallery_paths = load_index(cfg, fold)

    _sync(device)
    t_search = time.perf_counter()
    sims, idxs = search(index, query_emb, top_k=top_k)
    faiss_search_ms = (time.perf_counter() - t_search) * 1000

    filtered = threshold_filter(sims, idxs, threshold)
    kept_idxs, kept_sims = filtered[0]

    ranked_idxs = idxs[0]
    ranked_sims = sims[0]

    def describe(i):
        label = gallery_labels[i]
        path = gallery_paths[i] if gallery_paths is not None else None
        return f"path={path}  (label={label})" if path is not None else f"label={label}"

    print(f"\nQuery image: {query_image}")
    print(f"Threshold ที่ใช้: {threshold:.4f}\n")

    print(f"[Top-{top_k} Ranking]")
    for rank, (i, s) in enumerate(zip(ranked_idxs, ranked_sims), start=1):
        print(f"  #{rank}  {describe(i)}  similarity={s:.4f}")

    print(f"\n[Threshold Filtered] (similarity >= {threshold:.4f})")
    if len(kept_idxs) == 0:
        print("  ไม่พบผลลัพธ์ที่ผ่าน threshold")
    else:
        for i, s in zip(kept_idxs, kept_sims):
            print(f"  {describe(i)}  similarity={s:.4f}")

    print(f"\n[FAISS Search Latency] : {faiss_search_ms:.3f} ms (top_k={top_k}, gallery_size={index.ntotal})")
    print_latency_report(latency_report, device)

    if gallery_paths is not None:
        base = os.path.splitext(os.path.basename(query_image))[0]
        save_path = os.path.normpath(
            os.path.join(cfg.eval.results_dir, "..", "inference_results", f"result_{base}.png")
        )
        out_path = build_result_image(
            query_image, ranked_idxs, ranked_sims, gallery_paths, gallery_labels, threshold, save_path
        )
        print(f"\n[INFO] บันทึกภาพผลลัพธ์ (query + top-{top_k}) -> {out_path}")

    elapsed = time.time() - t0
    print(f"\n[PIPELINE] TEST เสร็จแล้ว ใช้เวลา {elapsed:.2f} sec ({elapsed/60:.2f} min)")
    return elapsed


def run_pipeline_for_fold(cfg, fold: int, skip_train: bool, checkpoint_override: str,
                           gallery_split: str, query_image: str, top_k: int,
                           threshold: float, device):
    cfg.train.active_fold = fold

    pipeline_t0 = time.time()
    train_elapsed = 0.0

    # --- STEP 1: TRAIN ---
    if not skip_train:
        train_elapsed = step_train(cfg)
    else:
        print("[PIPELINE] --skip_train ถูกระบุ ข้ามขั้นตอน train")

    ckpt_path = checkpoint_override if checkpoint_override else best_ckpt_path(cfg, fold)

    # --- STEP 2: BUILD FAISS INDEX ---
    index_elapsed, model = step_build_index(cfg, ckpt_path, gallery_split, device, fold)

    # --- STEP 3: TEST (optional ต้องมี query_image) ---
    test_elapsed = 0.0
    if query_image:
        test_elapsed = step_test(cfg, model, ckpt_path, query_image, top_k, threshold, device, fold)
    else:
        print("\n[PIPELINE] ไม่ได้ระบุ --query_image ข้ามขั้นตอน test "
              "(รัน scripts/test_inference.py เองทีหลังได้ โดยใช้ index ที่สร้างไว้แล้ว)")

    total_elapsed = time.time() - pipeline_t0

    print("\n" + "=" * 60)
    print(f"PIPELINE SUMMARY (fold {fold})")
    print("=" * 60)
    print(f"  Train time        : {train_elapsed:.2f} sec ({train_elapsed/60:.2f} min)")
    print(f"  Build index time  : {index_elapsed:.2f} sec ({index_elapsed/60:.2f} min)")
    print(f"  Test time         : {test_elapsed:.2f} sec ({test_elapsed/60:.2f} min)")
    print(f"  Total time        : {total_elapsed:.2f} sec ({total_elapsed/60:.2f} min)")

    os.makedirs(cfg.eval.results_dir, exist_ok=True)
    summary_path = os.path.join(
        cfg.eval.results_dir, f"pipeline_time_{cfg.model.backbone}_fold{fold}_{cfg.loss.type}.txt"
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Train time: {train_elapsed:.2f} sec ({train_elapsed/60:.2f} min)\n")
        f.write(f"Build index time: {index_elapsed:.2f} sec ({index_elapsed/60:.2f} min)\n")
        f.write(f"Test time: {test_elapsed:.2f} sec ({test_elapsed/60:.2f} min)\n")
        f.write(f"Total time: {total_elapsed:.2f} sec ({total_elapsed/60:.2f} min)\n")
    print(f"\n[INFO] บันทึกสรุปเวลา pipeline -> {summary_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--fold", type=int, default=None,
                         help="ถ้าไม่ระบุ ใช้ active_fold จาก config (ใช้ได้เฉพาะตอน fold_mode=single)")
    parser.add_argument("--fold_mode", type=str, default=None, choices=["single", "all"],
                         help="single = รันทั้ง pipeline สำหรับ 1 fold, all = วนรันทั้ง pipeline ทุก fold "
                              "(1..data.num_folds) ต่อกันในรันเดียว ถ้าไม่ระบุ จะใช้ค่าจาก config train.fold_mode")
    parser.add_argument("--skip_train", action="store_true",
                         help="ข้ามขั้นตอนเทรน (ใช้เมื่อมี checkpoint อยู่แล้ว)")
    parser.add_argument("--checkpoint", type=str, default=None,
                         help="ระบุ checkpoint เอง (ถ้าไม่ระบุ จะหาไฟล์ best_{backbone}_fold{n}_{loss}.pt ให้อัตโนมัติ "
                              "ต่อ fold — ถ้าระบุเอง และใช้ fold_mode=all checkpoint นี้จะถูกใช้ซ้ำทุก fold)")
    parser.add_argument("--gallery_split", type=str, default="train",
                         help="split ที่จะเอามาสร้าง FAISS gallery index (default: train)")
    parser.add_argument("--query_image", type=str, default=None,
                         help="path รูป query สำหรับ step test — ถ้าไม่ระบุ จะข้ามขั้นตอน test (ทำแค่ train+build_index)")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None,
                         help="ถ้าไม่ระบุ ใช้ค่าจาก config eval.fixed_threshold")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    threshold = args.threshold if args.threshold is not None else cfg.eval.fixed_threshold
    fold_mode = args.fold_mode if args.fold_mode is not None else cfg.train.fold_mode

    if fold_mode == "all":
        folds = list(range(1, cfg.data.num_folds + 1))
        print(f"[INFO] fold_mode=all -> วนรัน pipeline ทุก fold: {folds}")
        for fold in folds:
            print(f"\n{'#' * 60}\n# FOLD {fold}/{folds[-1]}\n{'#' * 60}")
            run_pipeline_for_fold(cfg, fold, args.skip_train, args.checkpoint,
                                   args.gallery_split, args.query_image, args.top_k,
                                   threshold, device)
    else:
        fold = args.fold if args.fold is not None else cfg.train.active_fold
        run_pipeline_for_fold(cfg, fold, args.skip_train, args.checkpoint,
                               args.gallery_split, args.query_image, args.top_k,
                               threshold, device)


if __name__ == "__main__":
    main()
