"""
คำนวณ cosine similarity ของทุกคู่ (img1, img2) ใน CSV (เช่น val_pairs.csv)
แล้วเขียนกลับเป็นไฟล์ CSV เดิม + คอลัมน์ "sim" ต่อท้าย

ใช้ Encoder ตัวเดียวกับที่เทรน (backbone จาก config.yaml + checkpoint ที่ระบุ)
โหลดภาพผ่าน build_transforms(split="test") เหมือน eval/test_inference เพื่อให้ผลตรงกัน

รันทีละ fold (checkpoint/csv/output เป็น path ธรรมดา):
    python scripts/compute_pair_similarity.py \
        --config configs/config.yaml \
        --checkpoint outputs/checkpoints/best_resnet50_fold1_triplet.pt \
        --csv val_pairs.csv \
        --output val_pairs_with_sim.csv

รันวนทุก fold ในคำสั่งเดียว (เหมือน eval.py --fold_mode all) — ใช้ {fold} ใน checkpoint/csv/output
แล้วให้ script แทนที่เลข fold ให้อัตโนมัติ (รองรับ {backbone}, {loss} ด้วยเช่นกัน):
    python scripts/compute_pair_similarity.py \
        --config configs/config.yaml \
        --checkpoint "outputs/checkpoints/best_{backbone}_fold{fold}_{loss}.pt" \
        --csv "Process/8_Models/ResNet-50/readydata_preprocessed/both/fold{fold}/val_pairs.csv" \
        --output "outputs/eval_results/val_pairs_with_sim_fold{fold}.csv" \
        --fold_mode all
"""
import sys
import os
import argparse
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.getcwd())

from src.config import load_config
from src.data.dataset import build_transforms
from src.models.encoder import build_encoder


def _resolve_path(path: str) -> str:
    # เหมือน PairCSVDataset._load — เติม prefix ถ้ายังไม่ได้เป็น absolute path ของเครื่องเทรน
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(os.environ.get("PROCESS_ROOT", "Process"))), path)
    return path


class PairSimDataset(Dataset):
    """อ่านแค่ img1/img2 จาก CSV เพื่อเอาไป encode (ไม่สนใจ label ตอนนี้)"""

    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def _load(self, path: str):
        img = Image.open(_resolve_path(path)).convert("RGB")
        return self.transform(img)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img1 = self._load(row["img1"])
        img2 = self._load(row["img2"])
        return img1, img2


def load_model(cfg, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_encoder(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def compute_sims(model, loader, device):
    """คืนค่า list ของ cosine similarity เรียงตามลำดับแถวเดิมของ CSV
    (embedding ถูก L2-normalize อยู่แล้วใน Encoder.forward -> cosine sim = dot product ตรงๆ)"""
    all_sims = []
    for img1, img2 in loader:
        img1 = img1.to(device)
        img2 = img2.to(device)

        emb1 = model(img1, normalize=True)
        emb2 = model(img2, normalize=True)

        sims = (emb1 * emb2).sum(dim=1)  # dot product ของ vector ที่ normalize แล้ว = cosine similarity
        all_sims.extend(sims.cpu().tolist())
    return all_sims


def _fill_pattern(pattern: str, fold: int, cfg) -> str:
    """แทนที่ {fold}/{backbone}/{loss} ใน path pattern เดียวกับที่ eval.py ทำกับ --checkpoint"""
    return (pattern
            .replace("{fold}", str(fold))
            .replace("{backbone}", str(cfg.model.backbone))
            .replace("{loss}", str(cfg.loss.type)))


def run_one_fold(cfg, checkpoint_path: str, csv_path: str, output_path: str,
                  batch_size: int, num_workers: int, device, fold=None):
    tag = f"[FOLD {fold}] " if fold is not None else ""
    print(f"\n{tag}checkpoint: {checkpoint_path}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"ไม่พบ checkpoint: {checkpoint_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"ไม่พบไฟล์ CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {"img1", "img2"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV {csv_path} ขาดคอลัมน์: {missing}")

    print(f"[INFO] {tag}โหลด {len(df)} คู่จาก {csv_path}")

    model = load_model(cfg, checkpoint_path, device)
    transform = build_transforms(cfg, split="test")  # ไม่ augment ตอนคำนวณ sim จริง

    dataset = PairSimDataset(df, transform)
    # shuffle ต้องเป็น False เสมอ ไม่งั้นลำดับ sim ที่ได้จะไม่ตรงกับแถวเดิมของ df
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"[INFO] {tag}กำลังคำนวณ similarity (backbone={cfg.model.backbone}, device={device}, "
          f"batch_size={batch_size}) ...")
    sims = compute_sims(model, loader, device)

    assert len(sims) == len(df), (
        f"จำนวน similarity ที่ได้ ({len(sims)}) ไม่ตรงกับจำนวนแถวใน CSV ({len(df)})"
    )

    df["sim"] = sims

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] {tag}บันทึกผลลัพธ์ -> {output_path}")
    print(f"[INFO] {tag}sim: min={df['sim'].min():.4f}  max={df['sim'].max():.4f}  mean={df['sim'].mean():.4f}")

    if "label" in df.columns:
        pos_mean = df.loc[df["label"] == 1, "sim"].mean()
        neg_mean = df.loc[df["label"] == 0, "sim"].mean()
        print(f"[INFO] {tag}sim mean แยกตาม label -> positive(1)={pos_mean:.4f}  negative(0)={neg_mean:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True,
                         help="path checkpoint เดียว หรือ pattern ที่มี {fold}/{backbone}/{loss} เช่น "
                              "'outputs/checkpoints/best_{backbone}_fold{fold}_{loss}.pt' "
                              "(ต้องใส่ {fold} ถ้าจะใช้ --fold_mode all)")
    parser.add_argument("--csv", type=str, required=True,
                         help="ไฟล์ CSV ที่มีคอลัมน์ img1, img2 (เช่น val_pairs.csv) — รองรับ {fold} เช่นกัน")
    parser.add_argument("--output", type=str, default=None,
                         help="path ไฟล์ output (รองรับ {fold}) — ถ้าไม่ระบุ จะเซฟเป็น <ชื่อเดิม>_with_sim.csv "
                              "(หรือ <ชื่อเดิม>_with_sim_fold{fold}.csv ตอน fold_mode=all)")
    parser.add_argument("--fold", type=int, default=None,
                         help="ถ้าไม่ระบุ ใช้ active_fold จาก config (ใช้ได้เฉพาะตอน fold_mode=single)")
    parser.add_argument("--fold_mode", type=str, default=None, choices=["single", "all"],
                         help="single = รันเฉพาะ 1 fold, all = วนรันทุก fold (1..data.num_folds) "
                              "ถ้าไม่ระบุ จะใช้ค่าจาก config train.fold_mode")
    parser.add_argument("--batch_size", type=int, default=None, help="ถ้าไม่ระบุ ใช้ eval.batch_size จาก config")
    parser.add_argument("--num_workers", type=int, default=None, help="ถ้าไม่ระบุ ใช้ data.num_workers จาก config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")

    batch_size = args.batch_size if args.batch_size is not None else cfg.eval.batch_size
    num_workers = args.num_workers if args.num_workers is not None else cfg.data.num_workers

    fold_mode = args.fold_mode if args.fold_mode is not None else cfg.train.fold_mode

    def _default_output(csv_path: str, fold=None) -> str:
        base, ext = os.path.splitext(csv_path)
        return f"{base}_with_sim{ext}" if fold is None else f"{base}_with_sim_fold{fold}{ext}"

    if fold_mode == "all":
        if "{fold}" not in args.checkpoint or "{fold}" not in args.csv:
            raise ValueError(
                "--fold_mode all ต้องใช้ทั้ง --checkpoint และ --csv เป็น pattern ที่มี '{fold}' อยู่ "
                "เพื่อให้ระบบแทนที่เลข fold 1..%d ให้อัตโนมัติ" % cfg.data.num_folds
            )
        folds = list(range(1, cfg.data.num_folds + 1))
        print(f"[INFO] fold_mode=all -> รันทุก fold: {folds}")
        for fold in folds:
            ckpt_path = _fill_pattern(args.checkpoint, fold, cfg)
            csv_path = _fill_pattern(args.csv, fold, cfg)
            output_path = (_fill_pattern(args.output, fold, cfg) if args.output
                            else _default_output(csv_path, fold))
            run_one_fold(cfg, ckpt_path, csv_path, output_path, batch_size, num_workers, device, fold=fold)
    else:
        fold = args.fold if args.fold is not None else cfg.train.active_fold
        ckpt_path = _fill_pattern(args.checkpoint, fold, cfg)
        csv_path = _fill_pattern(args.csv, fold, cfg)
        output_path = (_fill_pattern(args.output, fold, cfg) if args.output
                        else _default_output(csv_path))
        run_one_fold(cfg, ckpt_path, csv_path, output_path, batch_size, num_workers, device)


if __name__ == "__main__":
    main()
