"""
Dataset ที่อ่านจาก CSV ที่เตรียมไว้แล้วโดย preprocess_readydata_multi.py
    - train_pairs.csv / val_pairs.csv       -> ใช้กับ Contrastive Loss
    - train_triplets.csv / val_triplets.csv -> ใช้กับ Triplet Loss

ไฟล์ CSV เก็บ path ของภาพแบบเต็ม (absolute หรือ relative ตอนสร้าง) ตรงตามที่
preprocess_readydata_multi.py เขียนไว้ (คอลัมน์ img1/img2/label สำหรับ pairs,
anchor/positive/negative สำหรับ triplets) — ไม่ต้อง map class label ใหม่
"""
import re

import pandas as pd
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

from src.data.dataset import build_transforms


AUGMENT_SUFFIX_RE = re.compile(
    r"_(?:original|hue_[mp]\d+|sat_(?:high|low)|rotate_\d+deg|blur_\d+|crop_\d+pct)$"
)


def retrieval_identity(image_path: str) -> str:
    """Return the original-image identity shared by all of its augmentations."""
    return AUGMENT_SUFFIX_RE.sub("", Path(image_path).stem)


class PairCSVDataset(Dataset):
    """สำหรับ Contrastive Loss — คืนค่า (img1_tensor, img2_tensor, label)"""

    def __init__(self, cfg, csv_path: str, split: str):
        self.cfg = cfg
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"ไม่พบไฟล์ CSV: {csv_path} — ต้องรัน preprocess_readydata_multi.py "
                f"(mode='contrastive' หรือ 'both') ก่อน"
            )
        self.df = pd.read_csv(csv_path)
        required_cols = {"img1", "img2", "label"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV {csv_path} ขาดคอลัมน์: {missing}")

        self.transform = build_transforms(cfg, split="train" if split == "train" else "test")

    def __len__(self):
        return len(self.df)

    def _load(self, path: str):
        import os
        # ตรวจสอบว่าถ้า path ไม่ใช่ absolute path ให้เติมเข้าไป (เหมือน TripletCSVDataset)
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.abspath(os.environ.get("PROCESS_ROOT", "Process"))), path)
        img = Image.open(path).convert("RGB")
        return self.transform(img)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img1 = self._load(row["img1"])
        img2 = self._load(row["img2"])
        label = int(row["label"])
        return img1, img2, label


class TripletCSVDataset(Dataset):
    """สำหรับ Triplet Loss — คืนค่า (anchor_tensor, positive_tensor, negative_tensor)"""

    def __init__(self, cfg, csv_path: str, split: str):
        self.cfg = cfg
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"ไม่พบไฟล์ CSV: {csv_path} — ต้องรัน preprocess_readydata_multi.py "
                f"(mode='triplet' หรือ 'both') ก่อน"
            )
        self.df = pd.read_csv(csv_path)
        required_cols = {"anchor", "positive", "negative"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV {csv_path} ขาดคอลัมน์: {missing}")

        self.transform = build_transforms(cfg, split="train" if split == "train" else "test")

    def __len__(self):
        return len(self.df)

    def _load(self, path):
        import os
        # ตรวจสอบว่าถ้า path ไม่ใช่ absolute path ให้เติมเข้าไป
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.abspath(os.environ.get("PROCESS_ROOT", "Process"))), path)
            
        img = Image.open(path).convert("RGB")
        return img

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 1. โหลดรูปภาพดิบ (PIL Image)
        anchor = self._load(row["anchor"])
        # ถ้ามี positive / negative ด้วย (เพราะรันแบบ triplet)
        positive = self._load(row["positive"]) 
        negative = self._load(row["negative"]) 

        # 2. ทำการ Transform เพื่อแปลง PIL Image -> Tensor (สำคัญมาก!)
        if self.transform is not None:
            anchor = self.transform(anchor)
            positive = self.transform(positive)
            negative = self.transform(negative)

        # 3. ส่งข้อมูลออกไปเป็น Tensor
        return anchor, positive, negative # หรือ return เป็น dict ตามที่โค้ดเดิมเขียนไว้


def resolve_csv_path(cfg, split: str) -> str:
    """
    คำนวณ path ของ CSV ที่จะใช้ ให้ตรงกับโครงสร้าง output จริงของ
    preprocess_readydata_multi.py คือ:
        <csv_root>/<preprocess_mode>/fold{N}/{split}_{pairs|triplets}.csv

    - csv_root         = cfg.data.csv_root (เช่น "Process/ResNet-50/readydata_preprocessed")
    - preprocess_mode   = cfg.data.csv_preprocess_mode (ค่าที่ตั้งตอนรัน preprocess_readydata_multi.py
                          เช่น "both", "triplet", หรือ "contrastive" — ต้องตรงกับตอนรันจริง)
    - fold{N}           = fold ที่ใช้เป็น validation ตอน K-fold (ตรงกับ cfg.train.active_fold, 1-indexed)
    - ชื่อไฟล์            = เลือกอัตโนมัติตาม cfg.loss.type (triplet -> *_triplets.csv, contrastive -> *_pairs.csv)
    """
    loss_type = cfg.loss.type.lower()
    fold_idx = cfg.train.active_fold
    csv_root = Path(cfg.data.csv_root)
    preprocess_mode = cfg.data.csv_preprocess_mode

    if loss_type == "triplet":
        filename = f"{split}_triplets.csv"
    elif loss_type == "contrastive":
        filename = f"{split}_pairs.csv"
    else:
        raise ValueError(f"ไม่รู้จัก loss.type: {loss_type}")

    return str(csv_root / preprocess_mode / f"fold{fold_idx}" / filename)


def build_csv_dataset(cfg, split: str):
    """สร้าง Dataset ที่เหมาะกับ loss.type ปัจจุบันโดยอัตโนมัติ"""
    csv_path = resolve_csv_path(cfg, split)
    loss_type = cfg.loss.type.lower()

    if loss_type == "triplet":
        return TripletCSVDataset(cfg, csv_path, split)
    elif loss_type == "contrastive":
        return PairCSVDataset(cfg, csv_path, split)
    else:
        raise ValueError(f"ไม่รู้จัก loss.type: {loss_type}")


class CSVDerivedEvalDataset(Dataset):
    """
    ใช้ตอน "ไม่มี" โฟลเดอร์ train/val/test แยกต่างหาก (ไม่มี class subfolder ให้ scan ตรงๆ)
    ดึงรายชื่อภาพที่ไม่ซ้ำกันจาก val_pairs.csv และ/หรือ val_triplets.csv ที่มีอยู่แล้ว
    แล้ว "เดา class label" จากชื่อโฟลเดอร์แม่ (parent directory) ของแต่ละภาพ
    เพื่อเอาไปคำนวณ Classification / Retrieval metrics (ที่ต้องมี class label จริง)

    สมมติฐาน: โครงสร้าง path ของภาพยังคงเป็น .../<class_name>/<filename> อยู่
    (แค่ไม่มี subfolder train/val/test คั่นกลางเพิ่มเข้ามาเท่านั้น)
    """

    def __init__(self, cfg, split: str = "val"):
        self.cfg = cfg
        self.transform = build_transforms(cfg, split="test")  # ไม่ augment ตอน eval

        image_paths = set()
        # ลองอ่านทั้ง pairs และ triplets csv ของ split นี้ ถ้ามีไฟล์ไหนก็เก็บภาพจากไฟล์นั้น
        for kind, cols in (("pairs", ["img1", "img2"]), ("triplets", ["anchor", "positive", "negative"])):
            csv_path = self._resolve_path_for_kind(cfg, split, kind)
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                for col in cols:
                    if col in df.columns:
                        image_paths.update(df[col].astype(str).tolist())

        if len(image_paths) == 0:
            hint = (" (หมายเหตุ: split_dataset.py ควรสร้าง test_pairs.csv/test_triplets.csv ให้ด้วย — "
                     "ตรวจสอบว่ารัน preprocess ด้วย NUM_TEST_SAMPLES > 0 และ mode ตรงกับ csv_preprocess_mode "
                     "ถ้ายังไม่มีชุด test เป็นของตัวเองจริงๆ ให้ใช้ --split val แทนชั่วคราว)"
                     if split == "test" else "")
            raise FileNotFoundError(
                f"ไม่พบ {split}_pairs.csv หรือ {split}_triplets.csv "
                f"ที่ {cfg.data.csv_root}/{cfg.data.csv_preprocess_mode}/fold{cfg.train.active_fold}/{hint}"
            )

        image_paths = sorted(image_paths)

        # เดา class จากชื่อโฟลเดอร์แม่ของแต่ละไฟล์
        # กรองไฟล์ขยะ (เช่น .ipynb_checkpoints) ที่ปนมาจาก csv ออกก่อน
        image_paths = {p for p in image_paths if ".ipynb_checkpoints" not in Path(p).parts}

        # Match only augmentations of the same original image. For example,
        # PA7_2_B(1)_original and PA7_2_B(1)_hue_m30 share one identity,
        # while PA7_1_A_hue_m30 is a different identity.
        classes = sorted({retrieval_identity(p) for p in image_paths})
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.samples = [(p, self.class_to_idx[retrieval_identity(p)]) for p in image_paths]

        print(f"[INFO] CSVDerivedEvalDataset({split}): {len(self.samples)} ภาพ, "
              f"{len(classes)} identities (แยกตามภาพต้นฉบับก่อน augmentation)")

    @staticmethod
    def _resolve_path_for_kind(cfg, split: str, kind: str) -> Path:
        csv_root = Path(cfg.data.csv_root)
        preprocess_mode = cfg.data.csv_preprocess_mode
        fold_idx = cfg.train.active_fold
        filename = f"{split}_{kind}.csv"
        return csv_root / preprocess_mode / f"fold{fold_idx}" / filename

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import os
        path, label = self.samples[idx]
        # ตรวจสอบว่าถ้า path ไม่ใช่ absolute path ให้เติมเข้าไป (เหมือน Pair/TripletCSVDataset)
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.abspath(os.environ.get("PROCESS_ROOT", "Process"))), path)
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, label, path


def build_eval_dataset(cfg, split: str = "val"):
    """
    เลือกอัตโนมัติ: ถ้า data.eval_from_csv=true (ไม่มีโฟลเดอร์ train/val/test แยก)
    ใช้ CSVDerivedEvalDataset, ถ้า false ใช้ FoldImageDataset แบบเดิม (ต้องมี class subfolder จริง)
    """
    from src.data.dataset import FoldImageDataset  # import ในนี้กันวนซ้ำ (circular import)

    eval_from_csv = getattr(cfg.data, "eval_from_csv", False)
    if eval_from_csv:
        return CSVDerivedEvalDataset(cfg, split=split)
    else:
        return FoldImageDataset(cfg, fold_idx=cfg.train.active_fold, split=split)
