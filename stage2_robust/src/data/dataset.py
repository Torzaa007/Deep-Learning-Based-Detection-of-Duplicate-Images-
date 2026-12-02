"""
Dataset สำหรับโครงสร้าง:
Process/ชื่อโมเดล/readydata/V1/
    fold0/
        train/<class_name>/*.jpg
        val/<class_name>/*.jpg
        test/<class_name>/*.jpg   (optional)
    fold1/ ...
    fold2/ ...
    fold3/ ...
"""
import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

from src.data.robust_aug import SyntheticGlare, LightingJitter, BackgroundShift


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def build_transforms(cfg, split: str):
    size = cfg.data.image_size
    mean, std = cfg.data.mean, cfg.data.std

    if split == "train":
        # exp2_robust: เพิ่ม d1-d3 (src/data/robust_aug.py) ก่อน resize + เพิ่ม hue jitter 0.05 -> 0.1 (จุดอ่อน hue_p30/m30)
        return T.Compose([
            SyntheticGlare(),
            LightingJitter(),
            BackgroundShift(),
            T.Resize((size, size)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(0.2, 0.2, 0.2, 0.1),
            T.RandomRotation(10),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
    else:  # val / test — ไม่ทำ augmentation
        return T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])


class FoldImageDataset(Dataset):
    """
    โหลดภาพจาก fold ที่กำหนด + split (train/val/test)
    โครงสร้างโฟลเดอร์แบบ ImageFolder: <split>/<class_name>/*.jpg
    """

    def __init__(self, cfg, fold_idx: int, split: str):
        self.cfg = cfg
        self.split = split
        fold_name = cfg.data.fold_pattern.format(idx=fold_idx)
        subdir = {
            "train": cfg.data.train_subdir,
            "val": cfg.data.val_subdir,
            "test": cfg.data.test_subdir,
        }[split]

        self.root = Path(cfg.data.root_dir) / fold_name / subdir
        if not self.root.exists():
            raise FileNotFoundError(f"ไม่พบโฟลเดอร์ข้อมูล: {self.root}")

        self.samples = []          # list[(path, label_idx)]
        self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        for cls in self.classes:
            cls_dir = self.root / cls
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(IMG_EXTS):
                    self.samples.append((str(cls_dir / fname), self.class_to_idx[cls]))

        if len(self.samples) == 0:
            raise RuntimeError(f"ไม่พบภาพใดๆ ใน {self.root}")

        self.transform = build_transforms(cfg, split)
        # labels array ใช้กับ PK sampler
        self.labels = [lbl for _, lbl in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, label, path
