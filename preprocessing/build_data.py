"""
สร้างชุดข้อมูล "ครอปกลางวงภาพกล้อง" (การทดลองที่ 1 ของ 9_ROI_Crop)

ต่างจาก 8_Models แค่ขั้นแรกขั้นเดียว:
    เดิม : ภาพดิบ -> resize 224x224 -> offline augmentation 9 แบบ + original
    ใหม่ : ภาพดิบ -> [หาวงภาพกล้อง -> ครอปจัตุรัสกลางวง] -> resize 224x224 -> offline augmentation ชุดเดิม (import จาก 8_Models)
ชื่อไฟล์และโครงโฟลเดอร์เหมือน 8_Models/<model>/readydata ทุกไฟล์ -> ใช้ CSV คู่ภาพ/triplet เดิมได้โดยเปลี่ยนแค่ path prefix

การใช้งาน:
    python build_data.py --qa 96      # วาดภาพ QA ของการครอป 96 ภาพสุ่ม (ไม่สร้าง dataset)
    python build_data.py              # สร้าง dataset เต็ม + crop_boxes.csv
"""
# ============ 1. Imports ============
import argparse
import importlib.util
import random
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from roi_detect import fov_circle, draw_qa, make_qa_sheet
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

# ============ 2. Config (พร้อมผลกระทบเมื่อปรับ) ============
EXP_DIR = Path(__file__).resolve().parent
RAW_DIR = Path(f"{PROCESS_ROOT}/Microsuture_4Fold_Dataset/Microsuture_4Fold_Dataset")
OUT_DIR = EXP_DIR / "data" / "readydata"                      # โครงเหมือน 8_Models/<model>/readydata
AUGMENT_SCRIPT = Path(f"{PROCESS_ROOT}/8_Models/data_augment_multi.py")   # ใช้ฟังก์ชัน augmentation ชุดเดิม (อ่านอย่างเดียว ไม่แก้)
IMAGE_EXTS = {".png", ".jpeg", ".jpg"}
CENTER_CROP_FRAC = 0.6     # ด้านของจัตุรัสที่ครอป = สัดส่วนนี้ของเส้นผ่านศูนย์กลางวงภาพ | ลด = หลอดเลือดใหญ่ขึ้น/พื้นหลังน้อยลง แต่หลอดเลือดที่ไม่อยู่กลางวงเสี่ยงถูกตัด | เพิ่ม = ปลอดภัยขึ้นแต่เห็นพื้นหลัง/ขอบวงมากขึ้น (ช่วงแนะนำ 0.5-0.7)
MIN_SIDE_FRAC = 0.45       # ด้านครอปต้องไม่เล็กกว่าสัดส่วนนี้ของด้านสั้นของภาพ กันกรณีหาวงภาพเล็กผิดปกติแล้วตัดหลอดเลือด | เพิ่ม = ปลอดภัยขึ้นแต่ภาพทั่วไปที่วงเล็กจะได้พื้นหลังเพิ่ม (มัธยฐานปัจจุบัน ~0.54)
WORK_LONG_SIDE = 768       # ย่อภาพเท่านี้ตอนหาวงภาพ (ครอปจริงทำบนภาพเต็ม) | เพิ่ม = ช้าลง ความแม่นของวงแทบไม่เปลี่ยน
IMAGE_SIZE = 224           # ต้องตรงกับ config.yaml: data.image_size ของทั้งสองโมเดล
N_WORKERS = 8              # จำนวน process ที่ประมวลผลภาพพร้อมกัน | เพิ่ม = เร็วขึ้นถ้า CPU ว่าง แต่กิน RAM (ภาพดิบ 12MP ใบละ ~36MB)
QA_SEED = 3                # seed ภาพสุ่มสำหรับ --qa (ไม่ซ้ำกับชุดที่ใช้ปรับ roi_detect: 0, 1, 2)


def load_augment_module():
    '''import data_augment_multi.py ของ 8_Models แบบอ่านอย่างเดียว เพื่อใช้ augmentation + resize_and_zero_pad_to_224 ตัวเดิมเป๊ะ'''
    spec = importlib.util.spec_from_file_location("data_augment_multi", AUGMENT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUG = load_augment_module()


# ============ 3. ครอปกลางวงภาพ ============
def center_crop_box(image_rgb: np.ndarray) -> tuple:
    '''หาวงภาพกล้องแล้วคืนกรอบจัตุรัสกลางวง (x0, y0, x1, y1) พิกัดภาพเต็ม + (cx, cy, r)
    ด้าน = CENTER_CROP_FRAC x เส้นผ่านศูนย์กลาง | ถ้ากรอบล้นภาพจะเลื่อนเข้ามาในภาพ (ไม่เติมขอบดำ)'''
    scale = WORK_LONG_SIDE / max(image_rgb.shape[:2])
    small = cv2.resize(image_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    (cx, cy, r), _ = fov_circle(cv2.cvtColor(small, cv2.COLOR_RGB2LAB))
    cx, cy, r = cx / scale, cy / scale, r / scale
    h, w = image_rgb.shape[:2]
    side = int(min(max(2 * r * CENTER_CROP_FRAC, MIN_SIDE_FRAC * min(h, w)), h, w))
    left = int(np.clip(cx - side / 2, 0, w - side))
    top = int(np.clip(cy - side / 2, 0, h - side))
    return (left, top, left + side, top + side), (cx, cy, r)


def load_raw(path: Path) -> np.ndarray:
    '''โหลดภาพดิบด้วย PIL แบบเดียวกับ pipeline เดิม (ไม่หมุนตาม EXIF) -> RGB uint8 (H, W, 3)
    ห้ามใช้ cv2.imread เพราะมันหมุนตาม EXIF ให้เอง ภาพบางใบจะหมุนต่างจาก baseline'''
    return np.asarray(Image.open(path).convert("RGB"))


# ============ 4. ประมวลผล 1 ภาพ (crop -> resize -> augment) ============
def process_one(path: Path) -> dict:
    '''ครอป + resize + augmentation ชุดเดิม แล้วบันทึกตามโครงเดิม: <rel_dir>/<stem>_<aug>.png | คืนข้อมูลกรอบไว้ทำ crop_boxes.csv'''
    image = load_raw(path)
    (x0, y0, x1, y1), (cx, cy, r) = center_crop_box(image)
    cropped = Image.fromarray(image[y0:y1, x0:x1]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)   # resize แบบเดียวกับ resize_multi_folders.py

    rel = path.relative_to(RAW_DIR)
    out_dir = OUT_DIR / rel.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    AUG.resize_and_zero_pad_to_224(cropped).save(out_dir / f"{path.stem}_original.png", "PNG")
    for aug_name, aug_func in AUG.transform_functions_pil.items():
        AUG.resize_and_zero_pad_to_224(aug_func(cropped)).save(out_dir / f"{path.stem}_{aug_name}.png", "PNG")
    return {"raw_path": str(rel), "width": image.shape[1], "height": image.shape[0],
            "fov_cx": round(cx), "fov_cy": round(cy), "fov_r": round(r),
            "crop_x0": x0, "crop_y0": y0, "crop_x1": x1, "crop_y1": y1}


# ============ 5. QA ============
def run_qa(paths: list, n: int):
    '''วาดภาพ QA ของการครอป n ภาพสุ่ม (ซ้าย = ภาพเต็ม + วงภาพ + กรอบครอปสีเหลือง, ขวา = ผลครอป) ไม่สร้าง dataset'''
    random.seed(QA_SEED)
    sample = random.sample(paths, n)
    panels = []
    for path in sample:
        image = load_raw(path)
        box, fov = center_crop_box(image)
        result = {"box": box, "method": "center", "fov": fov, "score": 0.0}
        panels.append(draw_qa(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), result, box, path.stem))
    qa_dir = EXP_DIR / "outputs" / "center_crop_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(panels), 12):
        out = qa_dir / f"center_crop_frac{CENTER_CROP_FRAC}_seed{QA_SEED}_{start // 12 + 1}.jpg"
        cv2.imwrite(str(out), make_qa_sheet(panels[start:start + 12], n_cols=3), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"[QA] บันทึก: {out}")


# ============ 6. Main ============
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa", type=int, default=0, help="วาดภาพ QA n ภาพสุ่มแทนการสร้าง dataset")
    args = parser.parse_args()

    paths = sorted(p for p in RAW_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    per_fold = pd.Series([p.relative_to(RAW_DIR).parts[0] for p in paths]).value_counts().sort_index().to_dict()
    print(f"[1] ภาพดิบ {len(paths):,} ภาพ | ต่อ fold: {per_fold}")
    print(f"[2] ครอปจัตุรัสกลางวงภาพ ด้าน = {CENTER_CROP_FRAC} x เส้นผ่านศูนย์กลาง -> resize {IMAGE_SIZE}x{IMAGE_SIZE} "
          f"-> augmentation {list(AUG.transform_functions_pil)} + original")

    if args.qa:
        run_qa(paths, args.qa)
        raise SystemExit

    started = time.time()
    with Pool(N_WORKERS) as pool:
        rows = []
        for k, row in enumerate(pool.imap_unordered(process_one, paths, chunksize=4), start=1):
            rows.append(row)
            if k % 200 == 0 or k == len(paths):
                print(f"    {k:,}/{len(paths):,} ภาพ ({time.time() - started:.0f} s)", flush=True)

    boxes = pd.DataFrame(rows).sort_values("raw_path")
    boxes["crop_side_frac_of_short_edge"] = (boxes["crop_x1"] - boxes["crop_x0"]) / boxes[["width", "height"]].min(axis=1)
    boxes.to_csv(EXP_DIR / "data" / "crop_boxes.csv", index=False)
    n_files = sum(1 for _ in OUT_DIR.rglob("*.png"))
    print(f"[3] บันทึกภาพ {n_files:,} ไฟล์ (คาดไว้ {len(paths) * (len(AUG.transform_functions_pil) + 1):,}) ที่ {OUT_DIR}")
    print(f"[4] crop_boxes.csv: {boxes.shape} | ด้านครอป/ด้านสั้นของภาพ: "
          f"mean={boxes['crop_side_frac_of_short_edge'].mean():.2f} min={boxes['crop_side_frac_of_short_edge'].min():.2f} "
          f"max={boxes['crop_side_frac_of_short_edge'].max():.2f}")
