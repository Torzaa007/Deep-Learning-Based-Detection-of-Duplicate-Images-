"""
สร้างชุดข้อมูลของการทดลองที่ 2 (exp2_robust): ครอปกลางวงภาพ + ลบแสงสะท้อน

ต่างจากการทดลองที่ 1 (build_data.py) แค่ขั้นเดียว คือ inpaint แสงสะท้อนหลังครอป ก่อน augmentation:
    ทดลอง 1 : ภาพดิบ -> ครอปกลางวง -> resize 224 -> offline augmentation 9 แบบ + original
    ทดลอง 2 : ภาพดิบ -> ครอปกลางวง -> resize 224 -> [ลบแสงสะท้อน (cv2.inpaint)] -> offline augmentation ชุดเดิม
ตอนใช้งานจริงต้องเตรียมภาพแบบเดียวกัน (prepare_exp2) -> โมเดลไม่เคยเห็นลายแสงสะท้อนจริงทั้งตอนเทรนและตอนใช้
mask แสงสะท้อน = แบบ glare_reliance.py (max(R,G,B) >= 235 ในวงภาพ) + ต้องเป็นสีขาว (min(R,G,B) >= 170)

การใช้งาน:
    python build_data_exp2.py --qa 12    # ภาพ QA ก่อน/หลังลบแสงสะท้อน 12 ภาพสุ่ม (ไม่สร้าง dataset)
    python build_data_exp2.py            # สร้าง dataset เต็ม + glare_coverage.csv
"""
# ============ 1. Imports ============
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

EXP2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP2_DIR.parent))   # ใช้โค้ดของ 9_ROI_Crop ตัวเดิม (ครอป + mask แสงสะท้อน) ไม่ก๊อปซ้ำ
from build_data import AUG, RAW_DIR, IMAGE_EXTS, IMAGE_SIZE, center_crop_box, load_raw   # noqa: E402
from glare_reliance import WORK_LONG_SIDE, SATURATION_MIN, DILATE_PX, mask_for_input, INPAINT_RADIUS   # noqa: E402

# ============ 2. Config (พร้อมผลกระทบเมื่อปรับ) ============
OUT_DIR = EXP2_DIR / "data" / "readydata"   # โครงโฟลเดอร์/ชื่อไฟล์เหมือน 9_ROI_Crop/data/readydata -> ใช้ CSV เดิมได้
N_WORKERS = 12                              # process พร้อมกัน | เพิ่ม = เร็วขึ้นแต่กิน RAM (ภาพดิบ 12MP ใบละ ~36MB)
QA_SEED = 5
GLARE_MIN_CHANNEL = 170   # เพิ่มจาก glare_reliance.py: แสงสะท้อนต้องเป็นสีขาว = ช่องสีที่ต่ำสุดก็ต้อง >= ค่านี้ด้วย
                          # ไม่งั้นภาพที่ถ่ายสว่างจัด พื้นเขียวอ่อน (G~240 แต่ R~150) ถูกนับเป็นแสงสะท้อนทั้งแผ่น (PF29_2_O(3): 44% -> 8%)
                          # วัดแล้ว: ภาพทั่วไปแทบไม่เปลี่ยน | เพิ่ม = จับเฉพาะแสงขาวจัด แสงอมเหลืองหลุด | ลด = กลับไปจับพื้นเขียวสว่าง


def glare_mask(image_rgb: np.ndarray, fov: tuple) -> np.ndarray:
    '''mask แสงสะท้อน (H, W) uint8 0/1 ขนาดภาพเต็ม = แบบ glare_reliance.glare_mask + เงื่อนไขสีขาว (GLARE_MIN_CHANNEL)'''
    h, w = image_rgb.shape[:2]
    scale = WORK_LONG_SIDE / max(h, w)
    small = cv2.resize(image_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = ((small.max(axis=2) >= SATURATION_MIN) & (small.min(axis=2) >= GLARE_MIN_CHANNEL)).astype(np.uint8)
    inside = np.zeros_like(mask)
    cx, cy, r = fov
    cv2.circle(inside, (int(cx * scale), int(cy * scale)), int(r * scale), 1, -1)
    mask = cv2.dilate(mask & inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE_PX + 1, 2 * DILATE_PX + 1)))
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


# ============ 3. เตรียมภาพ 1 ใบ (ใช้ทั้งตอนสร้าง dataset และตอนใช้งานจริง) ============
def prepare_exp2(image: np.ndarray) -> tuple:
    '''ภาพดิบ RGB (H, W, 3) -> (ภาพ 224x224 ที่ลบแสงสะท้อนแล้ว, mask 224x224, กรอบครอป, วงภาพ)'''
    box, fov = center_crop_box(image)
    x0, y0, x1, y1 = box
    cropped = np.asarray(Image.fromarray(image[y0:y1, x0:x1]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS))
    mask = mask_for_input(glare_mask(image, fov), box, "crop")
    clean = cv2.inpaint(cropped, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    return clean, mask, box, fov


def process_one(path: Path) -> dict:
    '''เตรียมภาพ + augmentation ชุดเดิม แล้วบันทึก <rel_dir>/<stem>_<aug>.png | คืนสัดส่วนแสงสะท้อนไว้ทำสรุป'''
    clean, mask, box, _ = prepare_exp2(load_raw(path))
    clean = Image.fromarray(clean)
    rel = path.relative_to(RAW_DIR)
    out_dir = OUT_DIR / rel.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    AUG.resize_and_zero_pad_to_224(clean).save(out_dir / f"{path.stem}_original.png", "PNG")
    for aug_name, aug_func in AUG.transform_functions_pil.items():
        AUG.resize_and_zero_pad_to_224(aug_func(clean)).save(out_dir / f"{path.stem}_{aug_name}.png", "PNG")
    return {"raw_path": str(rel), "glare_pct": round(float(mask.mean() * 100), 2),
            "crop_x0": box[0], "crop_y0": box[1], "crop_x1": box[2], "crop_y1": box[3]}


# ============ 4. QA ============
def run_qa(paths: list, n: int):
    '''แถวละภาพ: ครอปเดิม | mask (แดง) | หลังลบแสงสะท้อน -> presentation/06_exp2_robust/exp2_glare_removal_qa.jpg'''
    rng = np.random.default_rng(QA_SEED)
    rows = []
    for path in rng.choice(paths, n, replace=False):
        image = load_raw(path)
        clean, mask, (x0, y0, x1, y1), _ = prepare_exp2(image)
        before = np.asarray(Image.fromarray(image[y0:y1, x0:x1]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS))
        shown = before.copy(); shown[mask > 0] = (255, 0, 0)
        line = cv2.cvtColor(np.hstack([before, shown, clean]), cv2.COLOR_RGB2BGR)
        cv2.putText(line, f"{path.stem} glare={mask.mean() * 100:.1f}%", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        rows.append(line)
    out = EXP2_DIR.parent / "presentation" / "06_exp2_robust" / "exp2_glare_removal_qa.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"[QA] คอลัมน์: ครอปเดิม | mask แสงสะท้อน (แดง) | หลังลบ -> {out}")


# ============ 5. Main ============
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa", type=int, default=0, help="วาดภาพ QA n ภาพสุ่มแทนการสร้าง dataset")
    args = parser.parse_args()

    paths = sorted(p for p in RAW_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    print(f"[1] ภาพดิบ {len(paths):,} ภาพ -> ครอปกลางวง -> {IMAGE_SIZE}x{IMAGE_SIZE} -> ลบแสงสะท้อน "
          f"-> augmentation {list(AUG.transform_functions_pil)} + original")
    if args.qa:
        run_qa(paths, args.qa)
        raise SystemExit

    started = time.time()
    rows = []
    with Pool(N_WORKERS) as pool:
        for k, row in enumerate(pool.imap_unordered(process_one, paths, chunksize=4), start=1):
            rows.append(row)
            if k % 200 == 0 or k == len(paths):
                print(f"    {k:,}/{len(paths):,} ภาพ ({time.time() - started:.0f} s)", flush=True)

    table = pd.DataFrame(rows).sort_values("raw_path")
    table.to_csv(EXP2_DIR / "data" / "glare_coverage.csv", index=False)
    n_files = sum(1 for _ in OUT_DIR.rglob("*.png"))
    print(f"[2] บันทึกภาพ {n_files:,} ไฟล์ (คาดไว้ {len(paths) * (len(AUG.transform_functions_pil) + 1):,}) ที่ {OUT_DIR}")
    print(f"[3] แสงสะท้อนที่ลบ (% ของภาพ 224): mean={table['glare_pct'].mean():.2f} median={table['glare_pct'].median():.2f} "
          f"max={table['glare_pct'].max():.2f} | ภาพที่ไม่มีเลย {int((table['glare_pct'] == 0).sum())} ภาพ")
    # crop box ต้องตรงกับการทดลองที่ 1 ทุกภาพ (เปลี่ยนแค่การลบแสงสะท้อน)
    old = pd.read_csv(EXP2_DIR.parent / "data" / "crop_boxes.csv").set_index("raw_path")[["crop_x0", "crop_y0", "crop_x1", "crop_y1"]]
    same = (table.set_index("raw_path")[old.columns].sort_index() == old.sort_index()).all(axis=1)
    print(f"[4] กรอบครอปตรงกับการทดลองที่ 1: {int(same.sum())}/{len(same)} ภาพ")
