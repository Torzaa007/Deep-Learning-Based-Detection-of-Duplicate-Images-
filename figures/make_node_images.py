"""
ภาพสำหรับแทน node ในแผนภาพขั้นตอน (pipeline_flow_lanes.drawio) — ทุกภาพมาจากภาพจริง PF29_2_I(1) ใบเดียวกับรูปผลลัพธ์ใน 3.3.4
ใช้โค้ดเตรียมภาพตัวจริงของการทดลองขั้นที่ 2 (prepare_exp2, robust_aug) ไม่ได้วาดจำลอง
ไม่มีตัวหนังสือในภาพ (ใส่ชื่อ node ใน draw.io เอง) | รัน: python make_node_images.py
"""
# ============ 1. Imports ============
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, f"{PROCESS_ROOT}/9_ROI_Crop/exp2_robust")
sys.path.insert(0, f"{PROCESS_ROOT}/9_ROI_Crop")
sys.path.insert(0, f"{PROCESS_ROOT}/9_ROI_Crop/exp2_robust/DeiT-B/project_deit_b")
from build_data_exp2 import prepare_exp2          # noqa: E402  ครอป + resize 224 + ลบแสงสะท้อน
from build_data import load_raw, IMAGE_SIZE       # noqa: E402
from src.data import robust_aug as RA             # noqa: E402
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

# ============ 2. Config ============
OUT = Path(__file__).resolve().parent
RAW = Path(f"{PROCESS_ROOT}/Microsuture_4Fold_Dataset/Microsuture_4Fold_Dataset/Fold_2/PF/Anastomosis29/P2/PF29_2_I(1).png")
READY = Path(f"{PROCESS_ROOT}/12_Anast_3Fold/readydata_exp2")
SAMPLE = READY / "Fold_3/PF/Anastomosis29/P2"
NONDUP = READY / "Fold_3/PG/Anastomosis5/P1/PG5_1_A_original.png"     # ภาพต่างรอยเย็บ (อันดับ 1 ของตัวอย่าง non-duplicate ในรูป 3.3.4)
TILE = 400            # ขนาดภาพต่อช่อง (px) | เพิ่ม = คมขึ้นเมื่อขยายใน draw.io แต่ไฟล์ใหญ่ขึ้น
GAP = 8               # ช่องว่างระหว่างภาพในภาพรวม (px)
CROP_COLOR = (255, 193, 7)   # สีกรอบครอป (เหลือง เหมือนรูปผลลัพธ์ใน 3.3.4)
SEED = 3              # สุ่ม robust augmentation ให้ได้ภาพเดิมทุกครั้งที่รัน


def tile(img) -> Image.Image:
    img = img if isinstance(img, Image.Image) else Image.fromarray(img)
    return img.convert("RGB").resize((TILE, TILE), Image.LANCZOS)


def row(images) -> Image.Image:
    """ต่อภาพแนวนอน มีช่องว่างสีขาวคั่น"""
    tiles = [tile(i) for i in images]
    canvas = Image.new("RGB", (len(tiles) * TILE + (len(tiles) - 1) * GAP, TILE), "white")
    for k, t in enumerate(tiles):
        canvas.paste(t, (k * (TILE + GAP), 0))
    return canvas


def grid2x2(images) -> Image.Image:
    tiles = [tile(i) for i in images]
    canvas = Image.new("RGB", (2 * TILE + GAP, 2 * TILE + GAP), "white")
    for k, t in enumerate(tiles):
        canvas.paste(t, ((k % 2) * (TILE + GAP), (k // 2) * (TILE + GAP)))
    return canvas


def save(img, name):
    img.save(OUT / name)
    print(f"  {name:32s} {img.size[0]}x{img.size[1]}")


ready = lambda kind, shot="PF29_2_I(1)": Image.open(SAMPLE / f"{shot}_{kind}.png").convert("RGB")

# ============ 3. ขั้นเตรียมภาพ (Preprocessing) ============
raw = load_raw(RAW)
clean, mask, box, fov = prepare_exp2(raw)
x0, y0, x1, y1 = box
before_glare = np.asarray(Image.fromarray(raw[y0:y1, x0:x1]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS))
print(f"[1] ภาพดิบ {raw.shape} | กรอบครอป {box} | แสงสะท้อน {mask.mean() * 100:.1f}% ของภาพ 224")

# ภาพดิบ: ย่อให้ด้านยาว = TILE แล้ววางกลางช่องสี่เหลี่ยมพื้นขาว (ภาพดิบเป็นแนวตั้ง 3:4)
scale = TILE / max(raw.shape[:2])
small = Image.fromarray(raw).resize((int(raw.shape[1] * scale), int(raw.shape[0] * scale)), Image.LANCZOS)
raw_sq = Image.new("RGB", (TILE, TILE), "white"); raw_sq.paste(small, ((TILE - small.width) // 2, 0))
crop_sq = raw_sq.copy()
d = ImageDraw.Draw(crop_sq)
off = (TILE - small.width) // 2
d.rectangle([off + x0 * scale, y0 * scale, off + x1 * scale, y1 * scale], outline=CROP_COLOR, width=6)

print("[2] Preprocessing")
save(raw_sq, "input_image_raw.png")                       # node Image (train/val/test)
save(crop_sq, "pre1_centre_crop.png")                      # ภาพดิบ + กรอบครอปสีเหลือง
save(tile(before_glare), "pre2_resize224.png")             # หลังครอป + resize ก่อนลบแสง
save(tile(clean), "pre3_glare_removal.png")                # หลังลบแสงสะท้อน
save(row([before_glare, clean]), "pre3_glare_before_after.png")
save(grid2x2([ready("hue_p30"), ready("rotate_5deg"), ready("blur_1"), ready("crop_10pct")]), "pre4_data_augment_2x2.png")
save(tile(ready("sat_low")), "pre4_data_augment_single.png")
save(tile(ready("rotate_10deg")), "pre5_padding.png")      # ภาพหมุน 10 องศา + zero-padding ขอบดำ

# ============ 4. Robust Augmentation (ใช้ตอนฝึกเท่านั้น) ============
RA.GLARE_P = RA.LIGHT_P = RA.BG_P = 1.0                    # บังคับให้เกิดทุกครั้ง เพื่อให้เห็นผลในภาพตัวอย่าง
rng_master = np.random.default_rng(SEED)
RA.np.random.default_rng = lambda *a, **k: np.random.Generator(np.random.PCG64(rng_master.integers(1 << 31)))
base = Image.fromarray(clean)
robust = [RA.SyntheticGlare()(base), RA.LightingJitter()(base), RA.BackgroundShift()(base)]
print("[3] Robust Augmentation (d1 แสงสะท้อนปลอม, d2 แสง/สี, d3 พื้นหลัง)")
save(row(robust), "robust_augment_3.png")
save(tile(robust[0]), "robust_augment_single.png")

# ============ 5. ข้อมูลที่ป้อนแบบจำลอง / ผลค้นหา ============
print("[4] Triplet / คู่ภาพ / Top-5")
anchor, dup, nondup = ready("original"), ready("sat_high"), Image.open(NONDUP).convert("RGB")

# Robust Augment ของจริงทำกับทั้ง 3 ภาพใน Triplet: ทุกภาพผ่าน d1 -> d2 -> d3 ตามลำดับใน build_transforms
# โดยแต่ละขั้นสุ่มเกิดตามโอกาสจริง (d1 0.5, d2 0.8, d3 0.5) แยกกันทีละภาพ
# เลือก seed ที่ทั้ง 3 ภาพได้การแต่งไม่ซ้ำกันและเกิดอย่างน้อย 1 ขั้น เพื่อให้เห็นว่าแต่ละภาพได้ผลต่างกัน
RA.GLARE_P, RA.LIGHT_P, RA.BG_P = 0.5, 0.8, 0.5
STEPS = [("d1 glare", RA.SyntheticGlare()), ("d2 lighting", RA.LightingJitter()), ("d3 background", RA.BackgroundShift())]


def robust_chain(img, rng):
    """ผ่าน d1 -> d2 -> d3 แบบตอนฝึก คืน (ภาพ, รายชื่อขั้นที่เกิดจริง)"""
    applied = []
    for name, step in STEPS:
        RA.np.random.default_rng = lambda *a, **k: np.random.Generator(np.random.PCG64(rng.integers(1 << 31)))
        out = step(img)
        if out is not img:
            applied.append(name)
        img = out
    return img, applied


for seed in range(200):
    rng = np.random.default_rng(seed)
    results = [robust_chain(x, rng) for x in (anchor, dup, nondup)]
    combos = [tuple(a) for _, a in results]
    # d1 ต้องไปตกที่ Anchor หรือ Duplicate (พื้นเขียวเรียบ เห็นแสงสะท้อนปลอมชัด) และ Non-duplicate ได้ d2/d3 ที่มองเห็นได้
    if all(combos) and len(set(combos)) == 3 and any("d1 glare" in c for c in combos[:2]) and set(combos[2]) - {"d1 glare"}:
        break
for label, (_, applied) in zip(["Anchor", "Duplicate", "Non-duplicate"], results):
    print(f"  Robust Augment {label:13s}: {', '.join(applied)}  (seed {seed})")
save(row([r for r, _ in results]), "robust_augment_triplet.png")
save(row([anchor, dup, nondup]), "robust_augment_triplet_before.png")
save(row([anchor, dup, nondup]), "triplet_anchor_dup_nondup.png")
for name, img in [("triplet_1_anchor.png", anchor), ("triplet_2_duplicate.png", dup), ("triplet_3_nonduplicate.png", nondup)]:
    save(tile(img), name)
save(row([anchor, ready("original", "PF29_2_I(2)")]), "image_pair_val.png")
top5 = [ready("original", s) for s in ["PF29_2_I(1)", "PF29_2_I", "PF29_2_I(2)", "PF29_2_I(3)", "PF29_2_I(5)"]]   # ผล Top-5 จริงในรูป 3.3.4
save(row(top5), "search_top5.png")
print(f"บันทึกที่ {OUT}")
