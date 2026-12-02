"""
หาตำแหน่งหลอดเลือด (ROI) ในภาพถ่ายผ่านกล้องจุลทรรศน์ แบบอัตโนมัติด้วย classical CV (ไม่ใช้ label)

ขั้นตอนต่อ 1 ภาพ:
    [1] ย่อภาพเพื่อหา ROI เร็วขึ้น (ครอปจริงทำบนภาพความละเอียดเต็มทีหลัง)
    [2] หาวงภาพกล้อง (FOV): ข้างในวงอิ่มสี (เขียว/ชมพู) ส่วนขอบเลนส์ดำ/เทาอิ่มสีต่ำ
    [3] หาก้อนที่เป็นหลอดเลือด: สีขาวอมเทา (อิ่มสีต่ำ) + เส้นด้ายดำ อยู่ในวงภาพ ตัดจุดสะท้อนเล็กๆ ทิ้ง
    [4] ให้คะแนนแต่ละก้อน เลือกก้อนที่ดีที่สุด -> bbox | ไม่มีก้อนผ่านเกณฑ์ = fallback ครอปกลางวงภาพ

ใช้เป็น module (import detect_roi / square_crop_box) หรือรันตรงเพื่อทดสอบกับภาพสุ่ม + วาดภาพ QA:
    python roi_detect.py
"""
# ============ 1. Imports ============
from pathlib import Path
import random

import cv2
import numpy as np
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

# ============ 2. Config (พร้อมผลกระทบเมื่อปรับ) ============
WORK_LONG_SIDE = 768       # ย่อภาพให้ด้านยาวเท่านี้ก่อนหา ROI | เพิ่ม = เห็นหลอดเลือดเล็กชัดขึ้นแต่ช้าลงและจุดสะท้อนเล็กโผล่มากขึ้น | ลด = เร็วแต่หลอดเลือดเล็กอาจหาย
GREEN_A_MAX = -8           # ค่า a* (Lab, ติดลบ = เขียว) ที่ต่ำกว่านี้นับเป็นพื้นเขียว ใช้หาวงภาพกล้องเท่านั้น | ลด = นับเฉพาะเขียวจัด วงภาพอาจเล็กลง
PINK_A_MIN = 10            # a* สูงกว่านี้ = เนื้อเยื่อสีชมพู นับเป็นส่วนหนึ่งของวงภาพด้วย (ไม่งั้นภาพที่มีเนื้อเยื่อเยอะ วงจะเล็กและเยื้องไปทางพื้นเขียว) | ลด = ขอบเลนส์อมม่วงอาจถูกนับเป็นวงภาพ
FOV_SHRINK = 0.92          # ใช้เฉพาะด้านในวงภาพ (สัดส่วนรัศมี) ตัดขอบวงที่มืดและฟุ้ง | ลด = ปลอดภัยจากขอบมากขึ้นแต่หลอดเลือดชิดขอบอาจหลุด
CHROMA_RATIO = 0.6         # หลอดเลือด = พิกเซลที่ chroma (ความจัดของสี) ต่ำกว่าสัดส่วนนี้ของค่ามัธยฐานในวงภาพ | เพิ่ม = จับหลอดเลือดอมเขียวได้มากขึ้นแต่พื้นซีด/แสงฟุ้งปนมากขึ้น | ลด = เข้มงวดขึ้น
GLARE_L_MIN = 235          # ความสว่าง L (0-255) สูงกว่านี้ = แสงสะท้อนจ้า ไม่นับเป็นหลอดเลือด | ลด = ตัดแสงสะท้อนมากขึ้นแต่ส่วนสว่างของหลอดเลือดอาจหาย
OPEN_FRAC = 0.012          # kernel opening (สัดส่วนด้านยาว) ลบจุดสีจางเล็กๆ เช่นจุดสะท้อน | เพิ่ม = ลบจุดใหญ่ขึ้นแต่หลอดเลือดเล็กมากอาจหายไปด้วย
CLOSE_FRAC = 0.02          # kernel closing รวมชิ้นหลอดเลือดที่ถูกเส้นด้าย/แสงแบ่งเป็นก้อนเดียว | เพิ่ม = รวมง่ายขึ้นแต่เสี่ยงรวมกับแสงฟุ้งข้างๆ
MERGE_PAD_FRAC = 0.15      # รวมก้อนสีจางที่อยู่ภายในระยะนี้ (สัดส่วนด้านยาวของก้อนที่เลือก) เข้าเป็นหลอดเลือดเดียวกัน | เพิ่ม = แก้หลอดเลือดแตกเป็นชิ้นได้ดีขึ้นแต่เสี่ยงดึงแสงฟุ้งข้างๆ เข้ามา
MIN_AREA_FRAC = 0.0015     # ก้อนต้องใหญ่อย่างน้อยเท่านี้ของพื้นที่วงภาพ | ลด = รับหลอดเลือดเล็กมากได้แต่จุดสะท้อนใหญ่อาจผ่าน
MAX_AREA_FRAC = 0.25       # ก้อนใหญ่เกินนี้ = แสงฟุ้ง/พื้นซีดเป็นแถบ ไม่ใช่หลอดเลือด
DARK_DROP = 50             # พิกเซลที่มืดกว่าค่ามัธยฐาน L ในวงภาพเกินเท่านี้ = เส้นด้าย/รอยเย็บ (ดวงแสงสะท้อนไม่มี) | ลด = นับเงาเป็นเส้นด้ายมากขึ้น | เพิ่ม = นับเฉพาะเส้นด้ายดำชัด
FALLBACK_FRAC = 0.5        # fallback: ครอปจัตุรัสกลางวงภาพ ด้าน = สัดส่วนนี้ของเส้นผ่านศูนย์กลางวงภาพ

# ภาพทดสอบ (ใช้เฉพาะตอนรันไฟล์นี้ตรงๆ)
RAW_DIR = Path(f"{PROCESS_ROOT}/Microsuture_4Fold_Dataset/Microsuture_4Fold_Dataset")
IMAGE_EXTS = {".png", ".jpeg", ".jpg"}   # ภาพดิบมีทั้ง png / jpeg / JPG (เทียบแบบไม่สนตัวพิมพ์)
QA_DIR = Path(__file__).resolve().parent / "outputs" / "roi_qa"
N_SAMPLE = 48              # จำนวนภาพสุ่มที่ใช้ทดสอบ | เพิ่ม = เห็นกรณีพังมากขึ้นแต่ภาพ QA ใหญ่ขึ้น
SEED = 0                   # seed ของการสุ่มภาพทดสอบ | เปลี่ยน = ได้ชุดภาพใหม่


# ============ 3. ฟังก์ชันหา ROI ============
def _kernel(shape: tuple, frac: float) -> np.ndarray:
    k = max(3, int(max(shape[:2]) * frac))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def fov_circle(lab: np.ndarray) -> tuple:
    '''วงภาพกล้องโดยประมาณ = วงกลมล้อมรอบก้อน "พื้นเขียว + เนื้อเยื่อชมพู" ที่ใหญ่ที่สุด | คืน ((cx, cy, r), green mask uint8 (H, W))
    ใช้ a* (แกนเขียว-แดง) เพราะพื้นเขียวติดลบชัด เนื้อเยื่อชมพูเป็นบวกชัด ส่วนขอบเลนส์ดำ/เทามี a* ใกล้ 0'''
    a_star = lab[:, :, 1].astype(np.int16) - 128
    green = (a_star < GREEN_A_MAX).astype(np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, _kernel(green.shape, 0.012))
    scene = green | (a_star > PINK_A_MIN).astype(np.uint8)
    scene = cv2.morphologyEx(scene, cv2.MORPH_CLOSE, _kernel(scene.shape, 0.012))
    contours, _ = cv2.findContours(scene, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (cx, cy), r = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
    return (cx, cy, r), green


def enclosed_hole_box(green: np.ndarray, component: np.ndarray, max_area: float):
    '''bbox ของ "รูที่ไม่ใช่สีเขียวและถูกพื้นเขียวล้อมรอบ" ที่ทับก้อนที่เลือกมากที่สุด (None ถ้าไม่มี หรือรูใหญ่เกิน max_area)
    ใช้ขยายกรอบเมื่อหลอดเลือดสีจางแค่บางส่วน (เช่น หลอดเลือดสีเนื้อบนพื้นเขียวอมเหลือง) แต่ทั้งก้อนไม่ใช่สีเขียว'''
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - green)
    h, w = green.shape
    hits = np.bincount(labels[component > 0], minlength=n)
    hits[0] = 0
    for k in np.argsort(-hits):
        if hits[k] == 0:
            return None
        x, y, bw, bh, area = stats[k]
        touches_border = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_border and area <= max_area:
            return x, y, x + bw, y + bh
    return None


def low_chroma_mask(lab: np.ndarray, fov: tuple) -> np.ndarray:
    '''mask (H, W) uint8 ของบริเวณสีจาง (หลอดเลือดขาว/เทา/ใสอมเขียว) ในวงภาพ ที่ไม่สว่างจ้า
    เกณฑ์เป็นสัดส่วนของ chroma มัธยฐานในวงภาพ จึงปรับตามแต่ละภาพเอง (พื้นเขียวจัด/ซีดต่างกันได้)'''
    a = lab[:, :, 1].astype(np.float32) - 128
    b = lab[:, :, 2].astype(np.float32) - 128
    chroma = np.sqrt(a * a + b * b)
    cx, cy, r = fov
    inside = np.zeros(chroma.shape, np.uint8)
    cv2.circle(inside, (int(cx), int(cy)), int(r * FOV_SHRINK), 1, -1)
    threshold = CHROMA_RATIO * np.median(chroma[inside > 0])
    mask = ((chroma < threshold) & (lab[:, :, 0] < GLARE_L_MIN) & (inside > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(mask.shape, OPEN_FRAC))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(mask.shape, CLOSE_FRAC))
    # เติมรูในก้อน: จุดสะท้อน/เส้นด้ายบนหลอดเลือดทำให้เกิดรู ถ้าไม่เติม ก้อนหลอดเลือดจะดูไม่ทึบและแตกเป็นชิ้น
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, -1)
    return filled


def score_component(stats_row, fov: tuple, dark_frac: float) -> float:
    '''คะแนนของก้อน 1 ก้อน (สูง = น่าจะเป็นหลอดเลือด) | -inf ถ้าขนาดไม่ผ่าน หรือแตะขอบวงภาพ (ขอบมืด/แสงฟุ้งรอบวง)
    ปัจจัย: ใกล้กลางวงภาพ (น้ำหนักมากสุด เพราะผู้ถ่ายเล็งหลอดเลือดไว้กลางภาพ), มีจุดมืดแบบเส้นด้าย (dark_frac), ทรงทึบ (สี่เหลี่ยม), ขนาด'''
    x, y, w, h, area = stats_row
    cx, cy, r = fov
    area_frac = area / (np.pi * r * r)
    if not (MIN_AREA_FRAC <= area_frac <= MAX_AREA_FRAC):
        return -np.inf
    corners = [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
    if sum(np.hypot(px - cx, py - cy) > r * FOV_SHRINK * 0.98 for px, py in corners) >= 3:
        return -np.inf                                                    # ก้อนที่กินไปถึงขอบวงเกือบทุกมุม = แถบแสง/เงาตามขอบ
    center_dist = min(np.hypot(x + w / 2 - cx, y + h / 2 - cy) / r, 1.0)   # 0 = กลางวง, 1 = ขอบวง
    fill_ratio = area / (w * h)                                           # สี่เหลี่ยมทึบ ~1, ก้อนเลื้อย/แถบโค้ง ~0.3
    return 2.0 * (1 - center_dist) + min(dark_frac * 50, 1.0) + fill_ratio + np.sqrt(area_frac)


def merge_nearby(stats: np.ndarray, best: int, fov: tuple) -> tuple:
    '''ขยาย bbox ของก้อนที่เลือกให้รวมก้อนอื่นที่อยู่ใกล้ (ภายใน MERGE_PAD_FRAC) ทำซ้ำจนไม่มีก้อนใหม่เพิ่ม
    แก้กรณีหลอดเลือดถูกแสงสะท้อน/เส้นด้ายตัดเป็นหลายก้อน | ข้ามก้อนที่ใหญ่เกิน MAX_AREA_FRAC (แถบแสงฟุ้ง) | คืน (x0, y0, x1, y1)'''
    x, y, w, h, _ = stats[best]
    x0, y0, x1, y1 = x, y, x + w, y + h
    max_area = MAX_AREA_FRAC * np.pi * fov[2] ** 2
    changed = True
    while changed:
        changed = False
        pad = MERGE_PAD_FRAC * max(x1 - x0, y1 - y0)
        for k in range(1, len(stats)):
            cx, cy, cw, ch, area = stats[k]
            if area > max_area or area < 0.1 * stats[best, 4]:
                continue                                  # ข้ามแถบแสงฟุ้งใหญ่ๆ และจุดเล็กจิ๋ว
            overlaps = cx < x1 + pad and cx + cw > x0 - pad and cy < y1 + pad and cy + ch > y0 - pad
            new_box = (min(x0, cx), min(y0, cy), max(x1, cx + cw), max(y1, cy + ch))
            if overlaps and new_box != (x0, y0, x1, y1):
                x0, y0, x1, y1 = new_box
                changed = True
    return x0, y0, x1, y1


def detect_roi(image_bgr: np.ndarray) -> dict:
    '''หา bbox ของหลอดเลือดในภาพ BGR ความละเอียดเต็ม (H, W, 3)
    คืน dict: box = (x0, y0, x1, y1) พิกัดภาพเต็ม, method = "vessel" | "fallback", fov = (cx, cy, r) พิกัดภาพเต็ม, score'''
    scale = WORK_LONG_SIDE / max(image_bgr.shape[:2])
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)

    fov, green = fov_circle(lab)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(low_chroma_mask(lab, fov))
    inside = np.zeros(green.shape, np.uint8)
    cv2.circle(inside, (int(fov[0]), int(fov[1])), int(fov[2] * FOV_SHRINK), 1, -1)
    dark = lab[:, :, 0] < np.median(lab[:, :, 0][inside > 0]) - DARK_DROP
    scores = []
    for k in range(1, n):
        x, y, w, h, _ = stats[k]
        scores.append(score_component(stats[k], fov, float(dark[y:y + h, x:x + w].mean())))
    best = int(np.argmax(scores)) + 1 if scores and max(scores) > -np.inf else None

    cx, cy, r = fov
    if best is None:
        half = r * FALLBACK_FRAC
        box, method, score = (cx - half, cy - half, cx + half, cy + half), "fallback", -np.inf
    else:
        box, method, score = merge_nearby(stats, best, fov), "vessel", scores[best - 1]
        hole = enclosed_hole_box(green, labels == best, MAX_AREA_FRAC * np.pi * fov[2] ** 2)
        if hole is not None:                                  # รวมกรอบกับรูที่ไม่ใช่สีเขียว -> ได้หลอดเลือดทั้งชิ้น
            box = (min(box[0], hole[0]), min(box[1], hole[1]), max(box[2], hole[2]), max(box[3], hole[3]))
    full_box = tuple(int(round(c / scale)) for c in box)
    return {"box": full_box, "method": method, "fov": (cx / scale, cy / scale, r / scale), "score": float(score)}


def square_crop_box(box: tuple, image_shape: tuple, margin: float) -> tuple:
    '''ขยาย bbox เป็นจัตุรัส + margin รอบด้าน แล้วเลื่อนให้อยู่ในภาพ (ไม่เติมขอบดำ)
    margin = สัดส่วนของด้านยาวของ bbox ที่เพิ่มแต่ละฝั่ง | คืน (x0, y0, x1, y1) จัตุรัส'''
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    side = int(min(side, *image_shape[:2]))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(np.clip(cx - side / 2, 0, image_shape[1] - side))
    top = int(np.clip(cy - side / 2, 0, image_shape[0] - side))
    return left, top, left + side, top + side


# ============ 4. ทดสอบ + ภาพ QA ============
def draw_qa(image_bgr: np.ndarray, result: dict, crop_box: tuple, name: str, tile: int = 320) -> np.ndarray:
    '''ภาพ QA 1 ช่อง: ซ้าย = ภาพเต็ม (วงภาพสีฟ้า, bbox เขียว/แดง=fallback, กรอบครอปเหลือง) | ขวา = ภาพหลังครอป'''
    vis = image_bgr.copy()
    thick = max(4, image_bgr.shape[1] // 300)
    cx, cy, r = result["fov"]
    cv2.circle(vis, (int(cx), int(cy)), int(r), (255, 200, 0), thick)
    color = (0, 255, 0) if result["method"] == "vessel" else (0, 0, 255)
    cv2.rectangle(vis, result["box"][:2], result["box"][2:], color, thick)
    cv2.rectangle(vis, crop_box[:2], crop_box[2:], (0, 255, 255), thick)
    scale = tile / max(vis.shape[:2])
    left = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    left = cv2.copyMakeBorder(left, 0, tile - left.shape[0], 0, tile - left.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x0, y0, x1, y1 = crop_box
    right = cv2.resize(image_bgr[y0:y1, x0:x1], (tile, tile), interpolation=cv2.INTER_AREA)
    panel = np.hstack([left, right])
    cv2.putText(panel, f"{name} [{result['method']}] s={result['score']:.2f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return panel


def make_qa_sheet(panels: list, n_cols: int) -> np.ndarray:
    '''ต่อช่อง QA เป็นตาราง n_cols คอลัมน์ (ช่องที่ขาดเติมขาว)'''
    blank = np.full_like(panels[0], 255)
    rows = []
    for start in range(0, len(panels), n_cols):
        row = panels[start:start + n_cols]
        rows.append(np.hstack(row + [blank] * (n_cols - len(row))))
    return np.vstack(rows)


if __name__ == "__main__":
    import sys
    SEED = int(sys.argv[1]) if len(sys.argv) > 1 else SEED   # python roi_detect.py <seed> = ทดสอบกับภาพสุ่มชุดอื่น
    paths = sorted(p for p in RAW_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    random.seed(SEED)
    sample = random.sample(paths, N_SAMPLE)
    print(f"[1] ภาพดิบทั้งหมด {len(paths):,} ภาพ -> สุ่มทดสอบ {len(sample)} ภาพ (seed={SEED})")

    panels, n_fallback = [], 0
    for path in sample:
        image = cv2.imread(str(path))
        result = detect_roi(image)
        crop_box = square_crop_box(result["box"], image.shape, margin=0.25)
        n_fallback += result["method"] == "fallback"
        panels.append(draw_qa(image, result, crop_box, path.stem))
    print(f"[2] หา ROI ได้ {len(sample) - n_fallback}/{len(sample)} ภาพ | fallback {n_fallback} ภาพ")

    QA_DIR.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(panels), 12):
        out = QA_DIR / f"sample_seed{SEED}_{start // 12 + 1}.jpg"
        cv2.imwrite(str(out), make_qa_sheet(panels[start:start + 12], n_cols=3), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"[3] บันทึกภาพ QA: {out}")
