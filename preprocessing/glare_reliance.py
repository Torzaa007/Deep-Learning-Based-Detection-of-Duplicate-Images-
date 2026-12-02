"""
(1) ทดสอบว่าโมเดลยังพึ่งแสงสะท้อนแค่ไหน fold 1 test — ชุดภาพ/ตัววัดเดียวกับ bg_reliance.py
    (ภาพ original ของ test fold 1, retrieval ข้ามภาพถ่าย: query กับ gallery เป็นภาพถ่ายคนละใบเสมอ)
เงื่อนไข (ทำบนภาพ input 224x224 ของแต่ละโมเดล โดยใช้ mask แสงสะท้อนที่หาจากภาพดิบ):
    full            : ภาพปกติ
    glare_inpaint   : ลบแสงสะท้อนแล้วเติมด้วยพื้นผิวรอบๆ (cv2.inpaint) = ถ้าไม่มีแสงสะท้อน
    random_inpaint  : ชุดควบคุม — inpaint พื้นที่ขนาด/รูปร่างเท่ากับ mask แสงสะท้อน แต่เลื่อนไปที่อื่น
                      (แยก "เอาแสงสะท้อนออก" จาก "แค่ภาพถูกแก้")
    glare_only      : เหลือแต่พิกเซลแสงสะท้อน ส่วนอื่นทาสีเทา = ลายแสงสะท้อนอย่างเดียวพอจำรอยเย็บได้ไหม
อ่านผล: glare_inpaint ตกมากกว่า random_inpaint ชัด / glare_only สูงกว่าเดาสุ่มมาก = โมเดลพึ่งแสงสะท้อน

รัน:
    python glare_reliance.py --qa      # วาดภาพ QA ของ mask แสงสะท้อน (CPU, ไม่โหลดโมเดล)
    python glare_reliance.py           # ทดสอบเต็ม (GPU แนะนำ)
ผลลัพธ์: presentation/05_glare_reliance/
"""
# ============ 1. Imports ============
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from bg_reliance import RAW_DIR, GRAY, RUNS, DEVICE, test_originals, prepare, load_encoder, embed, cross_photo_retrieval

# ============ 2. Config (พร้อมผลกระทบเมื่อปรับ) ============
EXP_DIR = Path(__file__).resolve().parent
OUT_DIR = EXP_DIR / "presentation" / "05_glare_reliance"   # ผลสำหรับนำเสนอเก็บที่ presentation/
WORK_LONG_SIDE = 1024      # ย่อภาพเท่านี้ตอนหาแสงสะท้อน | เพิ่ม = เห็นจุดระยิบเล็กๆ ครบขึ้นแต่ช้าลง | ลด = จุดเล็กหาย
SATURATION_MIN = 235       # แสงสะท้อน = พิกเซลที่ max(R,G,B) >= ค่านี้ (สีใดสีหนึ่งเกือบชนเพดาน 255)
                           # วัดจริง: ตัวหลอดเลือดสีขาวสว่างสุด ~171-210, แสงสะท้อน ~255 | ลด = จับแสงอ่อนมากขึ้นแต่เสี่ยงจับหลอดเลือดสีขาว | เพิ่ม = จับเฉพาะจุดจ้ามาก
DILATE_PX = 2              # ขยาย mask ออก (pixel ที่ความละเอียด WORK) กันขอบแสงหลงเหลือ | เพิ่ม = ลบแสงหมดจดขึ้นแต่กินพื้นที่รอบๆ มากขึ้น
MASK_COVER = 0.25          # ตอนย่อ mask เป็น 224: พิกเซลที่มีแสงสะท้อนเกินสัดส่วนนี้นับเป็นแสงสะท้อน | ลด = mask ใหญ่ขึ้น
INPAINT_RADIUS = 3         # รัศมี inpaint (pixel ที่ 224) | เพิ่ม = เนียนขึ้นแต่เบลอกว้างขึ้น
RANDOM_SEED = 42           # seed การเลื่อน mask ของชุดควบคุม | เปลี่ยน = ได้ตำแหน่งสุ่มชุดใหม่
CONDITIONS = ["full", "glare_inpaint", "random_inpaint", "glare_only"]


# ============ 3. หาแสงสะท้อน ============
def glare_mask(image_rgb: np.ndarray, fov: tuple) -> np.ndarray:
    '''mask แสงสะท้อน (H, W) uint8 0/1 ขนาดภาพเต็ม จากภาพดิบ RGB
    แสงสะท้อน = พิกเซลที่สีใดสีหนึ่งเกือบชนเพดาน (specular highlight ทำให้เซนเซอร์อิ่มตัว) ทั้งจุดระยิบเล็กและดวงแสงใหญ่
    ไม่ใช้ "สว่างกว่ารอบๆ" (top-hat) เพราะลองแล้วจับตัวหลอดเลือดสีขาวไปด้วย
    นับเฉพาะในวงภาพกล้อง (fov = cx, cy, r) เพื่อไม่ให้นับขอบเลนส์ที่สว่างเป็นแสงสะท้อน'''
    h, w = image_rgb.shape[:2]
    scale = WORK_LONG_SIDE / max(h, w)
    small = cv2.resize(image_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = (small.max(axis=2) >= SATURATION_MIN).astype(np.uint8)
    inside = np.zeros_like(mask)
    cx, cy, r = fov
    cv2.circle(inside, (int(cx * scale), int(cy * scale)), int(r * scale), 1, -1)
    mask = cv2.dilate(mask & inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE_PX + 1, 2 * DILATE_PX + 1)))
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def mask_for_input(mask_full: np.ndarray, box: tuple, kind: str) -> np.ndarray:
    '''แปลง mask ภาพเต็มเป็น mask ของภาพ input 224x224 แบบเดียวกับ prepare() (ทั้งภาพ = ย่อทั้งภาพ, ครอป = ครอปแล้วย่อ)'''
    if kind == "crop":
        x0, y0, x1, y1 = box
        mask_full = mask_full[y0:y1, x0:x1]
    cover = cv2.resize(mask_full.astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA)
    return (cover > MASK_COVER).astype(np.uint8)


def shifted_mask(mask: np.ndarray, rng) -> np.ndarray:
    '''ชุดควบคุม: เลื่อน mask แบบวนรอบ (np.roll) ไปตำแหน่งสุ่ม ขนาด/รูปร่างเท่าเดิม แล้วตัดส่วนที่ทับแสงสะท้อนจริงออก'''
    dy, dx = rng.integers(40, 184, size=2)
    return np.roll(mask, (dy, dx), axis=(0, 1)) & (1 - mask)


def apply(image224: np.ndarray, mask224: np.ndarray, condition: str, rng) -> np.ndarray:
    '''ทำเงื่อนไขบนภาพ input 224x224 RGB | คืนภาพใหม่'''
    if condition == "full":
        return image224
    if condition == "glare_inpaint":
        return cv2.inpaint(image224, mask224, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    if condition == "random_inpaint":
        return cv2.inpaint(image224, shifted_mask(mask224, rng), INPAINT_RADIUS, cv2.INPAINT_TELEA)
    out = np.empty_like(image224)   # glare_only
    out[:] = GRAY
    out[mask224 > 0] = image224[mask224 > 0]
    return out


# ============ 4. QA ============
def run_qa(table: pd.DataFrame, n: int = 12):
    '''ภาพ QA: แต่ละแถว = 1 ภาพถ่าย | ภาพครอป, mask (แดง), glare_inpaint, random_inpaint, glare_only, ภาพทั้งภาพ + mask'''
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for _, row in table.sample(n, random_state=RANDOM_SEED).iterrows():
        image = np.asarray(Image.open(RAW_DIR / row["raw_path"]).convert("RGB"))
        box = (row["crop_x0"], row["crop_y0"], row["crop_x1"], row["crop_y1"])
        full_mask = glare_mask(image, (row["fov_cx"], row["fov_cy"], row["fov_r"]))
        cells = []
        for kind in ("crop", "full"):
            img, m = prepare(image, box, kind), mask_for_input(full_mask, box, kind)
            shown = img.copy(); shown[m > 0] = (255, 0, 0)
            if kind == "crop":
                cells += [img, shown] + [apply(img, m, c, rng) for c in CONDITIONS[1:]]
            else:
                cells.append(shown)
        line = np.hstack([cv2.cvtColor(c, cv2.COLOR_RGB2BGR) for c in cells])
        cv2.putText(line, f"{row['photo']} glare(crop)={m.mean() * 100:.1f}%", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        rows.append(line)
    out = OUT_DIR / "glare_mask_qa.jpg"
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"[QA] คอลัมน์: crop | crop+mask(แดง) | glare_inpaint | random_inpaint | glare_only | whole+mask -> {out}")


# ============ 5. Main ============
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa", action="store_true", help="วาดภาพ QA ของ mask แสงสะท้อนเท่านั้น")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    table = test_originals()   # มีคอลัมน์กรอบครอป + วงภาพ (fov_cx, fov_cy, fov_r) จาก crop_boxes.csv อยู่แล้ว
    labels = table["label"].to_numpy()
    print(f"[1] ภาพ original ของ test fold 1: {len(table)} ภาพถ่าย | {table['label'].nunique()} รอยเย็บ | device={DEVICE}")
    if args.qa:
        run_qa(table)
        raise SystemExit

    # เตรียมภาพทุกเงื่อนไข x ทุกแบบเตรียมภาพไว้ครั้งเดียว (ใช้ซ้ำกับ DeiT-B และ Swin-B) + เก็บสัดส่วนแสงสะท้อน
    rng = np.random.default_rng(RANDOM_SEED)
    prepared = {(kind, c): [] for kind in ("full", "crop") for c in CONDITIONS}
    coverage = {"full": [], "crop": []}
    for k, row in table.iterrows():
        image = np.asarray(Image.open(RAW_DIR / row["raw_path"]).convert("RGB"))   # PIL ไม่หมุนตาม EXIF เหมือน pipeline เดิม
        box = (row["crop_x0"], row["crop_y0"], row["crop_x1"], row["crop_y1"])
        full_mask = glare_mask(image, (row["fov_cx"], row["fov_cy"], row["fov_r"]))
        for kind in ("full", "crop"):
            img, m = prepare(image, box, kind), mask_for_input(full_mask, box, kind)
            coverage[kind].append(m.mean() * 100)
            for c in CONDITIONS:
                prepared[(kind, c)].append(apply(img, m, c, rng))
        if (k + 1) % 100 == 0:
            print(f"    เตรียมภาพแล้ว {k + 1}/{len(table)}", flush=True)
    for kind, values in coverage.items():
        print(f"[2] สัดส่วนพิกเซลแสงสะท้อนใน input ({kind}): mean={np.mean(values):.2f}%  median={np.median(values):.2f}%  max={np.max(values):.2f}%")

    results = []
    for run, (project_dir, backbone, kind) in RUNS.items():
        encoder = load_encoder(project_dir, backbone)
        full_emb = None
        for c in CONDITIONS:
            emb = embed(encoder, prepared[(kind, c)])
            if c == "full":
                full_emb = emb
            metrics = cross_photo_retrieval(emb, labels)
            metrics["cos_to_full"] = float((emb * full_emb).sum(axis=1).mean())   # embedding เปลี่ยนจากภาพปกติแค่ไหน (1 = ไม่เปลี่ยน)
            results.append({"run": run, "condition": c, **{m: round(v, 2) if isinstance(v, float) else v for m, v in metrics.items()}})
            print(f"[3] {run:<14} {c:<15} R@1={metrics['R@1']:6.2f}  R@5={metrics['R@5']:6.2f}  mAP={metrics['mAP']:6.2f}  "
                  f"(สุ่ม {metrics['chance_R@1']:.2f})  cos_to_full={metrics['cos_to_full']:.3f}", flush=True)
        del encoder
        torch.cuda.empty_cache()

    out = OUT_DIR / "glare_reliance_fold1.csv"
    pd.DataFrame(results).to_csv(out, index=False)
    print(f"\n[4] บันทึก -> {out}")
    print(pd.DataFrame(results).pivot(index="run", columns="condition", values="R@1")[CONDITIONS].to_string())
