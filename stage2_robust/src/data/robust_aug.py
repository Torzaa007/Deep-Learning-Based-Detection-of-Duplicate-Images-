"""
Augmentation ตอนเทรนของการทดลองที่ 2 (exp2_robust) — สุ่มใหม่ทุกครั้งที่โหลดภาพ (anchor/positive/negative ได้คนละแบบ)
เป้าหมาย: ตัดทางลัดที่ใช้จำ "ภาพถ่ายใบนี้/session นี้" แทนตัวหลอดเลือด เพื่อให้หาเจอแม้ถ่ายใหม่คนละ session
    d1 SyntheticGlare   : แปะจุดแสงสะท้อนปลอมตำแหน่งสุ่ม -> ลายแสงสะท้อนไม่ใช่ลายนิ้วมือของภาพอีกต่อไป
    d2 LightingJitter   : สุ่ม white balance (gain รายช่องสี) + gamma -> ไฟ/กล้องต่าง session (ช่วยจุดอ่อน hue ด้วย)
    d3 BackgroundShift  : เปลี่ยนสี/ความสว่างเฉพาะพื้นเขียว แบบไม่สม่ำเสมอ -> สี/ลายพื้นหลังไม่ใช่ตัวจำ
ทุกตัวรับ/คืน PIL RGB ขนาดเท่าเดิม (ใช้ก่อน T.Resize ใน build_transforms)
"""
import cv2
import numpy as np
from PIL import Image

# ---- d1 แสงสะท้อนปลอม ----
GLARE_P = 0.5               # โอกาสใส่แสงสะท้อนปลอมต่อภาพ | เพิ่ม = โมเดลชินกับแสงมากขึ้นแต่เห็นภาพสะอาดน้อยลง
SPARKLE_RANGE = (30, 300)   # จำนวนจุดระยิบเล็ก (แบบประกายบนแผ่นพื้นหลัง) | เพิ่ม = รกขึ้น (ของจริง ~3-10% ของภาพ)
BLOB_RANGE = (0, 3)         # จำนวนดวงแสงใหญ่ | เพิ่ม = บังหลอดเลือดบ่อยขึ้น
BLOB_RADIUS = (4, 22)       # รัศมีดวงแสงใหญ่ (px ที่ 224)
# ---- d2 แสง/สี ----
LIGHT_P = 0.8               # โอกาสเปลี่ยนแสง/สี
CHANNEL_GAIN = 0.15         # gain รายช่องสี สุ่มใน 1±ค่านี้ (white balance) | เพิ่ม = สีเพี้ยนแรงขึ้น
GAMMA_RANGE = (0.8, 1.25)   # gamma | กว้างขึ้น = มืด/สว่างต่างกันมากขึ้น
# ---- d3 พื้นหลัง ----
BG_P = 0.5                  # โอกาสเปลี่ยนพื้นหลัง
GREEN_A_MAX = -8            # พื้นเขียว = a* (Lab) ต่ำกว่านี้ (ค่าเดียวกับ roi_detect.py)
BG_HUE_SHIFT = 10           # เลื่อน hue ของพื้นเขียว ±ค่านี้ (หน่วย OpenCV 0-179 -> ±20 องศา)
BG_SV_SCALE = 0.25          # คูณ saturation/value ของพื้นเขียว 1±ค่านี้
BG_FIELD_AMP = 0.15         # ความไม่สม่ำเสมอของแสงบนพื้น (สนามสุ่มความถี่ต่ำ) ±ค่านี้ | เพิ่ม = พื้นด่างขึ้น


class SyntheticGlare:
    def __call__(self, img):
        rng = np.random.default_rng()   # seed ใหม่จาก OS ทุกครั้ง -> DataLoader worker แต่ละตัวไม่สุ่มซ้ำกัน
        if rng.random() > GLARE_P:
            return img
        arr = np.asarray(img).astype(np.float32)
        h, w = arr.shape[:2]
        alpha = np.zeros((h, w), np.float32)
        for _ in range(rng.integers(*SPARKLE_RANGE)):
            cv2.circle(alpha, (rng.integers(w), rng.integers(h)), int(rng.choice([0, 1, 1, 2])), 1.0, -1)
        for _ in range(rng.integers(BLOB_RANGE[0], BLOB_RANGE[1] + 1)):
            r = rng.integers(*BLOB_RADIUS)
            axes = (r, max(2, int(r * rng.uniform(0.3, 1.0))))
            cv2.ellipse(alpha, (rng.integers(w), rng.integers(h)), axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
        alpha = cv2.GaussianBlur(alpha, (0, 0), rng.uniform(0.5, 1.5)).clip(0, 1)[..., None]   # ขอบฟุ้งเหมือนแสงจริง
        tint = np.array([255, 255, rng.uniform(215, 255)], np.float32)                           # ขาว-อมเหลืองเล็กน้อย
        return Image.fromarray((arr * (1 - alpha) + tint * alpha).clip(0, 255).astype(np.uint8))


class LightingJitter:
    def __call__(self, img):
        rng = np.random.default_rng()   # seed ใหม่จาก OS ทุกครั้ง -> DataLoader worker แต่ละตัวไม่สุ่มซ้ำกัน
        if rng.random() > LIGHT_P:
            return img
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = arr * rng.uniform(1 - CHANNEL_GAIN, 1 + CHANNEL_GAIN, size=3)
        arr = arr.clip(0, 1) ** rng.uniform(*GAMMA_RANGE)
        return Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8))


class BackgroundShift:
    def __call__(self, img):
        rng = np.random.default_rng()   # seed ใหม่จาก OS ทุกครั้ง -> DataLoader worker แต่ละตัวไม่สุ่มซ้ำกัน
        if rng.random() > BG_P:
            return img
        arr = np.asarray(img)
        a_star = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[:, :, 1].astype(np.int16) - 128
        mask = cv2.GaussianBlur((a_star < GREEN_A_MAX).astype(np.float32), (0, 0), 2)[..., None]   # ขอบนุ่ม ไม่เกิดรอยตัด
        if mask.mean() < 0.05:   # ไม่มีพื้นเขียว (เช่นภาพ hue_p30 ที่สีเพี้ยนไปแล้ว) -> ข้าม
            return img
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-BG_HUE_SHIFT, BG_HUE_SHIFT)) % 180
        hsv[..., 1] *= rng.uniform(1 - BG_SV_SCALE, 1 + BG_SV_SCALE)
        field = cv2.resize(rng.uniform(-1, 1, (4, 4)).astype(np.float32), arr.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        hsv[..., 2] *= rng.uniform(1 - BG_SV_SCALE, 1 + BG_SV_SCALE) * (1 + BG_FIELD_AMP * field)
        shifted = cv2.cvtColor(hsv.clip(0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        return Image.fromarray((arr * (1 - mask) + shifted * mask).astype(np.uint8))
