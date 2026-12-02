"""
แผนภาพ workflow หน้าเดียวสำหรับโปสเตอร์: ขั้นที่ 1 เทียบ 8 แบบจำลอง (ภาพเต็ม) -> ขั้นที่ 2 นำ 2 แบบจำลองที่ดีที่สุดมาปรับการเตรียมภาพ
ภาพย่อทุกภาพมาจากภาพจริง PF29_2_I(1) (07_pipeline_node_images + readydata_whole) | ตัวเลขจาก 01_exp1_results และ 05_new_duplicate_definition
ผลลัพธ์: workflow_poster.svg (เวกเตอร์ ขยายได้ไม่แตก), .pdf, .png (กว้าง 4800 px)
รัน: PYTHONPATH=<cairosvg dir> python make_poster.py
"""
# ============ 1. Imports ============
import base64, io
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from PIL import Image
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

# ============ 2. Config ============
OUT = Path(__file__).resolve().parent
ROOT = Path(f"{PROCESS_ROOT}/12_Anast_3Fold")
NODES = ROOT / "presentation/07_pipeline_node_images"
WHOLE = ROOT / "readydata_whole/Fold_3/PF/Anastomosis29/P2"
W, H = 1600, 1000                      # ขนาดหน้า (หน่วย SVG) | PNG ส่งออกที่ 3 เท่า = 4800 px
PNG_SCALE = 3                          # เพิ่ม = PNG คมขึ้นสำหรับพิมพ์โปสเตอร์ใหญ่ แต่ไฟล์ใหญ่ขึ้น
FONT = "DejaVu Sans, Arial, sans-serif"
INK, MUTED, LINE = "#16202c", "#5a6472", "#7d8796"
S1, S1_BG = "#2a6fbb", "#f2f7fd"       # สีขั้นที่ 1 (น้ำเงิน)
S2, S2_BG = "#d4612a", "#fdf5ef"       # สีขั้นที่ 2 (ส้ม)
MODEL = "#13294b"                      # กล่องแบบจำลอง

new = pd.read_csv(ROOT / "presentation/05_new_duplicate_definition/old_vs_new_definition.csv", index_col=0)
r1 = pd.read_csv(ROOT / "presentation/01_exp1_results/bootstrap_ci95.csv").set_index("model")["R@1_mean"]
r1_s2 = pd.read_csv(ROOT / "presentation/03_exp2_results/mean_std_top1.csv", index_col=0)["label_R@1"].str.split(" ").str[0].astype(float)
val = lambda exp, m, c: new[(new.exp == exp) & (new.index == m)][f"{c}_new"].item()

svg = []
add = svg.append


# ============ 3. ตัวช่วยวาด ============
def b64(img: Image.Image, px: int) -> str:
    img = img.convert("RGB")
    img.thumbnail((px, px * 4), Image.LANCZOS)
    buf = io.BytesIO(); img.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def text(x, y, s, size=14, weight=400, color=INK, anchor="start", style=""):
    add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{color}" '
        f'text-anchor="{anchor}" {style}>{escape(s)}</text>')


def lines(x, y, rows, size=14, gap=1.35, **kw):
    for k, s in enumerate(rows):
        text(x, y + k * size * gap, s, size=size, **kw)


def rect(x, y, w, h, fill="#fff", stroke=LINE, r=10, sw=1.5, dash=""):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
        + (f'stroke-dasharray="{dash}" ' if dash else "") + "/>")


def image(x, y, w, h, img: Image.Image, stroke=LINE, fit="slice"):
    """fit: slice = ตัดภาพให้เต็มกรอบ (ภาพถ่าย) | meet = แสดงทั้งภาพ ไม่ตัด (กราฟ)"""
    add(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="{b64(img, int(max(w, h) * 2))}" preserveAspectRatio="xMidYMid {fit}"/>')
    rect(x, y, w, h, fill="none", stroke=stroke, r=0, sw=1)


def thumb(x, y, size, img, caption, color=INK, sub=None):
    """ภาพย่อ + คำบรรยายใต้ภาพ (1-2 บรรทัด)"""
    image(x, y, size, size, img)
    text(x + size / 2, y + size + 20, caption, size=14, weight=700, anchor="middle", color=color)
    if sub:
        text(x + size / 2, y + size + 38, sub, size=12.5, anchor="middle", color=MUTED)


def arrow(x1, y1, x2, y2, color=LINE):
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2.2" marker-end="url(#ah)"/>')


def path(d, color=LINE, head=True):
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2" ' + ('marker-end="url(#ah)"' if head else "") + "/>")


def badge(x, y, label, color):
    rect(x, y, 104, 30, fill=color, stroke=color, r=15)
    text(x + 52, y + 21, label, size=15, weight=700, color="#fff", anchor="middle")


def grid2(imgs) -> Image.Image:
    t = 224; c = Image.new("RGB", (2 * t + 6, 2 * t + 6), "white")
    for k, im in enumerate(imgs):
        c.paste(im.convert("RGB").resize((t, t)), ((k % 2) * (t + 6), (k // 2) * (t + 6)))
    return c


def threshold_chart() -> Image.Image:
    """กราฟจิ๋วแบบรูป 4.2: การกระจายค่าความคล้ายของคู่ภาพ validation (DeiT-B ขั้นที่ 2 รอบที่ 1, นิยามใหม่) + เส้นค่าเกณฑ์
    สีเดียวกับรูป 4.2: น้ำเงิน = ซ้ำ, ส้ม = ต่างมุมมองตำแหน่งเดียวกัน, เขียว = ต่างโฟลเดอร์"""
    import re
    import numpy as np
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(ROOT / "exp2_robust/DeiT-B/project/outputs/pairwise_sim/val_pairs_with_sim_fold1.csv")
    thr = pd.read_csv(ROOT / "presentation/05_new_duplicate_definition/per_fold_newdef.csv").query(
        "exp == 'exp2_robust' and model == 'DeiT-B' and fold == 1")["val_threshold"].item()
    view = lambda p: re.sub(r"\(\d+\)$", "", re.match(r"^(.+?_\d+_[A-Za-z]+(?:\(\d+\))?)_", Path(p).stem).group(1))
    same_view = d["img1"].map(view) == d["img2"].map(view)
    groups = {("#2a78d6", "duplicate"): d[(d.label == 1) | ((d.type == "hard_negative_same_folder") & same_view)].sim,
              ("#eb6834", "other view"): d[(d.type == "hard_negative_same_folder") & ~same_view].sim,
              ("#1baf7a", "other folder"): d[d.type == "easy_negative_cross_folder"].sim}
    print(f"[กราฟค่าเกณฑ์] val pairs {len(d):,} คู่ | threshold {thr:.3f} | " + " ".join(f"{lab}:{len(v)}" for (_, lab), v in groups.items()))
    fig, ax = plt.subplots(figsize=(3.0, 1.92), dpi=300)
    bins = np.arange(-0.5, 1.0001, 0.025)
    for (c, lab), v in groups.items():
        w = np.full(len(v), 100 / len(v))
        ax.hist(v, bins=bins, weights=w, histtype="stepfilled", color=c, alpha=0.25)
        ax.hist(v, bins=bins, weights=w, histtype="step", color=c, lw=1.4, label=lab)
    ax.legend(loc="upper left", frameon=False, fontsize=8, handlelength=0.9, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)
    ax.axvline(thr, color=INK, ls="--", lw=1.4)
    ax.text(thr - 0.03, ax.get_ylim()[1] * 0.92, f"{thr:.3f}", ha="right", va="top", fontsize=10, fontweight="bold", color=INK)
    ax.set_yticks([]); ax.set_xticks([0, 0.5, 1.0]); ax.tick_params(labelsize=8, length=2)
    ax.set_xlabel("cosine similarity", fontsize=8.5, labelpad=1)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    return Image.open(buf)


node = lambda n: Image.open(NODES / n)
whole = lambda k: Image.open(WHOLE / f"PF29_2_I(1)_{k}.png")

# ============ 4. หน้า ============
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
add(f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker></defs>')
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
text(40, 52, "Workflow: Detecting Duplicate Vascular Anastomosis Images", size=30, weight=700)
text(40, 82, "Two-stage experiment  ·  stitch-level split: 3 folds for training/validation + held-out Test Fold  ·  results = mean of 3 rounds",
     size=15, color=MUTED)

# ---------- ขั้นที่ 1 ----------
rect(24, 104, 1552, 330, fill=S1_BG, stroke=S1, r=16, sw=2)
badge(44, 120, "STAGE 1", S1)
text(164, 142, "Compare 8 architectures on whole images", size=22, weight=700, color=S1)
TS, TY = 130, 178                                    # ขนาด/ตำแหน่งภาพย่อขั้นที่ 1
thumb(50, TY, TS, node("input_image_raw.png"), "Raw photo", sub="3024 × 4032 px")
thumb(220, TY, TS, whole("original"), "Resize 224 × 224", sub="whole image")
thumb(390, TY, TS, grid2([whole(k) for k in ["hue_p30", "rotate_10deg", "blur_1", "crop_10pct"]]),
      "Offline augment ×10", sub="+ zero padding")
for a, b in [(180, 220), (350, 390), (520, 560)]:
    arrow(a, TY + TS / 2, b, TY + TS / 2)
# กล่อง 8 แบบจำลอง
rect(560, 172, 420, 170, fill="#fff", stroke=MODEL, r=12, sw=2)
add(f'<rect x="560" y="172" width="420" height="38" rx="12" fill="{MODEL}"/><rect x="560" y="196" width="420" height="14" fill="{MODEL}"/>')
text(770, 197, "Train 8 models  ·  Triplet loss", size=16, weight=700, color="#fff", anchor="middle")
text(590, 236, "CNN", size=14, weight=700, color=MUTED); text(790, 236, "Transformer", size=14, weight=700, color=MUTED)
for k, m in enumerate(["ResNet-50", "EfficientNet-B0", "MobileNetV2", "VGG-16"]):
    text(590, 262 + k * 22, m, size=15)
for k, m in enumerate(["ViT-B/16", "DeiT-B", "Swin-B", "BEiT-Base"]):
    best = m in ("DeiT-B", "Swin-B")
    text(790, 262 + k * 22, m + ("  ★" if best else ""), size=15, weight=700 if best else 400, color=S2 if best else INK)
arrow(980, 257, 1032, 257)
# ประเมินผล
rect(1032, 172, 206, 170, fill="#fff", stroke=LINE, r=12)
text(1135, 200, "Evaluate on Test Fold", size=16, weight=700, anchor="middle")
lines(1046, 232, ["• Recall@1 + 95% CI", "• mAP", "• F1-score (threshold", "\u00a0\u00a0\u00a0from validation pairs)", "• End-to-End Accuracy"], size=14)
arrow(1238, 257, 1290, 257)
# คัดเลือก
rect(1290, 172, 266, 170, fill="#fff", stroke=S2, r=12, sw=2)
text(1423, 200, "Select the 2 best", size=16, weight=700, anchor="middle", color=S2)
for k, m in enumerate(["DeiT-B", "Swin-B"]):
    rect(1312 + k * 120, 214, 104, 32, fill=S2, stroke=S2, r=16)
    text(1364 + k * 120, 236, m, size=15, weight=700, color="#fff", anchor="middle")
lines(1306, 272, ["Recall@1 CIs overlap, so decide", "by mAP and F1-score:", "only these two are top-2 in both"], size=13, color=MUTED)
text(1423, 380, f"Recall@1  DeiT-B {r1['DeiT-B']:.2f}%  ·  Swin-B {r1['Swin-B']:.2f}%", size=13.5, anchor="middle", color=MUTED)
text(1423, 400, f"F1  DeiT-B {val('exp1_whole', 'DeiT-B', 'pair_f1'):.2f}%  ·  Swin-B {val('exp1_whole', 'Swin-B', 'pair_f1'):.2f}%",
     size=13.5, anchor="middle", color=MUTED)
path("M1423 410 L1423 470", color=S2)                  # ลูกศรลงขั้นที่ 2
text(1433, 455, "DeiT-B, Swin-B", size=13, weight=700, color=S2)

# ---------- ขั้นที่ 2 ----------
rect(24, 474, 1552, 486, fill=S2_BG, stroke=S2, r=16, sw=2)
badge(44, 490, "STAGE 2", S2)
text(164, 512, "Improve preprocessing for the 2 best models", size=22, weight=700, color=S2)
TS2, TY2 = 110, 540
pre = [("input_image_raw.png", "Raw photo", None), ("pre1_centre_crop.png", "Centre crop", "inside the lens circle"),
       ("pre2_resize224.png", "Resize 224 × 224", None), ("pre3_glare_removal.png", "Glare removal", "inpainting"),
       ("pre4_data_augment_2x2.png", "Augment ×10", "offline + zero padding")]
for k, (f, cap, sub) in enumerate(pre):
    x = 50 + k * 148
    thumb(x, TY2, TS2, node(f), cap, sub=sub)
    if k:
        arrow(x - 30, TY2 + TS2 / 2, x, TY2 + TS2 / 2)
# Robust augment (Triplet 3 ภาพ)
RX = 782
arrow(RX - 30, TY2 + TS2 / 2, RX, TY2 + TS2 / 2)
trip = Image.open(NODES / "robust_augment_triplet.png")
image(RX, TY2, 3 * TS2 + 12, TS2, trip)
for k, lab in enumerate(["Anchor", "Duplicate", "Non-dup."]):
    text(RX + TS2 / 2 + k * (TS2 + 6), TY2 + TS2 + 20, lab, size=13, anchor="middle", color=MUTED)
text(RX + (3 * TS2 + 12) / 2, TY2 + TS2 + 40, "Triplet + Robust augment (training only)", size=14, weight=700, anchor="middle")
# แบบจำลอง
MX, MW = 1150, 160
arrow(RX + 3 * TS2 + 12, TY2 + TS2 / 2, MX, TY2 + TS2 / 2)
rect(MX, TY2, MW, TS2, fill=MODEL, stroke=MODEL, r=14)
lines(MX + MW / 2, TY2 + 42, ["Train", "DeiT-B / Swin-B"], size=15, weight=700, color="#fff", anchor="middle")
text(MX + MW / 2, TY2 + 90, "Triplet loss", size=13, color="#c9d3e3", anchor="middle")
# แถวล่าง: ฐานข้อมูล / ค่าเกณฑ์ / ทดสอบ
BY, BH = 760, 120
path(f"M{MX + MW / 2} {TY2 + TS2} L{MX + MW / 2} 718 L150 718")              # ส่งแบบจำลองที่ฝึกแล้วไปใช้ทุกช่วง
for x in (150, 395, 830):
    arrow(x, 718, x, BY)
rect(50, BY, 200, BH, fill="#fff", stroke=LINE, r=12)
add(f'<path d="M125 {BY + 26} a25 7 0 0 1 50 0 v30 a25 7 0 0 1 -50 0 z" fill="#e8eef8" stroke="{MODEL}" stroke-width="1.5"/>'
    f'<path d="M125 {BY + 26} a25 7 0 0 0 50 0" fill="none" stroke="{MODEL}" stroke-width="1.5"/>')
text(150, BY + 88, "FAISS vector DB", size=15, weight=700, anchor="middle")
text(150, BY + 107, "embeddings of training images", size=12, anchor="middle", color=MUTED)
rect(295, BY, 200, BH + 50, fill="#fff", stroke=LINE, r=12)
text(395, BY + 22, "Threshold", size=15, weight=700, anchor="middle")
image(303, BY + 28, 184, 118, threshold_chart(), stroke="#ffffff", fit="meet")
text(395, BY + 161, "best F1 on validation pairs", size=12, anchor="middle", color=MUTED)
rect(540, BY, 580, BH + 50, fill="#fff", stroke=LINE, r=12)
text(830, BY + 26, "Test: search top-5 in FAISS, then Top-1 similarity ≥ threshold ?", size=14.5, weight=700, anchor="middle")
top5 = Image.open(NODES / "search_top5.png")
image(560, BY + 40, 540, 540 * top5.height / top5.width, top5)
text(830, BY + BH + 38, "Top-5 of the example query: all the same stitch, position and view", size=12.5, anchor="middle", color=MUTED)
arrow(495, BY + BH / 2, 540, BY + BH / 2)
path(f"M150 {BY + BH} L150 {BY + BH + 62} L520 {BY + BH + 62} L520 {BY + BH + 20} L540 {BY + BH + 20}")   # อ้อมใต้กล่อง Threshold
arrow(1120, BY + 85, 1178, BY + 85)
rect(1178, BY + 45, 136, 80, fill=S2, stroke=S2, r=40)
lines(1246, BY + 80, ["Duplicate /", "Not duplicate"], size=15, weight=700, color="#fff", anchor="middle")
# ผลลัพธ์
rect(1340, 540, 216, 400, fill="#fff", stroke=S2, r=12, sw=2)
text(1448, 568, "Results on Test Fold", size=16, weight=700, anchor="middle")
text(1448, 588, "Stage 1 → Stage 2", size=12.5, anchor="middle", color=MUTED)
y = 620
for m in ["DeiT-B", "Swin-B"]:
    text(1356, y, m, size=15, weight=700, color=S2)
    for name, a, b in [("Recall@1", r1[m], r1_s2[m]), ("F1-score", val("exp1_whole", m, "pair_f1"), val("exp2_robust", m, "pair_f1")),
                       ("End-to-End", val("exp1_whole", m, "end_to_end_acc"), val("exp2_robust", m, "end_to_end_acc"))]:
        y += 26
        text(1356, y, name, size=13, color=MUTED)
        text(1540, y, f"{a:.2f} → {b:.2f}", size=13.5, weight=700, anchor="end")
    y += 44
lines(1356, y + 6, ["Duplicate = same stitch,", "position and view", "(incl. re-shots of that view)"], size=12, color=MUTED)
text(40, 985, "Data: 1,951 photos · 9 participants · 65 stitches · 4 views per position (front, back, inside, outside)", size=13, color=MUTED)

# ---------- ป้ายบนลูกศร: บอกสั้น ๆ ว่าแต่ละเส้นส่งอะไร (ขอบขาวรอบตัวอักษรให้อ่านได้บนเส้น) ----------


def elabel(x, y, s, anchor="middle", color=MUTED):
    """ป้ายบนลูกศร: วาดขอบขาวเป็นชั้นล่างก่อน แล้วค่อยวาดตัวอักษรทับ (cairosvg ไม่รองรับ paint-order)"""
    text(x, y, s, size=11, weight=700, color="#ffffff", anchor=anchor, style='stroke="#ffffff" stroke-width="5" stroke-linejoin="round"')
    text(x, y, s, size=11, weight=700, color=color, anchor=anchor)


elabel(1006, 246, "models")                 # Train -> Evaluate
elabel(1264, 246, "scores")                 # Evaluate -> Select
elabel(700, 712, "trained model (image → 512-d vector)")   # เส้นแบ่งไปใช้ 3 ส่วน
elabel(517, BY + BH / 2 - 8, "value")       # Threshold -> Test
elabel(335, BY + BH + 57, "vectors + labels")   # FAISS -> Test
elabel(1149, BY + 77, "Top-1")              # Test -> ผลลัพธ์
text(1316, 512, "Validation & test images: crop → resize → glare removal only (no augmentation)",
     size=12.5, color=MUTED, anchor="end", style='font-style="italic"')

add("</svg>")

# ============ 5. บันทึก ============
svg_text = "\n".join(svg)
(OUT / "workflow_poster.svg").write_text(svg_text, encoding="utf-8")
print("[1] SVG", OUT / "workflow_poster.svg", f"{len(svg_text) / 1e6:.1f} MB")
import cairosvg   # noqa: E402
cairosvg.svg2png(bytestring=svg_text.encode(), write_to=str(OUT / "workflow_poster.png"), scale=PNG_SCALE)
cairosvg.svg2pdf(bytestring=svg_text.encode(), write_to=str(OUT / "workflow_poster.pdf"))
print("[2] PNG", Image.open(OUT / "workflow_poster.png").size, "| PDF", OUT / "workflow_poster.pdf")
