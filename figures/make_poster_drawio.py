"""
workflow โปสเตอร์ฉบับแก้ไขได้ (draw.io) — โครงเดียวกับ make_poster.py
ทุกกล่อง ข้อความ ลูกศร และภาพย่อเป็น object แยก ลาก/แก้ข้อความ/เปลี่ยนสีใน draw.io ได้ (ภาพฝังในไฟล์ ไม่ต้องมีไฟล์ภาพแยก)
ลูกศรผูกกับกล่องต้นทาง/ปลายทาง -> ย้ายกล่องแล้วลูกศรตามไปด้วย
รัน: python make_poster_drawio.py   ผลลัพธ์: workflow_poster.drawio
"""
# ============ 1. Imports ============
import base64, io, itertools
from pathlib import Path
from xml.sax.saxutils import quoteattr

import pandas as pd
from PIL import Image
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

# ============ 2. Config ============
OUT = Path(__file__).resolve().parent
ROOT = Path(f"{PROCESS_ROOT}/12_Anast_3Fold")
NODES = ROOT / "presentation/07_pipeline_node_images"
WHOLE = ROOT / "readydata_whole/Fold_3/PF/Anastomosis29/P2"
W, H = 1600, 1000
FONT = "Helvetica"                     # เปลี่ยนใน draw.io ได้ (เช่น TH Sarabun New ถ้าแก้เป็นภาษาไทย)
IMG_PX = 260                           # ความละเอียดภาพที่ฝัง (px ด้านยาว) | เพิ่ม = คมขึ้นตอนขยาย แต่ไฟล์ใหญ่ขึ้น
INK, MUTED, LINE = "#16202c", "#5a6472", "#7d8796"
S1, S1_BG, S2, S2_BG, MODEL = "#2a6fbb", "#f2f7fd", "#d4612a", "#fdf5ef", "#13294b"

new = pd.read_csv(ROOT / "presentation/05_new_duplicate_definition/old_vs_new_definition.csv", index_col=0)
r1 = pd.read_csv(ROOT / "presentation/01_exp1_results/bootstrap_ci95.csv").set_index("model")["R@1_mean"]
r1_s2 = pd.read_csv(ROOT / "presentation/03_exp2_results/mean_std_top1.csv", index_col=0)["label_R@1"].str.split(" ").str[0].astype(float)
val = lambda exp, m, c: new[(new.exp == exp) & (new.index == m)][f"{c}_new"].item()

cells, ids = [], itertools.count(2)


# ============ 3. ตัวช่วยสร้าง mxCell ============
def vertex(x, y, w, h, value, style):
    cid = f"n{next(ids)}"
    cells.append(f'<mxCell id="{cid}" value={quoteattr(value)} style={quoteattr(style)} vertex="1" parent="1">'
                 f'<mxGeometry x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" as="geometry"/></mxCell>')
    return cid


def edge(src, tgt, color=LINE, points=(), exit=None, entry=None, label=""):
    """ลูกศรผูกกล่อง src -> tgt | points = จุดหักมุม (สำหรับเส้นที่ต้องอ้อม) | exit/entry = (x, y) สัดส่วนบนขอบกล่อง"""
    cid = f"e{next(ids)}"
    st = f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor={color};strokeWidth=2;endArrow=block;endFill=1;fontSize=12;fontColor={color};fontStyle=1;"
    if exit:
        st += f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;"
    if entry:
        st += f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;"
    pts = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points)
    cells.append(f'<mxCell id="{cid}" value={quoteattr(label)} style={quoteattr(st)} edge="1" parent="1" source="{src}" target="{tgt}">'
                 f'<mxGeometry relative="1" as="geometry">' + (f'<Array as="points">{pts}</Array>' if pts else "") + "</mxGeometry></mxCell>")


def text(x, y, w, h, s, size=14, bold=False, color=INK, align="center", valign="middle", italic=False):
    style = (f"text;html=1;whiteSpace=wrap;align={align};verticalAlign={valign};fontFamily={FONT};fontSize={size};"
             f"fontColor={color};fontStyle={(1 if bold else 0) + (2 if italic else 0)};spacing=0;")
    return vertex(x, y, w, h, s, style)


def box(x, y, w, h, s="", fill="#ffffff", stroke=LINE, r=12, sw=1.5, size=14, bold=False, color=INK, align="center", valign="middle"):
    style = (f"rounded=1;arcSize={r};absoluteArcSize=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};"
             f"fontFamily={FONT};fontSize={size};fontColor={color};fontStyle={1 if bold else 0};align={align};verticalAlign={valign};spacing=10;")
    return vertex(x, y, w, h, s, style)


def picture(x, y, w, h, img: Image.Image):
    img = img.convert("RGB")
    img.thumbnail((IMG_PX * max(1, round(w / h)), IMG_PX), Image.LANCZOS)
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=88)
    data = base64.b64encode(buf.getvalue()).decode()
    style = f"shape=image;imageAspect=0;aspect=fixed;verticalLabelPosition=bottom;verticalAlign=top;image=data:image/jpeg,{data};imageBorder={LINE};"
    return vertex(x, y, w, h, "", style)


def thumb(x, y, size, img, caption, sub=None):
    cid = picture(x, y, size, size, img)
    text(x - 20, y + size + 6, size + 40, 20, caption, size=14, bold=True)
    if sub:
        text(x - 25, y + size + 26, size + 50, 18, sub, size=12, color=MUTED)
    return cid


def grid2(imgs) -> Image.Image:
    t = 224; c = Image.new("RGB", (2 * t + 6, 2 * t + 6), "white")
    for k, im in enumerate(imgs):
        c.paste(im.convert("RGB").resize((t, t)), ((k % 2) * (t + 6), (k // 2) * (t + 6)))
    return c


node = lambda n: Image.open(NODES / n)
whole = lambda k: Image.open(WHOLE / f"PF29_2_I(1)_{k}.png")
pill = lambda x, y, w, h, s, color: box(x, y, w, h, s, fill=color, stroke=color, r=h, size=15, bold=True, color="#ffffff")

# ============ 4. หัวเรื่อง ============
text(40, 26, 1300, 40, "Workflow: Detecting Duplicate Vascular Anastomosis Images", size=30, bold=True, align="left")
text(40, 68, 1400, 22, "Two-stage experiment  ·  stitch-level split: 3 folds for training/validation + held-out Test Fold  ·  results = mean of 3 rounds",
     size=15, color=MUTED, align="left")

# ============ 5. ขั้นที่ 1 ============
box(24, 104, 1552, 330, fill=S1_BG, stroke=S1, r=16, sw=2)
pill(44, 120, 104, 30, "STAGE 1", S1)
text(164, 120, 900, 30, "Compare 8 architectures on whole images", size=22, bold=True, color=S1, align="left")
TS, TY = 130, 178
a = thumb(50, TY, TS, node("input_image_raw.png"), "Raw photo", "3024 × 4032 px")
b = thumb(220, TY, TS, whole("original"), "Resize 224 × 224", "whole image")
c = thumb(390, TY, TS, grid2([whole(k) for k in ["hue_p30", "rotate_10deg", "blur_1", "crop_10pct"]]), "Augment ×10", "offline + zero padding")
models = box(560, 172, 420, 170, fill="#ffffff", stroke=MODEL, sw=2, valign="top", align="left", size=15,
             s="<div style='background:#13294b;color:#fff;font-weight:bold;text-align:center;padding:8px;margin:-10px -10px 8px -10px;"
               "border-radius:10px 10px 0 0'>Train 8 models · Triplet loss</div>"
               "<table style='width:100%;font-size:15px'><tr><td><b style='color:#5a6472'>CNN</b></td><td><b style='color:#5a6472'>Transformer</b></td></tr>"
               "<tr><td>ResNet-50</td><td>ViT-B/16</td></tr>"
               f"<tr><td>EfficientNet-B0</td><td><b style='color:{S2}'>DeiT-B ★</b></td></tr>"
               f"<tr><td>MobileNetV2</td><td><b style='color:{S2}'>Swin-B ★</b></td></tr>"
               "<tr><td>VGG-16</td><td>BEiT-Base</td></tr></table>")
ev = box(1020, 172, 230, 170, align="left", valign="top", size=14,
         s="<b style='font-size:16px'>Evaluate on Test Fold</b><br><br>• Recall@1 + 95% CI<br>• mAP<br>"
           "• F1-score (threshold<br>&nbsp;&nbsp;&nbsp;from validation pairs)<br>• End-to-End Accuracy")
sel = box(1290, 172, 266, 170, stroke=S2, sw=2, valign="top", size=16, bold=True, color=S2, s="Select the 2 best")
pill(1312, 214, 104, 32, "DeiT-B", S2); pill(1432, 214, 104, 32, "Swin-B", S2)
text(1300, 258, 246, 70, "Recall@1 CIs overlap, so decide by mAP and F1-score: only these two are top-2 in both",
     size=13, color=MUTED, align="left")
text(1240, 366, 330, 40,
     f"Recall@1  DeiT-B {r1['DeiT-B']:.2f}%  ·  Swin-B {r1['Swin-B']:.2f}%<br>"
     f"F1  DeiT-B {val('exp1_whole', 'DeiT-B', 'pair_f1'):.2f}%  ·  Swin-B {val('exp1_whole', 'Swin-B', 'pair_f1'):.2f}%", size=13, color=MUTED)
for s_, t_ in [(a, b), (b, c), (c, models), (models, ev), (ev, sel)]:
    edge(s_, t_, exit=(1, 0.5), entry=(0, 0.5))

# ============ 6. ขั้นที่ 2 ============
stage2 = box(24, 474, 1552, 486, fill=S2_BG, stroke=S2, r=16, sw=2)
pill(44, 490, 104, 30, "STAGE 2", S2)
text(164, 490, 900, 30, "Improve preprocessing for the 2 best models", size=22, bold=True, color=S2, align="left")
TS2, TY2 = 110, 540
pre = [("input_image_raw.png", "Raw photo", None), ("pre1_centre_crop.png", "Centre crop", "inside the lens circle"),
       ("pre2_resize224.png", "Resize 224 × 224", None), ("pre3_glare_removal.png", "Glare removal", "inpainting"),
       ("pre4_data_augment_2x2.png", "Augment ×10", "offline + zero padding")]
prev = None
for k, (f, cap, sub) in enumerate(pre):
    cur = thumb(50 + k * 148, TY2, TS2, node(f), cap, sub)
    if prev:
        edge(prev, cur, exit=(1, 0.5), entry=(0, 0.5))
    prev = cur
RX = 782
trip = picture(RX, TY2, 3 * TS2 + 12, TS2, node("robust_augment_triplet.png"))
for k, lab in enumerate(["Anchor", "Duplicate", "Non-dup."]):
    text(RX + k * (TS2 + 6), TY2 + TS2 + 6, TS2, 18, lab, size=13, color=MUTED)
text(RX - 20, TY2 + TS2 + 26, 3 * TS2 + 52, 20, "Triplet + Robust augment (training only)", size=14, bold=True)
edge(prev, trip, exit=(1, 0.5), entry=(0, 0.5))
train = box(1150, TY2, 160, TS2, fill=MODEL, stroke=MODEL, r=14, size=15, bold=True, color="#ffffff",
            s="Train<br>DeiT-B / Swin-B<br><span style='font-size:13px;font-weight:normal;color:#c9d3e3'>Triplet loss</span>")
edge(trip, train, exit=(1, 0.5), entry=(0, 0.5))
edge(sel, stage2, color=S2, exit=(0.5, 1), entry=(0.9, 0), label="DeiT-B, Swin-B")

BY, BH = 760, 120
faiss = vertex(50, BY, 200, BH, "<b>FAISS vector DB</b><br><span style='font-size:12px;color:#5a6472'>embeddings of training images</span>",
               f"shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;size=14;fillColor=#e8eef8;strokeColor={MODEL};strokeWidth=1.5;"
               f"fontFamily={FONT};fontSize=15;fontColor={INK};")
thr = box(295, BY, 200, BH, size=15, s="<b>Threshold</b><br><span style='font-size:12.5px;color:#5a6472'>cosine similarity of<br>validation pairs →<br>best F1-score</span>")
test = box(540, BY, 580, BH + 50, valign="top", size=14.5, bold=True,
           s="Test: search top-5 in FAISS, then Top-1 similarity ≥ threshold ?")
top5 = node("search_top5.png")
picture(560, BY + 40, 540, 540 * top5.height / top5.width, top5)
text(560, BY + BH + 30, 540, 18, "Top-5 of the example query: all the same stitch, position and view", size=12.5, color=MUTED)
result = box(1160, BY + 45, 150, 80, fill=S2, stroke=S2, r=40, size=15, bold=True, color="#ffffff", s="Duplicate /<br>Not duplicate")
for tgt, x in [(faiss, 150), (thr, 395), (test, 830)]:          # แบบจำลองที่ฝึกแล้วใช้ทั้ง 3 ส่วน
    edge(train, tgt, exit=(0.5, 1), entry=(0.5, 0), points=[(1230, 718), (x, 718)])
edge(thr, test, exit=(1, 0.5), entry=(0, 0.5))
edge(faiss, test, exit=(0.5, 1), entry=(0, 0.85), points=[(150, BY + BH + 30), (520, BY + BH + 30), (520, BY + 145)])
edge(test, result, exit=(1, 0.5), entry=(0, 0.5))

rows = ""
for m in ["DeiT-B", "Swin-B"]:
    rows += f"<tr><td colspan='2' style='padding-top:10px'><b style='color:{S2};font-size:15px'>{m}</b></td></tr>"
    for name, x1, x2 in [("Recall@1", r1[m], r1_s2[m]), ("F1-score", val("exp1_whole", m, "pair_f1"), val("exp2_robust", m, "pair_f1")),
                         ("End-to-End", val("exp1_whole", m, "end_to_end_acc"), val("exp2_robust", m, "end_to_end_acc"))]:
        rows += f"<tr><td style='color:#5a6472'>{name}</td><td style='text-align:right'><b>{x1:.2f} → {x2:.2f}</b></td></tr>"
box(1340, 540, 216, 400, stroke=S2, sw=2, valign="top", size=13,
    s="<b style='font-size:16px'>Results on Test Fold</b><br><span style='color:#5a6472;font-size:12.5px'>Stage 1 → Stage 2</span>"
      f"<table style='width:100%;font-size:13px'>{rows}</table><br>"
      "<span style='color:#5a6472;font-size:12px'>Duplicate = same stitch,<br>position and view<br>(incl. re-shots of that view)</span>")
text(40, 972, 1200, 20, "Data: 1,951 photos · 9 participants · 65 stitches · 4 views per position (front, back, inside, outside)",
     size=13, color=MUTED, align="left")

# ============ 7. บันทึก ============
xml = (f'<mxfile host="app.diagrams.net"><diagram id="poster" name="Workflow poster">'
       f'<mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
       f'pageScale="1" pageWidth="{W}" pageHeight="{H}" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
(OUT / "workflow_poster.drawio").write_text(xml, encoding="utf-8")
print(f"[1] บันทึก {OUT / 'workflow_poster.drawio'} | {len(cells)} object | {len(xml) / 1e6:.1f} MB")
