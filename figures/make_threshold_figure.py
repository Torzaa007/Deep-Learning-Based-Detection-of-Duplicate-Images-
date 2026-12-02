"""
รูปอธิบายการหาค่าเกณฑ์ (Find Threshold) จากคู่ภาพในชุดตรวจสอบ
- ข้อมูล: DeiT-B ขั้นที่ 2 (exp2_robust), รอบที่ 1 -> ชุดตรวจสอบ = Fold 1
- ป้ายกำกับใช้นิยามภาพซ้ำใหม่ (ถ่ายซ้ำมุมเดิม = ซ้ำ) แบบเดียวกับ 04_thesis_ch4_figures/make_figures.py
- (a) การกระจายค่าความคล้ายของคู่ซ้ำ / ไม่ซ้ำ + เส้นค่าเกณฑ์
- (b) Precision, Recall, F1 เมื่อลองแต่ละค่าเป็นเกณฑ์ -> เลือกค่าที่ F1 สูงสุด
ปรับ FOLD / MODEL ด้านล่างเพื่อเปลี่ยนรอบหรือแบบจำลอง (ค่าเกณฑ์จะต่างไปตามนั้น)
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

ROOT = Path(f"{PROCESS_ROOT}/12_Anast_3Fold")
OUT = Path(__file__).resolve().parent
MODEL, FOLD = "DeiT-B", 1

BLUE, ORANGE, RED, INK, INK2, GRID = "#2A78D6", "#E8743B", "#D42B28", "#1E1B1B", "#5F5A56", "#E3DFDA"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

# --- 1) อ่านคู่ภาพชุดตรวจสอบ แล้วติดป้ายตามนิยามใหม่ ---
d = pd.read_csv(ROOT / f"exp2_robust/{MODEL}/project/outputs/pairwise_sim/val_pairs_with_sim_fold{FOLD}.csv")
view_of = lambda p: re.sub(r"\(\d+\)$", "", re.match(r"^(.+?_\d+_[A-Za-z]+(?:\(\d+\))?)_", Path(p).stem).group(1))
same_view = d["img1"].map(view_of) == d["img2"].map(view_of)
d["y"] = d["label"].astype(int)
d.loc[(d["type"] == "hard_negative_same_folder") & same_view, "y"] = 1      # ถ่ายซ้ำมุมเดิม -> ซ้ำ
print(f"[ข้อมูล] คู่ภาพ {len(d):,} คู่ | ซ้ำ {d.y.sum():,} ({d.y.mean():.1%}) | ไม่ซ้ำ {(1 - d.y).sum():,}")

# --- 2) ลองทุกค่าความคล้ายเป็นเกณฑ์ (sim >= t ถือว่าซ้ำ) ---
s, y = d["sim"].to_numpy(), d["y"].to_numpy()
order = np.argsort(-s)
s_sorted, y_sorted = s[order], y[order]
tp = np.cumsum(y_sorted); fp = np.cumsum(1 - y_sorted)
prec = tp / (tp + fp); rec = tp / y.sum(); f1 = 2 * prec * rec / (prec + rec + 1e-12)
best = int(np.argmax(f1)); t_best = s_sorted[best]
print(f"[ผล] ค่าเกณฑ์ = {t_best:.3f} | F1 = {f1[best]:.2%} | Precision = {prec[best]:.2%} | Recall = {rec[best]:.2%}")
ref = pd.read_csv(ROOT / "presentation/05_new_duplicate_definition/per_fold_newdef.csv")
ref = ref.query("exp == 'exp2_robust' and model == @MODEL and fold == @FOLD")
print("[เทียบค่าที่บันทึกไว้]", ref[["val_threshold", "val_best_F1"]].to_dict("records"))

# --- 3) วาดรูป ---
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
bins = np.linspace(-0.5, 1.0, 76)
for val, c, lab in [(1, BLUE, "Duplicate pairs"), (0, ORANGE, "Non-duplicate pairs")]:
    v = s[y == val]
    a1.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), histtype="stepfilled", alpha=0.25, color=c)
    a1.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), histtype="step", lw=1.6, color=c, label=f"{lab} (n={len(v):,})")
a1.axvline(t_best, color=INK, ls="--", lw=1.3)
a1.text(t_best - 0.02, a1.get_ylim()[1] * 0.93, f"threshold\n= {t_best:.3f}", ha="right", va="top", fontsize=9)
a1.text(t_best - 0.02, a1.get_ylim()[1] * 0.62, "← not duplicate", ha="right", fontsize=8.5, color=INK2)
a1.text(t_best + 0.01, a1.get_ylim()[1] * 0.40, "dup.\n→", ha="left", fontsize=8.5, color=INK2)
a1.set(xlabel="Cosine similarity of validation pair", ylabel="Pairs in group (%)", title="(a) Similarity of validation pairs")
a1.legend(frameon=False, fontsize=8.5, loc="upper left"); a1.grid(axis="y", color=GRID)

keep = s_sorted > -0.2
a2.plot(s_sorted[keep], prec[keep], color=BLUE, lw=1.6, label="Precision")
a2.plot(s_sorted[keep], rec[keep], color=ORANGE, lw=1.6, label="Recall")
a2.plot(s_sorted[keep], f1[keep], color=RED, lw=2.4, label="F1-score")
a2.axvline(t_best, color=INK, ls="--", lw=1.3)
a2.plot([t_best], [f1[best]], "o", color=RED, ms=8, zorder=5)
a2.annotate(f"best F1 = {f1[best]:.1%}\nat threshold {t_best:.3f}", (t_best, f1[best]), xytext=(0.25, 0.30),
            fontsize=9, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
a2.set(xlabel="Candidate threshold", ylabel="Score", ylim=(0, 1.03), title="(b) Try every value, keep the best F1")
a2.legend(frameon=False, fontsize=8.5, loc="lower left"); a2.grid(axis="y", color=GRID)

fig.suptitle(f"Find Threshold on validation pairs — {MODEL}, round {FOLD} (validation = Fold {FOLD})", fontsize=11, color=INK)
fig.tight_layout()
out = OUT / f"threshold_selection_{MODEL.replace('-', '')}_fold{FOLD}.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("[บันทึก]", out)
