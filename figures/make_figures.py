"""
รูปบทที่ 4 (placeholder 4.2-4.5) จากผลจริงของ 12_Anast_3Fold
  fig4_2_r1_ci.png          : R@1 ของ 8 แบบจำลอง (ขั้นที่ 1) + 95% CI แบบ bootstrap ระดับรอยเย็บ
  fig4_3_top5_example.png   : ภาพค้นหา + 5 อันดับแรก พร้อมค่าความคล้าย (DeiT-B ขั้นที่ 2, fold 1)
  fig4_4_sim_distribution.png: การกระจายค่าความคล้ายของคู่ภาพ 3 ประเภท + ค่าเกณฑ์ (ขั้นที่ 2, fold 1)
  fig4_5_hard_negative.png  : คู่ภาพต่างครั้งของรอยเย็บ/ตำแหน่งเดียวกันที่ผ่านค่าเกณฑ์ (DeiT-B ขั้นที่ 2, fold 1)
ข้อความในรูปเป็นภาษาอังกฤษ (cluster ไม่มีฟอนต์ไทย) คำบรรยายภาษาไทยอยู่ใน Word
รัน: python make_figures.py
"""
import os, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

ROOT = Path(f"{PROCESS_ROOT}/12_Anast_3Fold")
OUT = Path(__file__).resolve().parent
FOLD = 1                      # รูปตัวอย่างใช้ fold 1 (ระบุในคำบรรยายรูป)
DPI = 300                     # ความละเอียดสำหรับพิมพ์เล่ม
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
# นิยามภาพซ้ำแบบใหม่ (รอยเย็บ + ตำแหน่ง + มุมมองเดียวกัน) -> ค่าเกณฑ์จาก Stitch_Split_Tools/summarize_anast_newdef.py
THR = pd.read_csv(ROOT / "presentation/05_new_duplicate_definition/per_fold_newdef.csv").query("fold == @FOLD and exp == 'exp2_robust'").set_index("model")["val_threshold"]
view_of = lambda p: re.sub(r"\(\d+\)$", "", re.match(r"^(.+?_\d+_[A-Za-z]+(?:\(\d+\))?)_", Path(p).stem).group(1))   # PB9_2_B(2)_crop -> PB9_2_B
print("[ค่าเกณฑ์ fold 1]", THR.to_dict())


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("saved", OUT / name)


def aug_name(path):
    """ชนิดภาพจากชื่อไฟล์ เช่น PF36_1_A(2)_sat_high.png -> 'sat_high', shot (2)"""
    m = re.match(r"^(.+?_\d+_[A-Za-z]+(?:\(\d+\))?)_(.+)$", Path(path).stem)   # <รอยเย็บ>_<ตำแหน่ง>_<มุม>(shot)_<ชนิด>
    base, kind = m.groups() if m else (Path(path).stem, "?")
    shot = re.search(r"\((\d+)\)$", base)
    return kind, (f"shot ({shot.group(1)})" if shot else "shot (0)")


# ---------- รูปที่ 4.2: R@1 + 95% CI ----------
ci = pd.read_csv(ROOT / "presentation/01_exp1_results/bootstrap_ci95.csv")
ci[["lo", "hi"]] = ci["R@1_CI95"].str.split("–", expand=True).astype(float)
ci = ci.sort_values("R@1_mean")
print(ci[["model", "R@1_mean", "lo", "hi"]].to_string(index=False))
fig, ax = plt.subplots(figsize=(6.3, 3.4))
y = np.arange(len(ci))
for yi, (_, r) in zip(y, ci.iterrows()):
    c = BLUE if r["model"] in ("DeiT-B", "Swin-B") else GRAY      # เน้น 2 แบบจำลองที่เลือกเข้าขั้นที่ 2
    ax.plot([r["lo"], r["hi"]], [yi, yi], color=c, lw=2, solid_capstyle="round")
    ax.plot(r["R@1_mean"], yi, "o", ms=8, color=c, mec="white", mew=2)
    ax.text(r["hi"] + 0.15, yi, f"{r['R@1_mean']:.2f}  [{r['lo']:.2f}–{r['hi']:.2f}]", va="center", fontsize=8, color=INK)
ax.set_yticks(y, ci["model"]); ax.set_xlim(87.5, 101.5)
ax.set_xlabel("Recall@1 (%) on Test Fold, mean of 3 rounds\nline = 95% CI (stitch-level bootstrap, 2,000 resamples)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.plot([], [], "o", color=BLUE, label="selected for stage 2"); ax.plot([], [], "o", color=GRAY, label="not selected")
ax.legend(loc="upper left", frameon=False, fontsize=8)
save(fig, "fig4_2_r1_ci.png")

# ---------- รูปที่ 4.3: ภาพค้นหา + Top-5 ----------
topk = pd.read_csv(ROOT / f"exp2_robust/eval_topk_results/deit_b/topk_deit_b_fold{FOLD}_test_triplet_flat_ip.csv")
cand = topk[topk["query_path"].str.endswith("_original.png") & (topk["top5_correct"] == 1)].copy()
cols = [f"top{k}_candidate_correct" for k in range(1, 6)]
cand = cand[cand[cols].sum(axis=1) == 5]                                    # ถูกทั้ง 5 อันดับ
# เลือกตัวอย่างที่ 5 อันดับเป็นภาพเสริมข้อมูลของภาพต้นฉบับเดียวกับภาพค้นหาทั้งหมด (ไม่มีภาพถ่ายซ้ำต่างครั้ง)
# เพราะภาพถ่ายซ้ำนับเป็น "ถูก" ใน retrieval แต่เป็น "ไม่ซ้ำ" ในป้ายกำกับคู่ภาพ (รูปที่ 4.5a) จะขัดกันในสายตาผู้อ่าน
same_photo = lambda r: all(aug_name(r[f"top{k}_path"])[1] == aug_name(r["query_path"])[1] for k in range(1, 6))
cand = cand[cand.apply(same_photo, axis=1)]
q = cand.sort_values("top5_similarity").iloc[len(cand) // 2]               # ค่ากลาง ไม่เลือกตัวอย่างที่ง่ายที่สุด
print("[ตัวอย่าง Top-5]", Path(q["query_path"]).name, "candidates:", len(cand))
fig, axs = plt.subplots(1, 6, figsize=(6.3, 1.75))
panels = [(q["query_path"], "Query", None)] + [(q[f"top{k}_path"], f"Rank {k}", q[f"top{k}_similarity"]) for k in range(1, 6)]
for ax, (p, title, s) in zip(axs, panels):
    ax.imshow(Image.open(p).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(INK if s is None else BLUE); sp.set_linewidth(2)
    m = re.match(r"^(.+?_\d+_[A-Za-z]+(?:\(\d+\))?)_(.+)$", Path(p).stem)   # ชื่อภาพต้นฉบับ + ชนิดการเสริมข้อมูล
    ax.set_title(title, fontsize=8, color=INK, pad=3)
    ax.set_xlabel(f"{m.group(1)}\n{m.group(2)}" + ("" if s is None else f"\nsim = {s:.3f} ✓"), fontsize=6.5, color=INK2, labelpad=3)
save(fig, "fig4_3_top5_example.png")

# ---------- รูปที่ 4.4: การกระจายค่าความคล้ายของคู่ภาพ ----------
GROUP = {"identical": "Duplicate", "positive_near_duplicate": "Duplicate",
         "hard_negative_same_folder": "Not duplicate – same position, other view", "easy_negative_cross_folder": "Not duplicate – different folder"}
COLOR = {"Duplicate": BLUE, "Not duplicate – same position, other view": ORANGE, "Not duplicate – different folder": AQUA}


def group_new(d):
    """กลุ่มตามนิยามใหม่: คู่โฟลเดอร์เดียวกันที่มุมมองตรงกัน (ถ่ายซ้ำมุมเดิม) ย้ายไปกลุ่ม Duplicate"""
    g = d["type"].map(GROUP)
    same_view = d["img1"].map(view_of) == d["img2"].map(view_of)
    g[(d["type"] == "hard_negative_same_folder") & same_view] = "Duplicate"
    return g
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
bins = np.arange(-0.5, 1.0001, 0.02)   # ครอบคลุมค่าต่ำสุดจริง (~ -0.46) ไม่ให้คู่ภาพหลุดกราฟ
for ax, m in zip(axs, ["DeiT-B", "Swin-B"]):
    d = pd.read_csv(ROOT / f"exp2_robust/{m}/project/outputs/pairwise_sim/test_pairs_with_sim_fold{FOLD}.csv")
    d["group"] = group_new(d); t = THR[m]
    for g, c in COLOR.items():
        s = d.loc[d["group"] == g, "sim"]
        print(f"[{m}] {g:34s} n={len(s):5d} mean={s.mean():.3f} pass={100 * (s >= t).mean():.1f}%")
        ax.hist(s, bins=bins, weights=np.full(len(s), 100 / len(s)), histtype="stepfilled", color=c, alpha=0.25)   # แกน y = ร้อยละของคู่ภาพในกลุ่มนั้น (ทุกแท่งของกลุ่มรวมกัน = 100%)
        ax.hist(s, bins=bins, weights=np.full(len(s), 100 / len(s)), histtype="step", color=c, lw=1.5, label=f"{g} (n={len(s):,})")
    ax.axvline(t, color=INK, ls="--", lw=1.2)
    ax.text(t - 0.02, ax.get_ylim()[1] * 0.95, f"threshold\n= {t:.3f}", ha="right", va="top", fontsize=7.5, color=INK)
    ax.set_title(m, fontsize=9, color=INK); ax.set_xlabel("Cosine similarity of pair")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
axs[0].set_ylabel("Pairs in group (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, [x.split(" (n=")[0] for x in l], loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.13))
save(fig, "fig4_4_sim_distribution.png")

# ---------- รูปที่ 4.5: คู่ภาพต่างครั้งที่ระบบตัดสินว่าซ้ำ ----------
d = pd.read_csv(ROOT / f"exp2_robust/DeiT-B/project/outputs/pairwise_sim/test_pairs_with_sim_fold{FOLD}.csv")
t = THR["DeiT-B"]
hn = d[(d["type"] == "hard_negative_same_folder") & (d["sim"] >= t)].copy()
# นิยามใหม่: ถ่ายซ้ำมุมเดิม = ซ้ำ (ไม่ใช่ความผิด) -> เหลือเฉพาะคู่คนละมุมของตำแหน่งเดียวกันที่ผ่านค่าเกณฑ์ (เตือนผิด)
fp = hn[hn["img1"].map(view_of) != hn["img2"].map(view_of)].sort_values("sim")
print(f"[เตือนผิด คนละมุม] {len(fp)} คู่ (DeiT-B fold {FOLD})")
a = fp.iloc[len(fp) // 2]                                                                    # ค่ากลาง
dv = fp[fp["folder"].map(lambda f: Path(f).parent) != Path(a["folder"]).parent]   # คนละรอยเย็บกับตัวอย่าง (a)
b = dv.iloc[int(len(dv) * 0.85)]                                                             # ค่าความคล้ายสูง จากอีกโฟลเดอร์
# แต่ละแถว: ภาพ 2 ภาพ + แถบค่าความคล้ายเทียบค่าเกณฑ์ + ผลตัดสินเทียบป้ายกำกับ (อ่านจบในแถวเดียว)
fig = plt.figure(figsize=(6.3, 4.4))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], wspace=0.08, hspace=0.42)
VIEW = {"A": "front", "B": "back", "I": "inside", "O": "outside"}
vname = lambda p: VIEW[view_of(p)[-1]]
cases = [(r, f"({k}) Same position: {vname(r['img1'])} view vs {vname(r['img2'])} view") for k, r in zip("ab", [a, b])]
for row, (r, tag) in enumerate(cases):
    for col, p in enumerate([r["img1"], r["img2"]]):
        ax = fig.add_subplot(gs[row, col]); ax.imshow(Image.open(p).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(Path(p).stem.replace("_original", ""), fontsize=7.5, color=INK2, labelpad=2)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(INK2); sp.set_linewidth(0.8)
        if col == 0:
            ax.set_title(tag, fontsize=8.5, fontweight="bold", color=INK, loc="left", pad=4)
    ax = fig.add_subplot(gs[row, 2]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # แถบค่าความคล้าย 0.5-1.0: ซ้ายของเส้นเกณฑ์ = ไม่ซ้ำ, ขวา = ซ้ำ
    lo, hi, y0 = 0.5, 1.0, 0.62
    X = lambda v: 0.08 + 0.84 * (v - lo) / (hi - lo)
    ax.plot([X(lo), X(hi)], [y0, y0], color=GRID, lw=6, solid_capstyle="round")
    ax.plot([X(t), X(hi)], [y0, y0], color=ORANGE, lw=6, alpha=0.35, solid_capstyle="round")
    ax.plot([X(t)] * 2, [y0 - 0.09, y0 + 0.09], color=INK, lw=1.2, ls="--")
    ax.plot(X(r["sim"]), y0, "o", ms=9, color=ORANGE, mec="white", mew=1.5)
    ax.text(X(r["sim"]), y0 + 0.13, f"similarity {r['sim']:.3f}", ha="center", fontsize=8, color=INK, fontweight="bold")
    ax.text(X(t), y0 - 0.17, f"threshold {t:.3f}", ha="center", fontsize=7.5, color=INK2)
    ax.text(0.08, 0.16, "True label:   not duplicate\nSystem says:  duplicate  ✗", fontsize=8, color=INK, va="center", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="#FBE9E1", ec=ORANGE, lw=0.8))
    print("[ตัวอย่าง hard negative]", tag, Path(r["img1"]).name, Path(r["img2"]).name, round(r["sim"], 3))
save(fig, "fig4_5_hard_negative.png")
