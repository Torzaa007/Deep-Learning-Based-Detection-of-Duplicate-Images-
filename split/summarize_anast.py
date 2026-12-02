"""
สรุปผลทดลอง 1 (ภาพเต็ม) ของ 8 โมเดล บนชุดแบ่งระดับรอยเย็บ (12_Anast_3Fold: Test Fold + 3 Fold) — วัดบน Test Fold ทุกรอบ
    1) ค่าเฉลี่ย ± SD ข้าม 3 รอบ: R@1, R@5, mAP, retrieval fail, threshold fail, End-to-End (ตรรกะเดียวกับ 9_ROI_Crop/compare_results.py)
    2) Bootstrap 95% CI ระดับรอยเย็บ (สุ่มรอยเย็บใน Test Fold แบบใส่คืน แล้วเฉลี่ย 3 รอบ) ของ R@1 และ End-to-End
    3) เทียบการแบ่งเดิม (9_ROI_Crop baseline_rerun ภาพเต็ม 4 fold) กับการแบ่งตามรอยเย็บ ของ DeiT-B / Swin-B
    4) Precision / Recall / F1 / Accuracy ของคู่ภาพ Test Fold ที่ threshold จาก val (ถ้ามีไฟล์ test_pairs_with_sim จาก run_test_pairsim_job.sh)
รัน: python summarize_anast.py [exp1_whole|exp2_robust]   ผลลัพธ์: 12_Anast_3Fold/presentation/01_exp1_results/ หรือ 03_exp2_results/
    exp2_robust: เฉพาะ DeiT-B / Swin-B และไม่ทำข้อ 3 (เทียบการแบ่งเดิม)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{PROCESS_ROOT}/9_ROI_Crop")
import compare_results as C   # noqa: E402
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

ROOT = Path(f"{PROCESS_ROOT}/12_Anast_3Fold")
EXP = sys.argv[1] if len(sys.argv) > 1 else "exp1_whole"
OUT_DIR = ROOT / "presentation" / ("01_exp1_results" if EXP == "exp1_whole" else "03_exp2_results")
OLD_PER_FOLD = Path(f"{PROCESS_ROOT}/9_ROI_Crop/presentation/07_4fold_results/per_fold.csv")
MODELS = {"ResNet-50": "resnet50", "EfficientNetB0": "efficientnet_b0", "MobileNetV2": "mobilenet_v2", "VGG-16": "vgg16",
          "ViT-B16": "vit_b16", "Swin-B": "swin_b", "DeiT-B": "deit_b", "BEiT-Base": "beit_base"}
FOLDS = [1, 2, 3]
N_BOOT = 2000          # จำนวนรอบสุ่มซ้ำ | เพิ่ม = CI นิ่งขึ้นแต่ช้าลง
SEED = 42
METRICS = ["label_R@1", "label_R@5", "label_mAP", "photo_R@1", "retrieval_fail", "threshold_fail", "end_to_end_acc"]


def stitch_of(path):
    """รอยเย็บของภาพ = ผู้ทดลอง/Anastomosis (หน่วยเดียวกับที่ใช้แบ่งข้อมูล)"""
    parts = Path(path).parts
    i = parts.index("Heldout_Test")
    return "/".join(parts[i + 1:i + 3])


def pair_metrics(csv, thr):
    d = pd.read_csv(csv); pred = d["sim"] >= thr; y = d["label"] == 1
    tp, fp, fn, tn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum(), (~pred & ~y).sum()
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return {"pair_precision": p * 100, "pair_recall": r * 100, "pair_f1": (2 * p * r / (p + r) if p + r else 0.0) * 100,
            "pair_accuracy": (tp + tn) / len(d) * 100}


if __name__ == "__main__":
    if EXP != "exp1_whole":
        MODELS = {k: v for k, v in MODELS.items() if k in ("DeiT-B", "Swin-B")}
    C.MODELS = {name: (bb, "project") for name, bb in MODELS.items()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, per_query = [], []
    for fold in FOLDS:
        C.FOLD = fold
        for model, bb in MODELS.items():
            fold_rows, details = C.evaluate_variant(model, ROOT / EXP, ROOT / EXP / "eval_topk_results")
            pair_csv = ROOT / EXP / model / "project/outputs/pairwise_sim" / f"test_pairs_with_sim_fold{fold}.csv"
            for r in fold_rows:
                if pair_csv.exists():
                    r.update(pair_metrics(pair_csv, r["val_threshold"]))
                rows.append({"fold": fold, **r})
            d = details[details["mode"] == "top1"].copy()             # ราย query สำหรับ bootstrap
            topk = pd.read_csv(ROOT / EXP / "eval_topk_results" / bb / f"topk_{bb}_fold{fold}_test_triplet_flat_ip.csv")
            d = d.merge(topk[["query_path", "top1_correct"]], on="query_path", how="left")
            d["stitch"] = d["query_path"].map(stitch_of)
            per_query.append(d.assign(model=model, fold=fold)[["model", "fold", "stitch", "top1_correct", "end_to_end_correct"]])
            print(f"[1] fold {fold} {model:15s} วัดผลแล้ว{' + คู่ภาพ test' if pair_csv.exists() else ''}")

    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(OUT_DIR / "per_fold.csv", index=False)
    metrics = METRICS + [m for m in ["pair_precision", "pair_recall", "pair_f1", "pair_accuracy"] if m in per_fold]
    g = per_fold[per_fold["mode"] == "top1"].groupby("model")[metrics + ["val_threshold"]]
    mean, sd = g.mean(), g.std()
    table = mean.round(2).astype(str) + " ± " + sd.round(2).astype(str)
    table = table.loc[mean.sort_values("label_R@1", ascending=False).index]
    table.to_csv(OUT_DIR / "mean_std_top1.csv")
    top5 = per_fold[per_fold["mode"] == "top5"].groupby("model")[["end_to_end_acc", "threshold_fail", "retrieval_fail"]].mean().round(2)
    top5.to_csv(OUT_DIR / "mean_top5_mode.csv")
    print("\n[2] ค่าเฉลี่ย ± SD ข้าม 3 รอบ (Test Fold, โหมด top1) เรียงตาม R@1\n" + table.to_string())

    # ---------- bootstrap ระดับรอยเย็บ ----------
    pq = pd.concat(per_query)
    rng = np.random.default_rng(SEED)
    stitches = sorted(pq["stitch"].unique())
    agg = pq.groupby(["model", "fold", "stitch"]).agg(n=("top1_correct", "size"), r1=("top1_correct", "sum"),
                                                      e2e=("end_to_end_correct", "sum")).reset_index()
    idx = rng.integers(0, len(stitches), size=(N_BOOT, len(stitches)))
    counts = np.stack([np.bincount(row, minlength=len(stitches)) for row in idx])        # (N_BOOT, n_stitch)
    ci_rows = []
    for model in MODELS:
        boot = {"r1": [], "e2e": []}
        for fold in FOLDS:
            a = agg[(agg.model == model) & (agg.fold == fold)].set_index("stitch").reindex(stitches).fillna(0)
            n, r1, e2e = (counts @ a[c].to_numpy() for c in ("n", "r1", "e2e"))
            boot["r1"].append(r1 / n * 100); boot["e2e"].append(e2e / n * 100)
        r1b, e2b = np.mean(boot["r1"], axis=0), np.mean(boot["e2e"], axis=0)
        ci_rows.append({"model": model, "R@1_mean": round(mean.loc[model, "label_R@1"], 2),
                        "R@1_CI95": f"{np.percentile(r1b, 2.5):.2f}–{np.percentile(r1b, 97.5):.2f}",
                        "E2E_mean": round(mean.loc[model, "end_to_end_acc"], 2),
                        "E2E_CI95": f"{np.percentile(e2b, 2.5):.2f}–{np.percentile(e2b, 97.5):.2f}"})
    ci = pd.DataFrame(ci_rows).sort_values("R@1_mean", ascending=False)
    ci.to_csv(OUT_DIR / "bootstrap_ci95.csv", index=False)
    print(f"\n[3] Bootstrap 95% CI ระดับรอยเย็บ ({len(stitches)} รอย, {N_BOOT} รอบ)\n" + ci.to_string(index=False))

    # ---------- เทียบการแบ่งเดิม vs ใหม่ ----------
    if EXP != "exp1_whole":
        print(f"\nบันทึกที่ {OUT_DIR}"); sys.exit(0)
    old = pd.read_csv(OLD_PER_FOLD)
    old = old[(old["mode"] == "top1") & old["experiment"].str.startswith("ก่อนปรับปรุง")].groupby("model")[["label_R@1", "end_to_end_acc"]].mean()
    cmp_rows = []
    for model in ["DeiT-B", "Swin-B"]:
        for col, name in [("label_R@1", "R@1"), ("end_to_end_acc", "End-to-End")]:
            o, n = old.loc[model, col], mean.loc[model, col]
            cmp_rows.append({"model": model, "metric": name, "old_split_4fold": round(o, 2), "stitch_split": round(n, 2), "diff": round(n - o, 2)})
    cmp = pd.DataFrame(cmp_rows); cmp.to_csv(OUT_DIR / "old_vs_stitch_split.csv", index=False)
    print("\n[4] การแบ่งเดิม (4 fold, ภาพเต็ม) vs แบ่งตามรอยเย็บ\n" + cmp.to_string(index=False))
    print(f"\nบันทึกที่ {OUT_DIR}")
