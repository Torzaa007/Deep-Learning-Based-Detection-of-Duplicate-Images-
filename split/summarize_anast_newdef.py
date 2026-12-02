"""
คำนวณผลขั้น "ตัดสินด้วยค่าเกณฑ์" ใหม่ ตามนิยามภาพซ้ำแบบใหม่ แล้วเทียบกับนิยามเดิม
    นิยามเดิม : ภาพซ้ำ = ไฟล์ภาพต้นฉบับเดียวกัน (รวมภาพที่ถูกแต่ง)
    นิยามใหม่ : ภาพซ้ำ = รอยเย็บ + ตำแหน่ง + มุมมองเดียวกัน (รวมภาพที่ถ่ายซ้ำมุมเดิม เช่น PB9_2_B(1) กับ PB9_2_B(2))
สิ่งที่เปลี่ยน: คู่ type=hard_negative_same_folder ที่มุมมอง (A/B/I/O) ตรงกัน -> label 0 เป็น 1 ทั้ง val และ test
    1) ค่าเกณฑ์ใหม่ = best F1 บน val pairs ที่ติดป้ายใหม่ (ฟังก์ชันเดียวกับของเดิม)
    2) Precision/Recall/F1/Accuracy บน test pairs ที่ติดป้ายใหม่
    3) End-to-End / threshold fail ใหม่ (ใช้ผลค้นหา topk เดิม เพราะการค้นหาใช้นิยามนี้อยู่แล้ว)
ไม่แก้ไฟล์ csv เดิม ทุกอย่างคำนวณในหน่วยความจำ
รัน: python summarize_anast_newdef.py   ผลลัพธ์: 12_Anast_3Fold/presentation/05_new_duplicate_definition/
"""
# ============ 1. Imports ============
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, f"{PROCESS_ROOT}/9_ROI_Crop")
sys.path.insert(0, f"{PROCESS_ROOT}/Stitch_Split_Tools")
import compare_results as C        # noqa: E402  (find_best_f1_threshold, evaluate_file, summarize)
import summarize_anast as S        # noqa: E402  (pair_metrics, MODELS)
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

# ============ 2. Config ============
ROOT = Path(f"{PROCESS_ROOT}/12_Anast_3Fold")
OUT_DIR = ROOT / "presentation" / "05_new_duplicate_definition"
EXPERIMENTS = {"exp1_whole": list(S.MODELS), "exp2_robust": ["DeiT-B", "Swin-B"]}   # ขั้นที่ 1 = 8 แบบ, ขั้นที่ 2 = 2 แบบ
FOLDS = [1, 2, 3]
OLD_PER_FOLD = {"exp1_whole": ROOT / "presentation/01_exp1_results/per_fold.csv",
                "exp2_robust": ROOT / "presentation/03_exp2_results/per_fold.csv"}


# ============ 3. ป้ายกำกับใหม่ ============
def view_of(path: str) -> str:
    """มุมมองของภาพ = ชื่อภาพต้นฉบับตัดเลขลำดับการถ่าย เช่น PB9_2_B(2)_rotate_10deg -> PB9_2_B"""
    return re.sub(r"\(\d+\)$", "", C.photo_id(path))


def relabel(pairs: pd.DataFrame) -> pd.DataFrame:
    """คืนสำเนาที่ label เป็นนิยามใหม่ (คู่โฟลเดอร์เดียวกัน + มุมเดียวกัน -> 1)"""
    pairs = pairs.copy()
    same_view = pairs["img1"].map(view_of) == pairs["img2"].map(view_of)
    flip = (pairs["type"] == "hard_negative_same_folder") & same_view & (pairs["label"] == 0)
    pairs.loc[flip, "label"] = 1
    return pairs, int(flip.sum())


def end_to_end_new_threshold(exp: str, model: str, fold: int, threshold: float) -> dict:
    """End-to-End top1 + top5 จากผลค้นหาเดิม ที่ค่าเกณฑ์ใหม่"""
    backbone = S.MODELS[model]
    topk_csv = ROOT / exp / "eval_topk_results" / backbone / f"topk_{backbone}_fold{fold}_test_triplet_flat_ip.csv"
    details, _ = C.TOPK_EVAL.evaluate_file(str(topk_csv), threshold, model, backbone)
    s = C.TOPK_EVAL.summarize(details).set_index("mode")
    return {"retrieval_fail": int(s.loc["top1", "retrieval_incorrect"]), "threshold_fail": int(s.loc["top1", "threshold_fail"]),
            "end_to_end_acc": float(s.loc["top1", "end_to_end_accuracy_percent"]),
            "end_to_end_top5": float(s.loc["top5", "end_to_end_accuracy_percent"])}


# ประเภทคู่ภาพตามนิยามใหม่ (ใช้ทำตาราง 4.8 และนับจำนวนคู่ในตาราง 3.4)
def pair_group(pairs: pd.DataFrame) -> pd.Series:
    same_view = pairs["img1"].map(view_of) == pairs["img2"].map(view_of)
    group = pairs["type"].map({"identical": "1 identical", "positive_near_duplicate": "2 augmented",
                               "easy_negative_cross_folder": "5 cross folder"})
    group[(pairs["type"] == "hard_negative_same_folder") & same_view] = "3 same view retake"
    group[(pairs["type"] == "hard_negative_same_folder") & ~same_view] = "4 same folder other view"
    return group


def error_by_group(per_fold: pd.DataFrame) -> pd.DataFrame:
    """ตาราง 4.8: % คู่ที่ตัดสินผิดแยกตามประเภท (ขั้นที่ 2, ค่าเกณฑ์ใหม่, เฉลี่ย 3 รอบ)"""
    rows = []
    for _, r in per_fold[per_fold.exp == "exp2_robust"].iterrows():
        test, _ = relabel(pd.read_csv(ROOT / "exp2_robust" / r.model / "project/outputs/pairwise_sim"
                                      / f"test_pairs_with_sim_fold{r.fold}.csv"))
        test["group"] = pair_group(test)
        test["wrong"] = (test["sim"] >= r.val_threshold) != (test["label"] == 1)
        for g, d in test.groupby("group"):
            rows.append({"model": r.model, "fold": r.fold, "group": g, "n_pairs": len(d), "label": d.label.iloc[0],
                         "error_pct": d.wrong.mean() * 100})
    t = pd.DataFrame(rows).groupby(["group", "label", "model"])[["n_pairs", "error_pct"]].mean().unstack("model")
    return t.round(2)


# ============ 4. คำนวณทุกการทดลอง x แบบจำลอง x รอบ ============
def evaluate_all() -> pd.DataFrame:
    rows = []
    for exp, models in EXPERIMENTS.items():
        for model in models:
            sim_dir = ROOT / exp / model / "project/outputs/pairwise_sim"
            for fold in FOLDS:
                val, n_val_flip = relabel(pd.read_csv(sim_dir / f"val_pairs_with_sim_fold{fold}.csv"))
                test, n_test_flip = relabel(pd.read_csv(sim_dir / f"test_pairs_with_sim_fold{fold}.csv"))
                thr, val_f1 = C.AREAPLOT.find_best_f1_threshold(val["sim"].to_numpy(), val["label"].to_numpy())
                tmp = OUT_DIR / "_tmp_test.csv"                       # pair_metrics อ่านจากไฟล์
                test.to_csv(tmp, index=False)
                row = {"exp": exp, "model": model, "fold": fold, "val_threshold": round(thr, 4),
                       "val_best_F1": round(val_f1 * 100, 2), **S.pair_metrics(tmp, thr),
                       **end_to_end_new_threshold(exp, model, fold, thr)}
                tmp.unlink()
                rows.append(row)
                print(f"[2] {exp:11s} {model:15s} fold {fold}: เปลี่ยนป้าย val {n_val_flip} / test {n_test_flip} คู่ "
                      f"| thr {thr:.4f} | P {row['pair_precision']:.2f} R {row['pair_recall']:.2f} "
                      f"F1 {row['pair_f1']:.2f} | E2E {row['end_to_end_acc']:.2f}")
    return pd.DataFrame(rows)


# ============ 5. เทียบนิยามเดิม vs ใหม่ + อันดับ ============
COLS = ["val_threshold", "pair_precision", "pair_recall", "pair_f1", "pair_accuracy", "end_to_end_acc", "threshold_fail"]
NEW_ONLY = ["end_to_end_top5"]


def compare(new: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for exp in EXPERIMENTS:
        old = pd.read_csv(OLD_PER_FOLD[exp]).query("mode == 'top1'").groupby("model")[COLS].mean()
        cur = new[new.exp == exp].groupby("model")[COLS + NEW_ONLY].mean()
        t = old.add_suffix("_old").join(cur.add_suffix("_new"))
        t["F1_rank_old"] = t["pair_f1_old"].rank(ascending=False).astype(int)
        t["F1_rank_new"] = t["pair_f1_new"].rank(ascending=False).astype(int)
        t["E2E_rank_old"] = t["end_to_end_acc_old"].rank(ascending=False, method="min").astype(int)
        t["E2E_rank_new"] = t["end_to_end_acc_new"].rank(ascending=False, method="min").astype(int)
        tables.append(t.round(2).assign(exp=exp).sort_values("pair_f1_new", ascending=False))
    return pd.concat(tables)


def old_split_table(new: pd.DataFrame) -> pd.DataFrame:
    """ตาราง 4.7 ด้วยนิยามใหม่: การแบ่งเดิม (9_ROI_Crop baseline_rerun ภาพเต็ม 4 fold) vs แบ่งตามรอยเย็บ (ภาพเต็ม 3 รอบ)
    R@1 ไม่เปลี่ยน (การค้นหาใช้นิยามนี้อยู่แล้ว) | End-to-End คำนวณใหม่ด้วยค่าเกณฑ์จาก val pairs ที่ติดป้ายใหม่"""
    old_root = Path(f"{PROCESS_ROOT}/9_ROI_Crop/baseline_rerun")
    old_pf = pd.read_csv(f"{PROCESS_ROOT}/9_ROI_Crop/presentation/07_4fold_results/per_fold.csv")
    old_pf = old_pf[old_pf.experiment.str.startswith("ก่อนปรับปรุง") & (old_pf["mode"] == "top1")]
    rows = []
    for model, backbone in [("DeiT-B", "deit_b"), ("Swin-B", "swin_b")]:
        for fold in [1, 2, 3, 4]:
            val, _ = relabel(pd.read_csv(old_root / model / f"project_{backbone}/outputs/pairwise_sim/val_pairs_with_sim_fold{fold}.csv"))
            thr, _ = C.AREAPLOT.find_best_f1_threshold(val["sim"].to_numpy(), val["label"].to_numpy())
            topk_csv = old_root / "eval_topk_results" / backbone / f"topk_{backbone}_fold{fold}_test_triplet_flat_ip.csv"
            details, _ = C.TOPK_EVAL.evaluate_file(str(topk_csv), thr, model, backbone)
            e2e = float(C.TOPK_EVAL.summarize(details).set_index("mode").loc["top1", "end_to_end_accuracy_percent"])
            r1 = old_pf[(old_pf.model == model) & (old_pf.fold == fold)]["label_R@1"].item()
            rows.append({"model": model, "fold": fold, "thr_new": round(thr, 4), "R@1": r1, "E2E_new": e2e})
            print(f"[6] การแบ่งเดิม {model} fold {fold}: thr {thr:.4f} | E2E {e2e:.2f}")
    old = pd.DataFrame(rows).groupby("model")[["R@1", "E2E_new"]].mean()
    stitch = new[new.exp == "exp1_whole"].groupby("model")["end_to_end_acc"].mean()
    out = []
    for model in ["DeiT-B", "Swin-B"]:
        for metric, o in [("R@1", old.loc[model, "R@1"]), ("End-to-End", old.loc[model, "E2E_new"])]:
            n = pd.read_csv(ROOT / "presentation/01_exp1_results/old_vs_stitch_split.csv").set_index(["model", "metric"]).loc[(model, "R@1"), "stitch_split"] \
                if metric == "R@1" else stitch[model]
            out.append({"model": model, "metric": metric, "old_split_4fold": round(o, 2), "stitch_split": round(n, 2), "diff": round(n - o, 2)})
    return pd.DataFrame(out)


# ============ 6. Main ============
if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1] การทดลอง: {EXPERIMENTS}")
    per_fold = evaluate_all()
    per_fold.to_csv(OUT_DIR / "per_fold_newdef.csv", index=False)
    table = compare(per_fold)
    table.to_csv(OUT_DIR / "old_vs_new_definition.csv")
    show = ["exp", "val_threshold_old", "val_threshold_new", "pair_precision_old", "pair_precision_new",
            "pair_recall_old", "pair_recall_new", "pair_f1_old", "pair_f1_new", "F1_rank_old", "F1_rank_new",
            "end_to_end_acc_old", "end_to_end_acc_new", "E2E_rank_old", "E2E_rank_new"]
    pd.set_option("display.width", 250)
    print("\n[3] ค่าเฉลี่ย 3 รอบ เดิม vs ใหม่\n" + table[show].to_string())
    new_cols = ["exp", "val_threshold_new", "pair_precision_new", "pair_recall_new", "pair_f1_new", "pair_accuracy_new",
                "end_to_end_acc_new", "end_to_end_top5_new"]
    print("\n[4] ค่าใหม่สำหรับตาราง 4.4 / 4.6\n" + table[new_cols].to_string())
    t48 = error_by_group(per_fold)
    t48.to_csv(OUT_DIR / "table4_8_error_by_pair_type.csv")
    print("\n[5] ตาราง 4.8 (% ตัดสินผิดแยกตามประเภทคู่ภาพ ขั้นที่ 2)\n" + t48.to_string())
    t47 = old_split_table(per_fold)
    t47.to_csv(OUT_DIR / "table4_7_old_vs_stitch_split.csv", index=False)
    print("\n[7] ตาราง 4.7 (นิยามใหม่)\n" + t47.to_string(index=False))
    print(f"\nบันทึกที่ {OUT_DIR}")
