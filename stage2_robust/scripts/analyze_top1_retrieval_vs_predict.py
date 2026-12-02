"""
วิเคราะห์ Top-1 retrieval vs threshold-based prediction แล้วแบ่งเป็น 4 กลุ่ม:
  1. Retrieval ถูก + Predict ถูก   (หาเจอจริง, similarity ผ่าน threshold)
  2. Retrieval ถูก + Predict ผิด   (หาเจอจริง, แต่ similarity ต่ำกว่า threshold)
  3. Retrieval ผิด + Predict ถูก   (หาไม่เจอของจริง, similarity ต่ำ -> ปฏิเสธถูก)
  4. Retrieval ผิด + Predict ผิด   (หาไม่เจอของจริง, แต่ similarity สูงผ่าน threshold -> false positive)

แล้วสร้าง Box + Violin plot (4 กล่อง) ของค่า "similarity ของคู่ Top-1"

วิธีใช้:
    python analyze_top1_retrieval_vs_predict.py \
        --config configs/config.yaml \
        --checkpoint outputs/checkpoints/best_resnet50_fold1_triplet.pt \
        --split test \
        --threshold 0.85
    (ไม่ใส่ --threshold จะใช้ค่าจาก config.eval.fixed_threshold/threshold_search ให้เองอัตโนมัติ)
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.data.csv_dataset import build_eval_dataset
from torch.utils.data import DataLoader
from src.models.encoder import build_encoder
from src.engine.trainer import extract_embeddings
from src.engine.faiss_index import dense_similarity_matrix
from src.engine.metrics import find_best_threshold, build_pairwise_labels_and_sims


CATEGORY_LABELS = {
    1: "1. Retrieval ถูก\n+ Predict ถูก",
    2: "2. Retrieval ถูก\n+ Predict ผิด",
    3: "3. Retrieval ผิด\n+ Predict ถูก",
    4: "4. Retrieval ผิด\n+ Predict ผิด",
}
CATEGORY_COLORS = {1: "#2ca02c", 2: "#ff7f0e", 3: "#1f77b4", 4: "#d62728"}


def compute_top1_categories(sim_matrix: np.ndarray, labels: np.ndarray, threshold: float) -> pd.DataFrame:
    """
    หา Top-1 (ไม่นับตัวเอง) ของทุกภาพ แล้วแบ่งเป็น 4 กลุ่มตาม retrieval correct x predict correct
    """
    n = sim_matrix.shape[0]
    sim_no_self = sim_matrix.copy()
    np.fill_diagonal(sim_no_self, -np.inf)  # กันไม่ให้ top-1 คือตัวเอง

    top1_idx = np.argmax(sim_no_self, axis=1)
    top1_sim = sim_no_self[np.arange(n), top1_idx]

    retrieval_correct = labels[top1_idx] == labels
    predict_same = top1_sim >= threshold
    # predict ถูก ก็ต่อเมื่อ prediction (same/diff) ตรงกับ ground truth (retrieval_correct)
    predict_correct = predict_same == retrieval_correct

    category = np.select(
        [retrieval_correct & predict_correct,
         retrieval_correct & ~predict_correct,
         ~retrieval_correct & predict_correct,
         ~retrieval_correct & ~predict_correct],
        [1, 2, 3, 4],
        default=0,
    )

    return pd.DataFrame({
        "query_idx": np.arange(n),
        "top1_idx": top1_idx,
        "top1_similarity": top1_sim,
        "retrieval_correct": retrieval_correct,
        "predict_same": predict_same,
        "predict_correct": predict_correct,
        "category": category,
    })


def plot_box_violin(df: pd.DataFrame, threshold: float, title_suffix: str, save_path: str = None):
    df = df.copy()
    df["category_label"] = df["category"].map(CATEGORY_LABELS)
    order = [CATEGORY_LABELS[i] for i in (1, 2, 3, 4)]
    palette = {CATEGORY_LABELS[i]: CATEGORY_COLORS[i] for i in (1, 2, 3, 4)}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sns.boxplot(data=df, x="category_label", y="top1_similarity", order=order,
                palette=palette, ax=axes[0])
    axes[0].axhline(threshold, color="black", linestyle="--", linewidth=1, label=f"threshold={threshold:.3f}")
    axes[0].set_title(f"Box Plot: Top-1 Similarity {title_suffix}")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Top-1 Similarity")
    axes[0].tick_params(axis="x", labelsize=9)
    axes[0].legend()

    sns.violinplot(data=df, x="category_label", y="top1_similarity", order=order,
                    palette=palette, ax=axes[1], cut=0)
    axes[1].axhline(threshold, color="black", linestyle="--", linewidth=1, label=f"threshold={threshold:.3f}")
    axes[1].set_title(f"Violin Plot: Top-1 Similarity {title_suffix}")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Top-1 Similarity")
    axes[1].tick_params(axis="x", labelsize=9)
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[เซฟแล้ว] -> {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"],
                         help="split ที่จะเอามาทำ box/violin plot จริง (ปกติคือ test)")
    parser.add_argument("--threshold", type=float, default=None,
                         help="ระบุ threshold คงที่ตรงๆ (ถ้าใส่ค่านี้ จะไม่สนใจ --adaptive เลย)")
    parser.add_argument("--adaptive", action="store_true",
                         help="เปิด adaptive threshold: หา threshold ที่ดีที่สุด (F1 สูงสุด) จาก "
                              "val set แยกต่างหาก แล้วเอาไปใช้กับ --split ที่ระบุ "
                              "(ไม่ใช้ split เดียวกันหา+วัดผล กัน data leakage) "
                              "ถ้าไม่ใส่ --threshold และไม่ใส่ --adaptive จะใช้ cfg.eval.fixed_threshold จาก config แทน")
    parser.add_argument("--output_dir", type=str, default=None,
                         help="ถ้าไม่ใส่ จะเซฟไว้ข้างๆ checkpoint อัตโนมัติ")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")

    model = build_encoder(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    def extract_for_split(split_name):
        ds_ = build_eval_dataset(cfg, split=split_name)
        loader_ = DataLoader(ds_, batch_size=cfg.eval.batch_size, shuffle=False, num_workers=2)
        emb_, labels_ = extract_embeddings(model, loader_, device)
        sim_matrix_ = dense_similarity_matrix(emb_, emb_, cfg)
        return sim_matrix_, labels_

    # --- หา threshold ก่อน (ตามลำดับความสำคัญ: --threshold > --adaptive > config) ---
    if args.threshold is not None:
        threshold = args.threshold
        print(f"[INFO] ใช้ threshold คงที่ตามที่ระบุ: {threshold:.4f}")
    elif args.adaptive:
        print(f"[INFO] --adaptive: หา threshold จาก val set แยกต่างหาก (กัน leakage)...")
        val_sim_matrix, val_labels = extract_for_split("val")
        pair_sims, pair_same = build_pairwise_labels_and_sims(val_sim_matrix, val_labels)
        threshold = find_best_threshold(pair_sims, pair_same)
        print(f"[INFO] adaptive threshold จาก val set = {threshold:.4f}")
    else:
        threshold = float(cfg.eval.fixed_threshold)
        print(f"[INFO] ใช้ cfg.eval.fixed_threshold จาก config: {threshold:.4f}")

    # --- extract embedding ของ split ที่จะเอามาวิเคราะห์จริง (test ปกติ) ---
    if args.adaptive and args.split == "val":
        # ถ้า adaptive และ split ที่จะวิเคราะห์คือ val พอดี ใช้ผลที่ extract ไปแล้วซ้ำได้เลย ไม่ต้องรันซ้ำ
        sim_matrix, labels = val_sim_matrix, val_labels
    else:
        sim_matrix, labels = extract_for_split(args.split)

    df = compute_top1_categories(sim_matrix, labels, threshold)

    print("\n=== สรุปจำนวนต่อกลุ่ม ===")
    counts = df["category"].value_counts().reindex([1, 2, 3, 4], fill_value=0)
    for cat in (1, 2, 3, 4):
        label = CATEGORY_LABELS[cat].replace("\n", " ")
        n = counts[cat]
        pct = n / len(df) * 100
        print(f"  {label}: {n} ภาพ ({pct:.1f}%)")

    print("\n=== ค่าสถิติ similarity ต่อกลุ่ม ===")
    print(df.groupby("category")["top1_similarity"].describe().round(4).to_string())

    if args.threshold is not None:
        th_tag = f"th{threshold:.2f}"
    elif args.adaptive:
        th_tag = "adaptive"
    else:
        th_tag = "cfgfixed"

    if args.output_dir:
        out_dir = args.output_dir
    else:
        ckpt_dir = os.path.dirname(os.path.abspath(args.checkpoint))
        out_dir = os.path.join(ckpt_dir, "top1_analysis")

    ckpt_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    csv_path = os.path.join(out_dir, f"top1_categories_{ckpt_name}_{args.split}_{th_tag}.csv")
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"\n[เซฟแล้ว] รายละเอียดทุกภาพ -> {csv_path}")

    plot_path = os.path.join(out_dir, f"top1_boxviolin_{ckpt_name}_{args.split}_{th_tag}.png")
    plot_box_violin(df, threshold, title_suffix=f"({ckpt_name}, {args.split}, {th_tag})", save_path=plot_path)


if __name__ == "__main__":
    main()