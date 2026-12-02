"""
คำนวณ 2 กลุ่ม metric:
  1) Classification Metrics (pair-based: same/different class จาก cosine similarity + threshold)
  2) Retrieval Metrics (mAP, Recall@K)

Output format ตรงกับที่ระบุ:
[Classification Metrics]
  Accuracy / Precision / Recall / F1 / AUROC / Threshold / Samples / TP/FP/FN/TN / Sim pos/neg mean
[Retrieval Metrics]
  mAP / Recall@1 / Recall@5 / Recall@10 / Queries
"""
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve


def build_pairwise_labels_and_sims(sim_matrix: np.ndarray, labels: np.ndarray):
    """สร้างคู่ทั้งหมด (i<j) พร้อม cosine similarity (จาก sim_matrix ที่คำนวณผ่าน FAISS index มาแล้ว)
    และ ground-truth (same class หรือไม่). sim_matrix ต้องเป็น NxN สมมาตร (query set == gallery set)"""
    n = sim_matrix.shape[0]
    iu = np.triu_indices(n, k=1)
    sims = sim_matrix[iu]
    same = (labels[iu[0]] == labels[iu[1]]).astype(int)
    return sims, same


def export_pairwise_sim_csv(sim_matrix: np.ndarray, labels: np.ndarray, filepaths: list) -> str:
    """
    สร้างเนื้อหา CSV ของ similarity ทุกคู่ (i<j) พร้อมชื่อไฟล์ทั้งสองข้าง label(same/diff)
    ใช้เอาไปวิเคราะห์ต่อ (เช่น ดู distribution, หา threshold ที่เหมาะสมเอง, debug คู่ที่ทายผิด)
    คอลัมน์: image1,image2,label1,label2,same,similarity
    - same: 1 = คลาสเดียวกัน (ground truth), 0 = คนละคลาส
    """
    n = sim_matrix.shape[0]
    assert len(filepaths) == n, (
        f"จำนวน filepaths ({len(filepaths)}) ไม่ตรงกับขนาด sim_matrix ({n}) "
        f"-> เช็คว่า extract_embeddings กับ dataset.samples อยู่ลำดับเดียวกัน (shuffle ต้องเป็น False)"
    )
    iu = np.triu_indices(n, k=1)
    rows = ["image1,image2,label1,label2,same,similarity"]
    for i, j in zip(iu[0], iu[1]):
        same = int(labels[i] == labels[j])
        rows.append(f"{filepaths[i]},{filepaths[j]},{labels[i]},{labels[j]},{same},{sim_matrix[i, j]:.6f}")
    return "\n".join(rows)


def find_best_threshold(sims: np.ndarray, y_true: np.ndarray):
    """หา threshold ที่ให้ F1 สูงสุดจาก precision-recall curve"""
    precision, recall, thresholds = precision_recall_curve(y_true, sims)
    f1s = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = np.nanargmax(f1s[:-1]) if len(thresholds) > 0 else 0
    return float(thresholds[best_idx]) if len(thresholds) > 0 else 0.5


def classification_metrics_from_sims(sims: np.ndarray, y_true: np.ndarray, threshold: float):
    """คำนวณ classification metrics ทั้งหมดจาก sims/y_true ที่คำนวณไว้แล้ว ที่ threshold ที่กำหนด
    (แยกออกมาจาก classification_metrics เพื่อให้ threshold_sweep_metrics เรียกซ้ำได้โดยไม่ต้องคำนวณ
    pairwise similarity ใหม่ทุกรอบ)"""
    y_pred = (sims >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    auroc = roc_auc_score(y_true, sims) if len(np.unique(y_true)) > 1 else float("nan")

    sim_pos_mean = float(sims[y_true == 1].mean()) if np.any(y_true == 1) else float("nan")
    sim_neg_mean = float(sims[y_true == 0].mean()) if np.any(y_true == 0) else float("nan")

    return {
        "accuracy": accuracy * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100,
        "auroc": auroc * 100,
        "threshold": threshold,
        "samples": len(y_true),
        "pos": int(np.sum(y_true == 1)),
        "neg": int(np.sum(y_true == 0)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "sim_pos_mean": sim_pos_mean,
        "sim_neg_mean": sim_neg_mean,
    }


def classification_metrics(sim_matrix: np.ndarray, labels: np.ndarray,
                            threshold: float = None, threshold_search: bool = True):
    sims, y_true = build_pairwise_labels_and_sims(sim_matrix, labels)

    if threshold_search or threshold is None:
        threshold = find_best_threshold(sims, y_true)

    return classification_metrics_from_sims(sims, y_true, threshold)


def threshold_sweep_metrics(sim_matrix: np.ndarray, labels: np.ndarray, thresholds):
    """รัน classification metrics ที่ threshold หลายค่า โดยคำนวณ pairwise similarity แค่ครั้งเดียว
    คืนค่าเป็น list ของ dict (โครงเดียวกับผลลัพธ์ classification_metrics) เรียงตามลำดับ thresholds ที่ส่งเข้ามา"""
    sims, y_true = build_pairwise_labels_and_sims(sim_matrix, labels)
    return [classification_metrics_from_sims(sims, y_true, float(t)) for t in thresholds]


def retrieval_metrics(sim_matrix: np.ndarray, query_labels: np.ndarray,
                       gallery_labels: np.ndarray, top_k=(1, 5, 10),
                       same_set: bool = True):
    """
    mAP + Recall@K จาก sim_matrix (Nq, Ng) ที่คำนวณผ่าน FAISS index มาแล้ว
    same_set=True: query set และ gallery set เป็น embedding ชุดเดียวกัน -> mask ตัวเอง (leave-one-out)
    same_set=False: query/gallery คนละ set กัน -> ไม่ต้อง mask
    """
    n_q = sim_matrix.shape[0]

    aps = []
    recalls_at_k = {k: [] for k in top_k}
    valid_queries = 0

    for i in range(n_q):
        sims = sim_matrix[i].copy()
        if same_set:
            sims[i] = -np.inf  # ไม่นับตัวเอง (leave-one-out)

        order = np.argsort(-sims)
        ranked_labels = gallery_labels[order]
        relevant = (ranked_labels == query_labels[i]).astype(int)

        if relevant.sum() == 0:
            continue
        valid_queries += 1

        # Average Precision
        cum_hits = np.cumsum(relevant)
        precisions_at_hits = cum_hits / (np.arange(len(relevant)) + 1)
        ap = (precisions_at_hits * relevant).sum() / relevant.sum()
        aps.append(ap)

        # Recall@K -> 1 ถ้ามี relevant อย่างน้อย 1 ตัวใน top-K
        for k in top_k:
            recalls_at_k[k].append(1.0 if relevant[:k].sum() > 0 else 0.0)

    result = {
        "mAP": float(np.mean(aps)) * 100 if aps else float("nan"),
        "queries": n_q,
        "valid_queries": valid_queries,
    }
    for k in top_k:
        result[f"recall_at_{k}"] = float(np.mean(recalls_at_k[k])) * 100 if recalls_at_k[k] else float("nan")
    return result


def format_threshold_sweep_csv(sweep_results: list) -> str:
    """แปลง list ของ classification metrics (จาก threshold_sweep_metrics) เป็น CSV string
    1 แถว = 1 threshold, คอลัมน์ = confusion matrix + metrics ทั้งหมด"""
    cols = ["threshold", "accuracy", "precision", "recall", "f1", "auroc",
            "tp", "fp", "fn", "tn", "samples", "pos", "neg",
            "sim_pos_mean", "sim_neg_mean"]
    lines = [",".join(cols)]
    for m in sweep_results:
        row = []
        for c in cols:
            v = m[c]
            row.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        lines.append(",".join(row))
    return "\n".join(lines)


def format_report(cls_metrics: dict, ret_metrics: dict) -> str:
    lines = []
    lines.append("[Classification Metrics]")
    lines.append(f"  Accuracy   : {cls_metrics['accuracy']:.2f}%")
    lines.append(f"  Precision  : {cls_metrics['precision']:.2f}%")
    lines.append(f"  Recall     : {cls_metrics['recall']:.2f}%")
    lines.append(f"  F1         : {cls_metrics['f1']:.2f}%")
    lines.append(f"  AUROC      : {cls_metrics['auroc']:.2f}%")
    lines.append(f"  Threshold  : {cls_metrics['threshold']:.4f}")
    lines.append(f"  Samples    : {cls_metrics['samples']:,}  "
                 f"(pos={cls_metrics['pos']:,}  neg={cls_metrics['neg']:,})")
    lines.append(f"  TP={cls_metrics['tp']}  FP={cls_metrics['fp']}  "
                 f"FN={cls_metrics['fn']}  TN={cls_metrics['tn']}")
    lines.append(f"  Sim pos mean : {cls_metrics['sim_pos_mean']:.4f}")
    lines.append(f"  Sim neg mean : {cls_metrics['sim_neg_mean']:.4f}")
    lines.append("")
    lines.append("[Retrieval Metrics]")
    lines.append(f"  mAP        : {ret_metrics['mAP']:.2f}%")
    for k in [1, 5, 10]:
        key = f"recall_at_{k}"
        if key in ret_metrics:
            lines.append(f"  Recall@{k:<2}  : {ret_metrics[key]:.2f}%")
    lines.append(f"  Queries    : {ret_metrics['queries']}  (valid={ret_metrics['valid_queries']})")
    return "\n".join(lines)
