"""
รัน eval เต็มรูปแบบ (Classification + Retrieval Metrics) บน checkpoint ที่เทรนแล้ว

ใช้งานปกติ (threshold เดียว ตาม config eval.threshold_search / eval.fixed_threshold):
    python scripts/eval.py --checkpoint outputs/checkpoints/best_vgg16_fold1_triplet.pt --split test

สแกน threshold อัตโนมัติ 90 -> 40 ทีละ 5 (0.90 -> 0.40 ทีละ 0.05) แล้วบันทึก
classification metrics matrix ของทุก threshold ลง outputs/eval_results/threshold_*:
    python scripts/eval.py --checkpoint outputs/checkpoints/best_vgg16_fold1_triplet.pt --split test --sweep_threshold
(หรือกำหนด eval.threshold_sweep.enabled: true ใน config.yaml ก็ไม่ต้องใส่ flag นี้)

รันหลาย fold ในคำสั่งเดียว (ไม่ต้องรันทีละ fold เอง) — ต้องระบุ checkpoint แบบ pattern
ที่มี {fold} ให้ script แทนที่เลขให้อัตโนมัติ:
    python scripts/eval.py --checkpoint "outputs/checkpoints/best_vgg16_fold{fold}_triplet.pt" --split test --fold_mode all
(หรือกำหนด train.fold_mode: "all" ใน config.yaml ก็ได้เช่นกัน — ค่า default ของ fold_mode มาจาก config
เสมอ ถ้าไม่ระบุ --fold_mode ใน CLI)
"""
import sys
import os
import argparse
import json
import csv
import re
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

sys.path.append(os.getcwd())
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

from src.config import load_config
from src.data.dataset import FoldImageDataset  # noqa: kept for fallback readability
from src.data.csv_dataset import build_eval_dataset
from src.models.encoder import build_encoder
from src.engine.trainer import extract_embeddings
from src.engine.faiss_index import dense_similarity_matrix
from src.engine.metrics import (
    classification_metrics,
    retrieval_metrics,
    format_report,
    threshold_sweep_metrics,
    format_threshold_sweep_csv,
    export_pairwise_sim_csv,
)


_AUGMENT_SUFFIX_RE = re.compile(
    r"_(?:original|hue_[mp]\d+|sat_(?:high|low)|rotate_\d+deg|blur_\d+|crop_\d+pct)$"
)
_COPY_INDEX_SUFFIX_RE = re.compile(r"\s*\(\d+\)$")


def evaluation_identity(image_path: str) -> str:
    """Return the eval identity, grouping copies such as ``name`` and ``name(2)``."""
    stem = _AUGMENT_SUFFIX_RE.sub("", Path(image_path).stem)
    return _COPY_INDEX_SUFFIX_RE.sub("", stem)


def evaluation_identity_labels(filepaths) -> np.ndarray:
    """Create deterministic labels from normalized filenames for eval-only metrics."""
    identities = [evaluation_identity(path) for path in filepaths]
    identity_to_idx = {identity: idx for idx, identity in enumerate(sorted(set(identities)))}
    return np.array([identity_to_idx[identity] for identity in identities], dtype=np.int64)


def build_threshold_list(cfg) -> list:
    """สร้าง list ของ threshold ตาม config eval.threshold_sweep (start -> end ลดทีละ step)
    ค่าใน config เป็นหน่วย *100 (เช่น 90 -> threshold 0.90) เพื่อให้อ่าน/แก้ง่าย"""
    sweep_cfg = cfg.eval.threshold_sweep
    start, end, step = int(sweep_cfg.start), int(sweep_cfg.end), int(sweep_cfg.step)
    if step <= 0:
        raise ValueError("eval.threshold_sweep.step ต้องเป็นค่าบวก (ระบบจะลดค่าให้เองตาม start->end)")
    values = list(range(start, end - 1, -step))  # รวม end ด้วย เช่น 90..40 step 5
    return [v / 100.0 for v in values]


def run_threshold_sweep(cfg, sim_matrix, labels, fold: int, split: str):
    thresholds = build_threshold_list(cfg)
    print(f"[INFO] สแกน threshold {thresholds[0]:.2f} -> {thresholds[-1]:.2f} "
          f"(ทีละ {cfg.eval.threshold_sweep.step / 100:.2f}, ทั้งหมด {len(thresholds)} ค่า)...")

    sweep_results = threshold_sweep_metrics(sim_matrix, labels, thresholds)

    for m in sweep_results:
        print(f"  threshold={m['threshold']:.2f}  acc={m['accuracy']:.2f}%  "
              f"prec={m['precision']:.2f}%  recall={m['recall']:.2f}%  f1={m['f1']:.2f}%  "
              f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}")

    os.makedirs(cfg.eval.results_dir, exist_ok=True)
    base_name = f"threshold_{cfg.model.backbone}_fold{fold}_{split}_{cfg.loss.type}_{cfg.faiss.index_type}"

    csv_path = os.path.join(cfg.eval.results_dir, base_name + ".csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(format_threshold_sweep_csv(sweep_results))

    json_path = os.path.join(cfg.eval.results_dir, base_name + ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2, ensure_ascii=False)

    print(f"[INFO] บันทึกผล threshold sweep (csv) -> {csv_path}")
    print(f"[INFO] บันทึกผล threshold sweep (json) -> {json_path}")
    return sweep_results


def annotate_pairwise_predictions(sim_csv_path: str, threshold: float):
    """
    เปิด CSV รายคู่ (image1, image2, label1, label2, same, similarity) ที่ export ไว้แล้ว,
    เพิ่มคอลัมน์ predicted_label / actual_label ("Same"/"Different") ตาม threshold,
    แล้วเขียนทับ CSV เดิม (ไม่สร้างกราฟใดๆ ในนี้ — เอาไปทำ boxplot ต่อในสคริปต์แยก)

    predicted_label: มาจากเทียบ similarity กับ threshold โดยตรง
    actual_label:    มาจากคอลัมน์ same เดิม (label1 == label2 หรือไม่)
    category:        TP/FN/FP/TN (confusion-matrix style) เผื่อเอาไปกรอง/plot ต่อได้เลย
    """
    df = pd.read_csv(sim_csv_path)

    required = {"image1", "image2", "label1", "label2", "same", "similarity"}
    missing = required - set(df.columns)
    if missing:
        print(f"[คำเตือน] ข้ามการเพิ่มคอลัมน์ predicted/actual label: ไม่พบคอลัมน์ {missing} ใน {sim_csv_path}")
        return

    df["predicted_same"] = df["similarity"] >= threshold
    df["predicted_label"] = df["predicted_same"].map({True: "Same", False: "Different"})
    df["actual_label"] = df["same"].astype(bool).map({True: "Same", False: "Different"})

    def _category(row):
        if row["actual_label"] == "Same" and row["predicted_label"] == "Same":
            return "TP"
        if row["actual_label"] == "Same" and row["predicted_label"] == "Different":
            return "FN"
        if row["actual_label"] == "Different" and row["predicted_label"] == "Same":
            return "FP"
        return "TN"

    df["category"] = df.apply(_category, axis=1)

    df.to_csv(sim_csv_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] เพิ่มคอลัมน์ predicted_label/actual_label/category แล้วบันทึกทับ -> {sim_csv_path}")


def save_topk_results_csv(sim_matrix, labels, filepaths, cfg, fold: int, split: str,
                          output_root: str):
    """บันทึกผล retrieval ราย query พร้อม similarity ของอันดับ 1 ถึง 5."""
    model_name = str(cfg.model.backbone).replace("/", "_")
    output_dir = os.path.join(output_root, model_name)
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(
        output_dir,
        f"topk_{model_name}_fold{fold}_{split}_{cfg.loss.type}_{cfg.faiss.index_type}.csv",
    )

    fieldnames = ["query_path", "query_label"]
    for rank in range(1, 6):
        fieldnames.extend([
            f"top{rank}_path", f"top{rank}_label",
            f"top{rank}_similarity", f"top{rank}_candidate_correct",
        ])
    fieldnames.extend(["top1_correct", "top5_correct"])

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for query_idx, query_label_idx in enumerate(labels):
            similarities = sim_matrix[query_idx].copy()
            similarities[query_idx] = -np.inf  # exclude the query image itself
            ranked_indices = np.argsort(-similarities)[:5]
            query_label = evaluation_identity(filepaths[query_idx])
            row = {"query_path": filepaths[query_idx], "query_label": query_label}
            rank_correct = []

            for rank, gallery_idx in enumerate(ranked_indices, start=1):
                is_correct = bool(labels[gallery_idx] == query_label_idx)
                rank_correct.append(is_correct)
                row.update({
                    f"top{rank}_path": filepaths[gallery_idx],
                    f"top{rank}_label": evaluation_identity(filepaths[gallery_idx]),
                    f"top{rank}_similarity": f"{float(similarities[gallery_idx]):.8f}",
                    f"top{rank}_candidate_correct": int(is_correct),
                })

            row["top1_correct"] = int(rank_correct[0]) if rank_correct else 0
            row["top5_correct"] = int(any(rank_correct))
            writer.writerow(row)

    print(f"[INFO] บันทึก Top-1/Top-5 พร้อม similarity ({len(filepaths)} queries) -> {csv_path}")


def format_retrieval_report(ret_metrics: dict) -> str:
    lines = ["[Retrieval Metrics]", f"  Queries    : {ret_metrics['queries']:,}",
             f"  Valid      : {ret_metrics['valid_queries']:,}"]
    for k, value in ret_metrics.items():
        if k.startswith("recall_at_"):
            lines.append(f"  Top-{k.replace('recall_at_', '', 1)}     : {value:.2f}%")
    return "\n".join(lines)



def run_eval_for_fold(cfg, checkpoint_path: str, fold: int, split: str,
                       measure_latency: bool, sweep_threshold: bool, device,
                       save_sim_csv: bool = False, save_topk_csv: bool = False,
                       topk_output_dir: str = None, retrieval_only: bool = False):
    cfg.train.active_fold = fold  # ให้ build_eval_dataset (ซึ่งอ่าน cfg.train.active_fold) ใช้ fold นี้

    print(f"\n{'=' * 60}\n[FOLD {fold}] โหลด checkpoint: {checkpoint_path}\n{'=' * 60}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"ไม่พบ checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = build_encoder(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ds = build_eval_dataset(cfg, split=split)
    loader = DataLoader(ds, batch_size=cfg.eval.batch_size, shuffle=False,
                         num_workers=cfg.data.num_workers)

    print(f"[INFO] สกัด embedding จาก {len(ds)} ภาพ (fold{fold}/{split})...")
    if measure_latency:
        emb, labels, lat = extract_embeddings(model, loader, device, measure_latency=True)
    else:
        emb, labels = extract_embeddings(model, loader, device)
        lat = None

    print(f"[INFO] สร้าง FAISS index (type={cfg.faiss.index_type}) จาก embedding แล้ว search แบบ full "
          f"เพื่อคำนวณ similarity matrix (eval/threshold sweep จะใช้ผลจาก FAISS index จริง)...")
    sim_matrix = dense_similarity_matrix(emb, emb, cfg)

    filepaths = [p for p, _ in ds.samples]
    eval_labels = evaluation_identity_labels(filepaths)
    if not np.array_equal(labels, eval_labels):
        print(f"[INFO] Eval identity normalization: {len(set(labels))} -> {len(set(eval_labels))} "
              "(รวมชื่อที่ต่างกันเฉพาะเลขในวงเล็บ เช่น name และ name(2))")

    if save_topk_csv:
        save_topk_results_csv(
            sim_matrix, eval_labels, filepaths, cfg, fold, split,
            topk_output_dir or f"{PROCESS_ROOT}/9_ROI_Crop/exp2_robust/eval_topk_results",
        )

    # --- เซฟ similarity รายคู่ทั้งหมดลง CSV (ไว้เอาไป analyse เอง) ---
    if save_sim_csv:
        idx_to_class = {v: k for k, v in ds.class_to_idx.items()}
        # labels ที่ได้จาก extract_embeddings เป็น int index -> แปลงกลับเป็นชื่อ class จริงให้อ่านง่าย
        readable_labels = np.array([evaluation_identity(path) for path in filepaths])
        os.makedirs(cfg.eval.results_dir, exist_ok=True)
        sim_csv_path = os.path.join(
            cfg.eval.results_dir,
            f"sim_pairwise_{cfg.model.backbone}_fold{fold}_{split}_{cfg.loss.type}_{cfg.faiss.index_type}.csv"
        )
        csv_content = export_pairwise_sim_csv(sim_matrix, readable_labels, filepaths)
        with open(sim_csv_path, "w", encoding="utf-8") as f:
            f.write(csv_content)
        print(f"[INFO] บันทึก similarity รายคู่ทั้งหมด ({len(filepaths)} ภาพ, "
              f"{len(filepaths)*(len(filepaths)-1)//2} คู่) -> {sim_csv_path}")

        # --- เพิ่ม predicted_label/actual_label ต่อคู่ลง CSV เดิม (ไม่สร้างกราฟในนี้) ---
        annotate_pairwise_predictions(
            sim_csv_path=sim_csv_path,
            threshold=float(cfg.eval.fixed_threshold),
        )

    # --- โหมด threshold sweep: สแกนหลาย threshold แทนการใช้ threshold เดียว ---
    if sweep_threshold and not retrieval_only:
        run_threshold_sweep(cfg, sim_matrix, eval_labels, fold, split)

    # --- โหมดปกติ: classification (threshold เดียว) + retrieval metrics เหมือนเดิม ---
    ret_m = retrieval_metrics(sim_matrix, eval_labels, eval_labels, top_k=tuple(cfg.eval.top_k), same_set=True)
    if retrieval_only:
        cls_m = None
        report = format_retrieval_report(ret_m)
    else:
        cls_m = classification_metrics(
            sim_matrix, eval_labels,
            threshold=cfg.eval.fixed_threshold,
            threshold_search=cfg.eval.threshold_search,
        )
        report = format_report(cls_m, ret_m)

    if lat is not None:
        report += "\n\n[Inference Latency] (batch_size={}, device={})\n".format(
            lat["batch_size"], device
        )
        report += f"  Batch mean       : {lat['batch_mean_ms']:.2f} ms\n"
        report += f"  Batch p95        : {lat['batch_p95_ms']:.2f} ms\n"
        report += f"  Per-image        : {lat['per_image_ms']:.3f} ms\n"
        report += f"  Throughput       : {lat['throughput_images_per_sec']:.2f} images/sec\n"
        report += f"  Batches measured : {lat['num_batches_measured']} (batch 0 ตัดทิ้งเป็น warmup)"

    print("\n" + report)

    os.makedirs(cfg.eval.results_dir, exist_ok=True)
    out_path = os.path.join(cfg.eval.results_dir,
                             f"eval_{cfg.model.backbone}_fold{fold}_{split}_{cfg.loss.type}_{cfg.faiss.index_type}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)

    json_path = out_path.replace(".txt", ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        payload = {
            "index_type": cfg.faiss.index_type,
            "fold": fold, "split": split,
            "retrieval": ret_m,
        }
        if cls_m is not None:
            payload["classification"] = cls_m
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n[INFO] บันทึกผลลัพธ์ -> {out_path}")
    print(f"[INFO] บันทึกผลลัพธ์ (json) -> {json_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True,
                         help="path checkpoint เดียว หรือ pattern ที่มี {fold} เช่น "
                              "'outputs/checkpoints/best_vgg16_fold{fold}_triplet.pt' "
                              "(ต้องใส่ {fold} ถ้าจะใช้ --fold_mode all)")
    parser.add_argument("--fold", type=int, default=None,
                         help="ถ้าไม่ระบุ ใช้ active_fold จาก config (ใช้ได้เฉพาะตอน fold_mode=single)")
    parser.add_argument("--fold_mode", type=str, default=None, choices=["single", "all"],
                         help="single = รันเฉพาะ 1 fold, all = วนรันทุก fold (1..data.num_folds) "
                              "ถ้าไม่ระบุ จะใช้ค่าจาก config train.fold_mode")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--measure_latency", action="store_true",
                         help="วัด inference latency/throughput ระดับ batch เพิ่มเติม")
    parser.add_argument("--sweep_threshold", action="store_true",
                         help="สแกน threshold ตาม config eval.threshold_sweep (90->40 ทีละ 5 โดย default) "
                              "แล้วบันทึก classification matrix ทุก threshold ลง outputs/eval_results/threshold_*")
    parser.add_argument("--save_sim_csv", action="store_true",
                         help="บันทึก cosine similarity ของทุกคู่ภาพ (ไม่ใช่แค่ค่าสรุป) ลง "
                              "outputs/eval_results/sim_pairwise_*.csv เอาไว้วิเคราะห์ต่อเอง "
                              "คำเตือน: จำนวนคู่ = N*(N-1)/2 ถ้า N ใหญ่มากไฟล์จะใหญ่ตาม")
    parser.add_argument("--save_topk_csv", action="store_true",
                        help="บันทึกผล retrieval ราย query ของ Top-1/Top-5 พร้อม similarity "
                             "ลงโฟลเดอร์กลางใต้ Process/9_ROI_Crop/exp2_robust/eval_topk_results")
    parser.add_argument("--topk_output_dir", type=str,
                        default=f"{PROCESS_ROOT}/9_ROI_Crop/exp2_robust/eval_topk_results",
                        help="โฟลเดอร์กลางสำหรับผล --save_topk_csv")
    parser.add_argument("--retrieval_only", action="store_true",
                        help="ข้าม classification metrics และรายงานเฉพาะ Top-K retrieval")
    parser.add_argument("--index_type", type=str, default=None,
                         choices=["flat_ip", "ivf_flat", "hnsw"],
                         help="override cfg.faiss.index_type ชั่วคราว (ไม่แก้ไฟล์ config จริง) "
                              "ใช้เทียบผล accuracy ระหว่าง flat_ip กับ ivf_flat โดยไม่ต้องแก้ config "
                              "ทุกครั้ง (dense_similarity_matrix สร้าง index ใหม่ในหน่วยความจำทุกครั้งอยู่แล้ว "
                              "ไม่กระทบไฟล์ index ที่เซฟไว้บน disk)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.index_type is not None:
        cfg.faiss.index_type = args.index_type
        print(f"[INFO] Override cfg.faiss.index_type -> {args.index_type}")
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")

    fold_mode = args.fold_mode if args.fold_mode is not None else cfg.train.fold_mode
    sweep_threshold = args.sweep_threshold or bool(cfg.eval.threshold_sweep.enabled)

    if fold_mode == "all":
        if "{fold}" not in args.checkpoint:
            raise ValueError(
                "--fold_mode all ต้องใช้ --checkpoint เป็น pattern ที่มี '{fold}' อยู่ในชื่อไฟล์ "
                "เช่น outputs/checkpoints/best_vgg16_fold{fold}_triplet.pt เพื่อให้ระบบแทนที่เลข fold "
                "1..%d ให้อัตโนมัติ" % cfg.data.num_folds
            )
        folds = list(range(1, cfg.data.num_folds + 1))
        print(f"[INFO] fold_mode=all -> รันทุก fold: {folds}")
        for fold in folds:
            ckpt_path = (args.checkpoint
                         .replace("{fold}", str(fold))
                         .replace("{backbone}", str(cfg.model.backbone))
                         .replace("{loss}", str(cfg.loss.type)))
            run_eval_for_fold(cfg, ckpt_path, fold, args.split,
                               args.measure_latency, sweep_threshold, device,
                               save_sim_csv=args.save_sim_csv,
                               save_topk_csv=args.save_topk_csv,
                               topk_output_dir=args.topk_output_dir,
                               retrieval_only=args.retrieval_only)
    else:
        fold = args.fold if args.fold is not None else cfg.train.active_fold
        ckpt_path = (args.checkpoint
                     .replace("{fold}", str(fold))
                     .replace("{backbone}", str(cfg.model.backbone))
                     .replace("{loss}", str(cfg.loss.type)))
        run_eval_for_fold(cfg, ckpt_path, fold, args.split,
                           args.measure_latency, sweep_threshold, device,
                           save_sim_csv=args.save_sim_csv,
                           save_topk_csv=args.save_topk_csv,
                           topk_output_dir=args.topk_output_dir,
                           retrieval_only=args.retrieval_only)


if __name__ == "__main__":
    main()
