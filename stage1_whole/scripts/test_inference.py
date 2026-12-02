"""
Testing script — implement ตาม diagram เต็มรูปแบบ:
input image -> Encoder -> cosine sim กับ FAISS -> threshold / top-K ranking -> Result

python scripts/test_inference.py \
    --checkpoint outputs/checkpoints/best_fold0_triplet.pt \
    --image path/to/query.jpg \
    --top_k 5
"""
import sys
import os
import time
import argparse
import torch
import numpy as np
from PIL import Image

sys.path.append(os.getcwd())

from src.config import load_config
from src.data.dataset import build_transforms
from src.models.encoder import build_encoder
from src.engine.faiss_index import load_index, search, threshold_filter


def load_model(cfg, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_encoder(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def _sync(device):
    """GPU เป็น async ต้อง sync ก่อนจับเวลา ไม่งั้น latency จะวัดผิด (ต่ำเกินจริง)"""
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def encode_image(model, image_path, cfg, device, warmup: int = 5, repeat: int = 20):
    """
    คืนค่า (embedding, latency_report)
    รัน warmup ก่อน (GPU ต้อง warm cache/cuDNN autotune) แล้ววัดจริงหลายรอบเอา mean/percentile
    """
    transform = build_transforms(cfg, split="test")
    img = Image.open(image_path).convert("RGB")

    t0 = time.perf_counter()
    tensor = transform(img).unsqueeze(0).to(device)
    _sync(device)
    preprocess_ms = (time.perf_counter() - t0) * 1000

    for _ in range(warmup):
        _ = model(tensor, normalize=True)
    _sync(device)

    times_ms = []
    for _ in range(repeat):
        _sync(device)
        t0 = time.perf_counter()
        emb = model(tensor, normalize=True)
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000)

    times_ms = np.array(times_ms)
    latency_report = {
        "preprocess_ms": preprocess_ms,
        "encoder_mean_ms": float(times_ms.mean()),
        "encoder_std_ms": float(times_ms.std()),
        "encoder_p50_ms": float(np.percentile(times_ms, 50)),
        "encoder_p95_ms": float(np.percentile(times_ms, 95)),
        "encoder_p99_ms": float(np.percentile(times_ms, 99)),
        "encoder_min_ms": float(times_ms.min()),
        "encoder_max_ms": float(times_ms.max()),
        "total_ms": preprocess_ms + float(times_ms.mean()),
        "runs": repeat,
    }
    return emb.cpu().numpy(), latency_report


def print_latency_report(report: dict, device):
    print(f"\n[Inference Latency] (device={device}, runs={report['runs']}, warmup ตัดทิ้งแล้ว)")
    print(f"  Preprocess       : {report['preprocess_ms']:.2f} ms")
    print(f"  Encoder forward  : mean={report['encoder_mean_ms']:.2f} ms  std={report['encoder_std_ms']:.2f} ms")
    print(f"    p50={report['encoder_p50_ms']:.2f} ms  p95={report['encoder_p95_ms']:.2f} ms  "
          f"p99={report['encoder_p99_ms']:.2f} ms")
    print(f"    min={report['encoder_min_ms']:.2f} ms  max={report['encoder_max_ms']:.2f} ms")
    print(f"  Total (preprocess+encoder) : {report['total_ms']:.2f} ms")
    print(f"  Throughput (encoder only)  : {1000.0/report['encoder_mean_ms']:.2f} images/sec")


def build_result_image(query_path, ranked_idxs, ranked_sims, gallery_paths, gallery_labels,
                        threshold, save_path, thumb_size=180):
    """
    วาดภาพผลลัพธ์แบบเห็นจริง: query ทางซ้าย + top-K จากซ้ายไปขวา
    พร้อม label (path) และ similarity กำกับใต้แต่ละรูป (สีเขียว = ผ่าน threshold, สีแดง = ไม่ผ่าน)
    """
    from PIL import Image, ImageDraw, ImageFont

    n = len(ranked_idxs)
    pad = 20
    text_h = 55
    cell_w = thumb_size + pad
    canvas_w = cell_w * (n + 1) + pad
    canvas_h = thumb_size + text_h + pad * 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
        font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
        font_bold = font

    def paste_thumb(img_path, x, border_color=None):
        try:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((thumb_size, thumb_size))
        except Exception:
            im = Image.new("RGB", (thumb_size, thumb_size), "gray")
        offset_y = pad + (thumb_size - im.size[1]) // 2
        offset_x = x + (thumb_size - im.size[0]) // 2
        canvas.paste(im, (offset_x, offset_y))
        if border_color:
            draw.rectangle(
                [x, pad, x + thumb_size, pad + thumb_size], outline=border_color, width=4
            )

    # --- query ---
    paste_thumb(query_path, pad)
    draw.text((pad, pad + thumb_size + 5), "QUERY", font=font_bold, fill="blue")
    query_name = os.path.basename(query_path)
    draw.text((pad, pad + thumb_size + 22), query_name[:22], font=font, fill="black")

    # --- top-K ---
    for rank, (i, s) in enumerate(zip(ranked_idxs, ranked_sims), start=1):
        x = cell_w * rank + pad
        passed = s >= threshold
        color = "green" if passed else "red"
        img_path = gallery_paths[i] if gallery_paths is not None else None
        paste_thumb(img_path if img_path is not None else "", x, border_color=color)
        draw.text((x, pad + thumb_size + 5), f"#{rank} sim={s:.3f}", font=font_bold, fill=color)
        label_txt = os.path.basename(img_path) if img_path is not None else f"label={gallery_labels[i]}"
        draw.text((x, pad + thumb_size + 22), label_txt[:22], font=font, fill="black")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)
    return save_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True, help="path ของภาพ query")
    parser.add_argument("--fold", type=int, default=None,
                         help="fold ของ gallery index ที่จะใช้ (ต้องตรงกับ fold ที่ใช้ตอน build_index.py) "
                              "ถ้าไม่ระบุ ใช้ active_fold จาก config")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None,
                         help="ถ้าไม่ระบุ ใช้ค่าจาก config eval.fixed_threshold")
    parser.add_argument("--warmup", type=int, default=5, help="จำนวนรอบ warmup ก่อนวัดเวลาจริง")
    parser.add_argument("--repeat", type=int, default=20, help="จำนวนรอบที่วัดเวลาเพื่อหา mean/percentile")
    parser.add_argument("--no_latency", action="store_true", help="ปิดการวัด latency (รันครั้งเดียว เร็วกว่า)")
    parser.add_argument("--save_result_image", type=str, default=None,
                         help="path ที่จะเซฟภาพผลลัพธ์แบบเห็นจริง (query + top-K) "
                              "ถ้าไม่ระบุ จะเซฟอัตโนมัติที่ outputs/inference_results/result_<basename>.png")
    
    # === เพิ่มรับค่า index_type ตรงนี้ ===
    parser.add_argument("--index_type", type=str, default=None, 
                         help="override faiss.index_type ใน config")
    
    args = parser.parse_args()

    cfg = load_config(args.config)
    
    # === เพิ่มอัปเดต config จาก argument ตรงนี้ ===
    if args.index_type is not None:
        cfg.faiss.index_type = args.index_type
        
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    threshold = args.threshold if args.threshold is not None else cfg.eval.fixed_threshold
    fold = args.fold if args.fold is not None else cfg.train.active_fold

    # --- 1. input image -> Encoder ---
    model = load_model(cfg, args.checkpoint, device)

    if args.no_latency:
        transform_only_emb, _ = encode_image(model, args.image, cfg, device, warmup=0, repeat=1)
        query_emb, latency_report = transform_only_emb, None
    else:
        query_emb, latency_report = encode_image(
            model, args.image, cfg, device, warmup=args.warmup, repeat=args.repeat
        )

    # --- 2. cosine sim กับ FAISS (วัด latency ของ search ด้วย) ---
    index, gallery_labels, gallery_paths = load_index(cfg, fold)
    if gallery_paths is None:
        print("[WARN] ไม่พบไฟล์ gallery_paths.npy (index นี้สร้างก่อนอัปเดตฟีเจอร์นี้) "
              "-> จะโชว์แค่ label ตัวเลข ไม่มี path จริง กรุณารัน build_index.py ใหม่เพื่อได้ path ด้วย")

    _sync(device)
    t0 = time.perf_counter()
    sims, idxs = search(index, query_emb, top_k=args.top_k)
    faiss_search_ms = (time.perf_counter() - t0) * 1000

    # --- 3a. threshold branch ---
    filtered = threshold_filter(sims, idxs, threshold)
    kept_idxs, kept_sims = filtered[0]

    # --- 3b. top-K ranking branch ---
    ranked_idxs = idxs[0]
    ranked_sims = sims[0]

    def describe(i):
        label = gallery_labels[i]
        path = gallery_paths[i] if gallery_paths is not None else None
        return f"path={path}  (label={label})" if path is not None else f"label={label}"

    # --- 4. Result (path จริงแทน label ตัวเลข) ---
    print(f"\nQuery image: {args.image}")
    print(f"Threshold ที่ใช้: {threshold:.4f}\n")

    print(f"[Top-{args.top_k} Ranking]")
    for rank, (i, s) in enumerate(zip(ranked_idxs, ranked_sims), start=1):
        print(f"  #{rank}  {describe(i)}  similarity={s:.4f}")

    print(f"\n[Threshold Filtered] (similarity >= {threshold:.4f})")
    if len(kept_idxs) == 0:
        print("  ไม่พบผลลัพธ์ที่ผ่าน threshold")
    else:
        for i, s in zip(kept_idxs, kept_sims):
            print(f"  {describe(i)}  similarity={s:.4f}")

    print(f"\n[FAISS Search Latency] : {faiss_search_ms:.3f} ms (top_k={args.top_k}, "
          f"gallery_size={index.ntotal})")

    if latency_report is not None:
        print_latency_report(latency_report, device)
        print(f"  End-to-end (preprocess+encoder+faiss) mean : "
              f"{latency_report['total_ms'] + faiss_search_ms:.2f} ms")
    else:
        print("  [INFO] รันแบบ --no_latency ไม่มีการวัด encoder latency แบบละเอียด")

    # --- 5. เซฟภาพผลลัพธ์แบบเห็นจริง (query + top-K พร้อมกรอบสี เขียว=ผ่าน threshold, แดง=ไม่ผ่าน) ---
    if gallery_paths is not None:
        if args.save_result_image:
            save_path = args.save_result_image
        else:
            base = os.path.splitext(os.path.basename(args.image))[0]
            save_path = os.path.join(cfg.eval.results_dir, "..", "inference_results", f"result_{base}.png")
            save_path = os.path.normpath(save_path)
        out_path = build_result_image(
            args.image, ranked_idxs, ranked_sims, gallery_paths, gallery_labels, threshold, save_path
        )
        print(f"\n[INFO] บันทึกภาพผลลัพธ์ (query + top-{args.top_k}) -> {out_path}")
    else:
        print("\n[INFO] ข้ามการเซฟภาพผลลัพธ์ เพราะไม่มี path จริง (rebuild index ก่อน)")


if __name__ == "__main__":
    main()