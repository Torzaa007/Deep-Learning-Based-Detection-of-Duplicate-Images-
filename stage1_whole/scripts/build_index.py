"""
สร้าง FAISS gallery index จาก embedding ของ training set (หรือ gallery set ที่กำหนด)
python scripts/build_index.py --checkpoint outputs/checkpoints/best_resnet50_fold0_triplet.pt
"""
import sys
import os
import argparse
import torch
from torch.utils.data import DataLoader

sys.path.append(os.getcwd())

from src.config import load_config
from src.data.dataset import FoldImageDataset  # noqa: kept for fallback readability
from src.data.csv_dataset import build_eval_dataset
from src.models.encoder import build_encoder
from src.engine.trainer import extract_embeddings
from src.engine.faiss_index import build_faiss_index, save_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--gallery_split", type=str, default="train")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fold = args.fold if args.fold is not None else cfg.train.active_fold
    cfg.train.active_fold = fold   # ให้ build_eval_dataset ใช้ fold ที่ระบุถูกต้อง
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_encoder(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ds = build_eval_dataset(cfg, split=args.gallery_split)
    loader = DataLoader(ds, batch_size=cfg.eval.batch_size, shuffle=False,
                         num_workers=cfg.data.num_workers)

    print(f"[INFO] สกัด gallery embedding จาก {len(ds)} ภาพ...")
    emb, labels, paths = extract_embeddings(model, loader, device, return_paths=True)

    index = build_faiss_index(emb, cfg)
    save_index(index, labels, cfg, fold, paths=paths)
    print(f"[INFO] สร้าง index สำเร็จ: {index.ntotal} vectors, dim={emb.shape[1]}")


if __name__ == "__main__":
    main()
