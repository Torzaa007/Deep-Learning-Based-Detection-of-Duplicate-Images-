"""
รันเทรน: python scripts/train.py [--config configs/config.yaml]
เปลี่ยน loss / fold / hyperparameter ทั้งหมดผ่าน configs/config.yaml เท่านั้น

รันทีละ fold (ค่า default): ใช้ cfg.train.active_fold จาก config (หรือ --fold บังคับ)
รันทั้ง 4 fold รวดเดียว: ตั้ง train.fold_mode: "all" ใน config.yaml หรือใส่ --fold_mode all ตอนรัน
    python scripts/train.py --fold_mode all
"""
import sys
import os
import argparse

sys.path.append(os.getcwd())

from src.config import load_config
from src.engine.trainer import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--fold", type=int, default=None,
                         help="ระบุ fold เดียวที่จะเทรน (ใช้ได้เฉพาะตอน fold_mode=single) "
                              "ถ้าไม่ระบุ ใช้ active_fold จาก config")
    parser.add_argument("--fold_mode", type=str, default=None, choices=["single", "all"],
                         help="single = เทรนแค่ 1 fold, all = วนเทรนทุก fold (1..data.num_folds) ต่อกันในรันเดียว "
                              "ถ้าไม่ระบุ จะใช้ค่าจาก config train.fold_mode")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fold_mode = args.fold_mode if args.fold_mode is not None else cfg.train.fold_mode

    if fold_mode == "all":
        folds = list(range(1, cfg.data.num_folds + 1))
        print(f"[INFO] fold_mode=all -> วนเทรนทุก fold: {folds}")
        for fold in folds:
            print(f"\n{'=' * 60}\n[TRAIN] FOLD {fold}/{folds[-1]}\n{'=' * 60}")
            cfg.train.active_fold = fold
            train(cfg)
    else:
        fold = args.fold if args.fold is not None else cfg.train.active_fold
        cfg.train.active_fold = fold
        print(f"[INFO] fold_mode=single -> เทรนเฉพาะ fold {fold}")
        train(cfg)


if __name__ == "__main__":
    main()
