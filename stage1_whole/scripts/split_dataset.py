import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.transforms import functional as TF
from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from tqdm import tqdm
import random
import json
import time
import os
import re

# ========================================
# Augmentation Detection
# ========================================

AUGMENTATION_KEYWORDS = ['_blur_', '_crop_', '_rotate_', '_original']

def is_augmented(filename: str) -> bool:
    if '_original' in filename.lower():
        return False
    return any(keyword in filename.lower() for keyword in
                ['_blur_', '_crop_', '_rotate_', '_hue_', '_sat_'])

def get_base_name(filename: str) -> str:
    name_without_ext = Path(filename).stem
    match = re.search(r'(.+?)\((\d+)\)(_blur_|_crop_|_rotate_|_hue_|_sat_|_original)', name_without_ext)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    match = re.search(r'(.+?)(_blur_|_crop_|_rotate_|_hue_|_sat_|_original)', name_without_ext)
    if match:
        return f"{match.group(1)}_default"
    return name_without_ext

# ========================================
# Helper Functions
# ========================================

def get_fold_paths(data_root: str, num_folds: int = 4) -> List[Path]:
    data_root = Path(data_root)
    fold_paths = []
    for i in range(1, num_folds + 1):
        fold_path = data_root / f'Fold_{i}'
        if fold_path.exists():
            fold_paths.append(fold_path)
        else:
            print(f"⚠️  Warning: {fold_path} does not exist")
    if not fold_paths:
        raise ValueError(f"No fold directories found in {data_root}")
    print(f"✓ Found {len(fold_paths)} folds: {[f.name for f in fold_paths]}")
    return fold_paths


def get_train_val_test_folds(
    fold_paths: List[Path],
    val_fold_idx: int,
    test_fold_idx: int
) -> Tuple[List[Path], Path, Path]:
    """
    แบ่ง folds เป็น train / val / test
    - val_fold_idx  : index ของ fold ที่ใช้เป็น validation
    - test_fold_idx : index ของ fold ที่ใช้เป็น test
    """
    n = len(fold_paths)
    if val_fold_idx == test_fold_idx:
        raise ValueError("val_fold_idx และ test_fold_idx ต้องไม่ซ้ำกัน")
    if not (0 <= val_fold_idx < n) or not (0 <= test_fold_idx < n):
        raise ValueError(f"fold index ต้องอยู่ระหว่าง 0 ถึง {n-1}")

    val_fold  = fold_paths[val_fold_idx]
    test_fold = fold_paths[test_fold_idx]
    train_folds = [
        f for i, f in enumerate(fold_paths)
        if i != val_fold_idx and i != test_fold_idx
    ]

    print(f"  Train folds : {[f.name for f in train_folds]}")
    print(f"  Val fold    : {val_fold.name}")
    print(f"  Test fold   : {test_fold.name}")
    return train_folds, val_fold, test_fold


def collect_images_by_folder(fold_paths: List[Path]) -> Dict[str, Dict[str, List[Path]]]:
    folders_data = {}
    for fold_path in fold_paths:
        for root, dirs, files in os.walk(fold_path):
            # กันโฟลเดอร์ขยะ (.ipynb_checkpoints, .git ฯลฯ) ไม่ให้ os.walk เดินเข้าไปเก็บภาพ
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            root_path = Path(root)
            if root_path.name.startswith('.'):
                continue
            original, augmented = [], []
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                    full_path = root_path / file
                    if is_augmented(file):
                        augmented.append(full_path)
                    else:
                        original.append(full_path)
            if original or augmented:
                folders_data[str(root_path)] = {
                    'original': original,
                    'augmented': augmented
                }
    return folders_data

# ========================================
# Collect Train / Val / Test (K-Fold style)
# ========================================

def collect_train_val_test_kfold(
    data_root: str,
    fold_idx: int,
    num_folds: int = 4
):
    """
    fold_idx กำหนด val fold
    test fold = (fold_idx + 1) % num_folds  (วนแบบ round-robin)
    train folds = folds ที่เหลือ
    """
    print(f"\n{'='*70}")
    print(f"[ROUND {fold_idx+1}/{num_folds}] Collecting train / val / test")
    print(f"{'='*70}")

    fold_paths = get_fold_paths(data_root, num_folds)
    val_fold_idx  = fold_idx
    test_fold_idx = (fold_idx + 1) % num_folds

    train_folds, val_fold, test_fold = get_train_val_test_folds(
        fold_paths, val_fold_idx, test_fold_idx
    )

    def summarize(label, folders):
        n_orig = sum(len(fd['original'])  for fd in folders.values())
        n_aug  = sum(len(fd['augmented']) for fd in folders.values())
        print(f"  [{label}] {len(folders)} folders | {n_orig} original | {n_aug} augmented")

    print()
    train_folders = collect_images_by_folder(train_folds)
    summarize("TRAIN", train_folders)

    val_folders = collect_images_by_folder([val_fold])
    summarize("VAL  ", val_folders)

    test_folders = collect_images_by_folder([test_fold])
    summarize("TEST ", test_folders)

    return train_folders, val_folders, test_folders

# ========================================
# CONTRASTIVE: Near-Duplicate Pairs
# ========================================

def create_near_duplicate_pairs(
    data_root: str,
    folders_data: Dict[str, Dict[str, List[Path]]],
    split: str,
    num_pairs: int = 10000,
    positive_ratio: float = 0.4,
    hard_negative_ratio: float = 0.6,
    identical_ratio: float = 0.1,
    output_dir: Path = None
):
    """
    Identical  (10%): Original ↔ Original (same image)
    Positive   (30%): Original ↔ Augmented (same base)
    Hard Neg   (36%): Same folder, different base
    Easy Neg   (24%): Different folders
    """
    print(f"\n{'='*70}")
    print(f"Creating Near-Duplicate Pairs [{split.upper()}]")
    print(f"{'='*70}")

    total_originals = sum(len(fd['original']) for fd in folders_data.values())
    total_augmented = sum(len(fd['augmented']) for fd in folders_data.values())
    print(f"  📊 {len(folders_data)} folders | {total_originals} orig | {total_augmented} aug")

    # --- Identical ---
    identical_pairs = []
    for folder_path, fd in folders_data.items():
        for orig in fd['original']:
            identical_pairs.append({
                'img1': str(orig), 'img2': str(orig),
                'label': 1, 'type': 'identical', 'folder': folder_path
            })

    # --- Positive ---
    positive_pairs = []
    shown = 0
    for folder_path, fd in folders_data.items():
        for orig in fd['original']:
            orig_base = get_base_name(orig.name)
            matching  = [a for a in fd['augmented'] if get_base_name(a.name) == orig_base]
            if shown < 2 and matching:
                print(f"  ✓ {orig.name} ({orig_base}) → {len(matching)} matches")
                shown += 1
            for aug in matching:
                positive_pairs.append({
                    'img1': str(orig), 'img2': str(aug),
                    'label': 1, 'type': 'positive_near_duplicate', 'folder': folder_path
                })

    if not positive_pairs:
        print("  ❌ ERROR: No positive pairs!")
        return pd.DataFrame()

    real_positive_ratio  = positive_ratio - identical_ratio
    num_neg_needed       = int(len(positive_pairs) * ((1 - positive_ratio) / real_positive_ratio))
    num_hard_neg         = int(num_neg_needed * hard_negative_ratio)
    num_easy_neg         = num_neg_needed - num_hard_neg

    # --- Hard Negative ---
    hard_negative_pairs = []
    for folder_path, fd in folders_data.items():
        originals = fd['original']
        if len(originals) < 2:
            continue
        quota = int(num_hard_neg * len(originals) / total_originals)
        for _ in range(quota):
            img1, img2 = random.sample(originals, 2)
            if get_base_name(img1.name) != get_base_name(img2.name):
                hard_negative_pairs.append({
                    'img1': str(img1), 'img2': str(img2),
                    'label': 0, 'type': 'hard_negative_same_folder', 'folder': folder_path
                })

    # --- Easy Negative ---
    easy_negative_pairs = []
    all_with_folder = [
        {'path': orig, 'folder': fp}
        for fp, fd in folders_data.items()
        for orig in fd['original']
    ]
    if len(all_with_folder) >= 2:
        for _ in tqdm(range(num_easy_neg), desc=f"  Easy-neg ({split})"):
            for _ in range(100):
                a, b = random.sample(all_with_folder, 2)
                if a['folder'] != b['folder']:
                    easy_negative_pairs.append({
                        'img1': str(a['path']), 'img2': str(b['path']),
                        'label': 0, 'type': 'easy_negative_cross_folder', 'folder': 'cross_folder'
                    })
                    break

    # --- Sample identical ตามสัดส่วน ---
    num_identical_sample = int(len(positive_pairs) * (identical_ratio / real_positive_ratio))
    identical_sample = (
        random.sample(identical_pairs, num_identical_sample)
        if len(identical_pairs) > num_identical_sample
        else identical_pairs
    )

    all_pairs = identical_sample + positive_pairs + hard_negative_pairs + easy_negative_pairs
    random.shuffle(all_pairs)

    df = pd.DataFrame(all_pairs)
    if df.empty:
        return df

    df['pair_id'] = range(1, len(df) + 1)
    df = df[['pair_id', 'img1', 'img2', 'label', 'type', 'folder']]

    if output_dir:
        csv_file = Path(output_dir) / f'{split}_pairs.csv'
        df.to_csv(csv_file, index=False)
        print(f"  💾 Saved: {csv_file}  ({csv_file.stat().st_size/1024:.1f} KB)")

    n_id   = len(df[df['type'] == 'identical'])
    n_pos  = len(df[df['label'] == 1]) - n_id
    n_hard = len(df[df['type'] == 'hard_negative_same_folder'])
    n_easy = len(df[df['type'] == 'easy_negative_cross_folder'])
    n_tot  = len(df)
    print(f"\n  Summary [{split}]: {n_tot} pairs")
    print(f"    Identical    : {n_id}   ({n_id/n_tot*100:.1f}%)")
    print(f"    Positive     : {n_pos}  ({n_pos/n_tot*100:.1f}%)")
    print(f"    Hard Negative: {n_hard} ({n_hard/n_tot*100:.1f}%)")
    print(f"    Easy Negative: {n_easy} ({n_easy/n_tot*100:.1f}%)")

    return df

# ========================================
# TRIPLET
# ========================================

def create_near_duplicate_triplets(
    data_root: str,
    folders_data: Dict[str, Dict[str, List[Path]]],
    split: str,
    num_triplets: int = 10000,
    output_dir: Path = None
):
    print(f"\n{'='*70}")
    print(f"Creating Triplets [{split.upper()}]")
    print(f"{'='*70}")

    all_folders = list(folders_data.keys())

    triplets_data = []
    for _ in tqdm(range(num_triplets), desc=f"  Triplets ({split})"):
        folder_path = random.choice(all_folders)
        fd = folders_data[folder_path]
        originals, augmented = fd['original'], fd['augmented']

        if not originals:
            continue

        anchor      = random.choice(originals)
        anchor_base = get_base_name(anchor.name)

        # positive = รูปที่ "ชื่อเดียวกับ anchor แต่ augment" หรือ "ซ้ำ (1)/(2)/(3) เป็นรูปเดียวกันคนละใบ"
        # -> รวม augmented ของ anchor + original อื่นในโฟลเดอร์เดียวกัน (ไม่ใช่ anchor เอง) เป็น pool เดียว
        matching_augmented = [a for a in augmented if get_base_name(a.name) == anchor_base]
        other_originals    = [o for o in originals if o.name != anchor.name]
        positive_pool = matching_augmented + other_originals

        if not positive_pool:
            # ไม่มีตัวเลือกอื่นเลยในโฟลเดอร์นี้ -> ข้าม triplet นี้ไปเลย (กัน anchor == positive)
            continue
        positive = random.choice(positive_pool)

        # negative = รูปใดๆ ก็ได้ที่ไม่ใช่ anchor (ไม่จำกัดว่าต้องมาจากโฟลเดอร์เดียวกันหรือคนละโฟลเดอร์)
        if len(all_folders) > 1:
            neg_folder = random.choice(all_folders)
        else:
            neg_folder = folder_path
        neg_candidates = folders_data[neg_folder]['original'] + folders_data[neg_folder]['augmented']
        neg_candidates = [n for n in neg_candidates if n.name != anchor.name]
        if not neg_candidates:
            continue
        negative = random.choice(neg_candidates)

        triplets_data.append({
            'anchor': str(anchor), 'positive': str(positive), 'negative': str(negative)
        })

    df = pd.DataFrame(triplets_data).sample(frac=1).reset_index(drop=True)

    if output_dir:
        csv_file = Path(output_dir) / f'{split}_triplets.csv'
        df.to_csv(csv_file, index=False)
        print(f"  💾 Saved: {csv_file}  ({csv_file.stat().st_size/1024:.1f} KB)")

    n_hard = len(df[df['type'] == 'hard'])
    n_easy = len(df[df['type'] == 'easy'])
    print(f"  Summary [{split}]: {len(df)} triplets | hard={n_hard} | easy={n_easy}")
    return df

# ========================================
# Select Mode
# ========================================

VALID_MODES = ['contrastive', 'triplet', 'both']

def select_mode(mode: Optional[str] = None) -> str:
    if mode and mode.lower() in VALID_MODES:
        print(f"\n✓ Mode: [{mode.upper()}]")
        return mode.lower()

    print("\n" + "="*70)
    print("  SELECT MODE")
    print("="*70)
    print("  [1] contrastive  — Pairs   (img1, img2, label)")
    print("  [2] triplet      — Triplets(anchor, positive, negative)")
    print("  [3] both         — ทั้งสองโหมด")
    print("="*70)

    while True:
        raw = input("  เลือก (1/2/3 หรือชื่อ): ").strip().lower()
        chosen = {'1': 'contrastive', '2': 'triplet', '3': 'both'}.get(raw, raw)
        if chosen in VALID_MODES:
            print(f"\n  ✓ Mode: [{chosen.upper()}]")
            return chosen
        print(f"  ❌ ไม่รู้จัก '{raw}'")

# ========================================
# Single Round (train/val/test)
# ========================================

def run_single_round_preprocessing(
    data_root, output_dir, fold_idx, num_folds, mode,
    num_train, num_val, num_test
):
    train_folders, val_folders, test_folders = collect_train_val_test_kfold(
        data_root, fold_idx, num_folds
    )

    results = {}

    if mode in ('contrastive', 'both'):
        train_df = create_near_duplicate_pairs(
            data_root, train_folders, 'train', num_train,
            positive_ratio=0.4, hard_negative_ratio=0.6,
            identical_ratio=0.1, output_dir=output_dir
        )
        val_df = create_near_duplicate_pairs(
            data_root, val_folders, 'val', num_val,
            positive_ratio=0.4, hard_negative_ratio=0.6,
            identical_ratio=0.1, output_dir=output_dir
        )
        test_df = create_near_duplicate_pairs(
            data_root, test_folders, 'test', num_test,
            positive_ratio=0.4, hard_negative_ratio=0.6,
            identical_ratio=0.1, output_dir=output_dir
        )
        results['contrastive'] = {
            'train': len(train_df),
            'val':   len(val_df),
            'test':  len(test_df)
        }

    if mode in ('triplet', 'both'):
        train_df = create_near_duplicate_triplets(
            data_root, train_folders, 'train', num_train,
            output_dir=output_dir
        )
        val_df = create_near_duplicate_triplets(
            data_root, val_folders, 'val', num_val,
            output_dir=output_dir
        )
        test_df = create_near_duplicate_triplets(
            data_root, test_folders, 'test', num_test,
            output_dir=output_dir
        )
        results['triplet'] = {
            'train': len(train_df),
            'val':   len(val_df),
            'test':  len(test_df)
        }

    return {'fold': fold_idx + 1, **results}

# ========================================
# All Rounds
# ========================================

def run_all_rounds_preprocessing(
    data_root, base_output_dir, num_folds, mode,
    num_train, num_val, num_test
):
    start_time = time.time()
    mode_dir = Path(base_output_dir) / mode
    mode_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*70)
    print(f"TRAIN/VAL/TEST K-FOLD PREPROCESSING — MODE: {mode.upper()}")
    print("="*70)
    print(f"  Data       : {data_root}")
    print(f"  Output     : {mode_dir}")
    print(f"  Folds      : {num_folds}")
    print(f"  Samples    : train={num_train} | val={num_val} | test={num_test}")
    print("="*70)

    results = []
    for fold_idx in range(num_folds):
        print(f"\n\n{'#'*70}")
        print(f"# ROUND {fold_idx+1}/{num_folds}  "
              f"(val=Fold_{fold_idx+1}, test=Fold_{(fold_idx+1)%num_folds+1})")
        print(f"{'#'*70}")

        fold_dir = mode_dir / f'fold{fold_idx+1}'
        fold_dir.mkdir(parents=True, exist_ok=True)

        try:
            result = run_single_round_preprocessing(
                data_root, fold_dir, fold_idx, num_folds, mode,
                num_train, num_val, num_test
            )
            results.append(result)
        except Exception as e:
            print(f"\n✗ ERROR: {e}")
            import traceback; traceback.print_exc()
            results.append({'fold': fold_idx+1, 'error': str(e)})

    elapsed = time.time() - start_time

    print("\n\n" + "="*70)
    print(f"✓ COMPLETE — {mode.upper()} ({elapsed/60:.1f} min)")
    print("="*70)

    sub_modes = ['contrastive', 'triplet'] if mode == 'both' else [mode]
    for sm in sub_modes:
        print(f"\n  [{sm.upper()}]")
        print(f"  {'Round':<8} {'Train':<12} {'Val':<12} {'Test':<12}")
        print("  " + "-"*44)
        for r in results:
            if 'error' in r:
                print(f"  {r['fold']:<8} ERROR")
            elif sm in r:
                d = r[sm]
                print(f"  {r['fold']:<8} {d['train']:<12} {d['val']:<12} {d['test']:<12}")

    summary = {'mode': mode, 'results': results, 'elapsed_min': round(elapsed/60, 2)}
    summary_path = mode_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n  💾 Summary → {summary_path}")
    return results


def print_output_structure(base_output_dir: str, mode: str, num_folds: int = 4):
    print(f"\n{'='*70}")
    print("📁 Output Structure")
    print("="*70)
    modes_to_show = ['contrastive', 'triplet'] if mode == 'both' else [mode]
    for m in modes_to_show:
        ext = 'pairs' if m == 'contrastive' else 'triplets'
        print(f"{base_output_dir}/{m}/")
        for n in range(1, num_folds+1):
            print(f"  ├── fold{n}/")
            print(f"  │     ├── train_{ext}.csv")
            print(f"  │     ├── val_{ext}.csv")
            print(f"  │     └── test_{ext}.csv")
        print(f"  └── summary.json")

# ========================================
# Main
# ========================================

if __name__ == '__main__':
    NUM_FOLDS          = 4
    NUM_TRAIN_SAMPLES  = 10000
    NUM_VAL_SAMPLES    = 1000
    NUM_TEST_SAMPLES   = 1000   # ← เพิ่มมาใหม่

    PRESET_MODE = 'both'

    MODELS = [
        {"name": "ResNet-50",      "data_root": "Process/8_Models/ResNet-50/readydata",      "output_dir": "Process/8_Models/ResNet-50/readydata_preprocessed"},
        {"name": "EfficientNetB0", "data_root": "Process/8_Models/EfficientNetB0/readydata", "output_dir": "Process/8_Models/EfficientNetB0/readydata_preprocessed"},
        {"name": "MobileNetV2",    "data_root": "Process/8_Models/MobileNetV2/readydata",    "output_dir": "Process/8_Models/MobileNetV2/readydata_preprocessed"},
        {"name": "VGG-16",         "data_root": "Process/8_Models/VGG-16/readydata",         "output_dir": "Process/8_Models/VGG-16/readydata_preprocessed"},
        {"name": "ViT-B16",        "data_root": "Process/8_Models/ViT-B16/readydata",        "output_dir": "Process/8_Models/ViT-B16/readydata_preprocessed"},
        {"name": "Swin-B",         "data_root": "Process/8_Models/Swin-B/readydata",         "output_dir": "Process/8_Models/Swin-B/readydata_preprocessed"},
        {"name": "DeiT-B",         "data_root": "Process/8_Models/DeiT-B/readydata",         "output_dir": "Process/8_Models/DeiT-B/readydata_preprocessed"},
        {"name": "BEiT-Base",      "data_root": "Process/8_Models/BEiT-Base/readydata",      "output_dir": "Process/8_Models/BEiT-Base/readydata_preprocessed"},
    ]

    chosen_mode = select_mode(PRESET_MODE)

    print("\n" + "#"*70)
    print(f"# MULTI-MODEL PREPROCESSING ({chosen_mode.upper()}) — {len(MODELS)} models")
    print("#"*70)

    overall_summary = []

    for i, cfg in enumerate(MODELS, 1):
        name, data_root, output_dir = cfg["name"], cfg["data_root"], cfg["output_dir"]

        print(f"\n{'='*70}")
        print(f"[{i}/{len(MODELS)}] {name}")
        print(f"  data_root : {data_root}")
        print(f"  output    : {output_dir}")
        print("="*70)

        if not Path(data_root).exists():
            print(f"  ✗ ไม่พบ {data_root} → SKIP")
            overall_summary.append((name, "SKIPPED"))
            continue

        try:
            run_all_rounds_preprocessing(
                data_root       = data_root,
                base_output_dir = output_dir,
                num_folds       = NUM_FOLDS,
                mode            = chosen_mode,
                num_train       = NUM_TRAIN_SAMPLES,
                num_val         = NUM_VAL_SAMPLES,
                num_test        = NUM_TEST_SAMPLES,   # ← ใหม่
            )
            print_output_structure(output_dir, chosen_mode, NUM_FOLDS)
            overall_summary.append((name, "DONE"))
        except Exception as e:
            import traceback; traceback.print_exc()
            overall_summary.append((name, f"ERROR: {e}"))

    print("\n" + "#"*70)
    print("# ALL MODELS SUMMARY")
    print("#"*70)
    for name, status in overall_summary:
        print(f"  {name:<15} → {status}")
    print("#"*70)

    print("\n" + "="*70)
    print("✅ COMPLETE!")
    print("="*70)
    print("Next steps:")
    print("  1. ตรวจสอบ train/val/test CSV ใน readydata_preprocessed/")
    print("  2. สร้าง DataLoader ที่อ่าน CSV เหล่านี้")
    print("  3. Build Encoder / Model")
    print("  4. เทรน → ประเมินด้วย test set ที่ไม่เคยเห็นระหว่าง tuning")
    print("="*70)
