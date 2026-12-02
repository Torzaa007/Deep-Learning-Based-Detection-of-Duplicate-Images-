import os
from pathlib import Path
from PIL import Image, ImageFilter
from torchvision.transforms import functional as TF
from tqdm import tqdm
import shutil
from typing import Dict, Callable, List
import multiprocessing as mp
from functools import partial

# ========================================
# Augmentation Functions (แก้แล้ว - ไม่ใช้ lambda)
# ========================================

def crop_5pct(img):
    """Crop 5% จากขอบทั้ง 4 ด้าน"""
    w, h = img.size
    left = int(w * 0.05)
    top = int(h * 0.05)
    right = w - int(w * 0.05)
    bottom = h - int(h * 0.05)
    return img.crop((left, top, right, bottom))


def crop_10pct(img):
    """Crop 10% จากขอบทั้ง 4 ด้าน"""
    w, h = img.size
    left = int(w * 0.10)
    top = int(h * 0.10)
    right = w - int(w * 0.10)
    bottom = h - int(h * 0.10)
    return img.crop((left, top, right, bottom))


def rotate_5deg(img):
    """Rotate 5 องศา"""
    return img.rotate(5, expand=True, resample=Image.BICUBIC)


def rotate_10deg(img):
    """Rotate 10 องศา"""
    return img.rotate(10, expand=True, resample=Image.BICUBIC)


def blur_1(img):
    """Gaussian blur radius=1.0"""
    return img.filter(ImageFilter.GaussianBlur(radius=1.0))


def hue_shift_pos(img):
    """Hue +30°"""
    import numpy as np
    img_hsv = np.array(img.convert('HSV'))
    img_hsv[:, :, 0] = (img_hsv[:, :, 0].astype(int) + 30) % 256
    return Image.fromarray(img_hsv, 'HSV').convert('RGB')

def hue_shift_neg(img):
    """Hue -30°"""
    import numpy as np
    img_hsv = np.array(img.convert('HSV'))
    img_hsv[:, :, 0] = (img_hsv[:, :, 0].astype(int) - 30) % 256
    return Image.fromarray(img_hsv, 'HSV').convert('RGB')

def sat_low(img):
    """Saturation -40%"""
    from PIL import ImageEnhance
    return ImageEnhance.Color(img).enhance(0.6)

def sat_high(img):
    """Saturation +40%"""
    from PIL import ImageEnhance
    return ImageEnhance.Color(img).enhance(1.4)


transform_functions_pil = {
    # เดิม (ตามเปเปอร์)
    "crop_5pct":    crop_5pct,
    "crop_10pct":   crop_10pct,
    "rotate_5deg":  rotate_5deg,
    "rotate_10deg": rotate_10deg,
    "blur_1":       blur_1,
    
    # ✅ เพิ่มใหม่
    "hue_p30":  hue_shift_pos,
    "hue_m30":  hue_shift_neg,
    "sat_low":  sat_low,
    "sat_high": sat_high,
}

def resize_and_zero_pad_to_224(img_pil):
    """
    Resize ภาพโดยรักษาอัตราส่วน แล้วเติม zero-padding (สีดำ) ให้ได้ขนาด 224×224 พอดี
    """
    w, h = img_pil.size
    
    # Resize ให้ด้านยาวที่สุด = 224
    ratio = 224.0 / max(w, h)
    new_w = int(w * ratio)
    new_h = int(h * ratio)
    
    resized = img_pil.resize((new_w, new_h), Image.BICUBIC)
    
    # คำนวณ padding เพื่อให้ครบ 224×224
    delta_w = 224 - new_w
    delta_h = 224 - new_h
    padding_left   = delta_w // 2
    padding_top    = delta_h // 2
    padding_right  = delta_w - padding_left
    padding_bottom = delta_h - padding_top
    
    # เติมสีดำ (0,0,0)
    padded = TF.pad(
        resized,
        padding=(padding_left, padding_top, padding_right, padding_bottom),
        fill=0,
        padding_mode='constant'
    )
    
    return padded


# ========================================
# Image Processing Functions
# ========================================

def collect_all_images(root_dir: Path) -> List[Path]:
    """รวบรวมรูปภาพทั้งหมดแบบ recursive"""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', 
                       '*.JPG', '*.JPEG', '*.PNG', '*.BMP', '*.TIFF']
    
    images = []
    for ext in image_extensions:
        images.extend(root_dir.rglob(ext))
    
    return sorted(images)


def process_single_image(
    img_path: Path,
    source_root: Path,
    output_root: Path,
    transform_names: List[str],  # เปลี่ยนจาก dict เป็น list of names
    save_original: bool = True
) -> Dict:
    """
    ประมวลผลรูปภาพเดียว: augment และบันทึก
    
    Args:
        img_path: Path ของรูปต้นฉบับ
        source_root: Root directory ของ source
        output_root: Root directory ของ output
        transform_names: List ของชื่อ augmentation functions
        save_original: บันทึกรูปต้นฉบับ (resize+pad) หรือไม่
        
    Returns:
        Dictionary ของผลลัพธ์
    """
    try:
        # Load image
        img = Image.open(img_path).convert('RGB')
        
        # หา relative path เพื่อรักษาโครงสร้าง folder
        rel_path = img_path.relative_to(source_root)
        
        # สร้าง output directory
        output_dir = output_root / rel_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # เตรียมชื่อไฟล์
        base_name = img_path.stem
        ext = '.png'  # บันทึกเป็น PNG เพื่อ lossless
        
        saved_files = []
        
        # 1. Save original (resize + pad only)
        if save_original:
            original_processed = resize_and_zero_pad_to_224(img)
            original_path = output_dir / f"{base_name}_original{ext}"
            original_processed.save(original_path, 'PNG')
            saved_files.append(('original', original_path))
        
        # 2. Apply augmentations
        for aug_name in transform_names:
            try:
                # Get augmentation function
                aug_func = transform_functions_pil[aug_name]
                
                # Apply augmentation
                augmented = aug_func(img)
                
                # Resize and pad
                augmented_processed = resize_and_zero_pad_to_224(augmented)
                
                # Save
                aug_path = output_dir / f"{base_name}_{aug_name}{ext}"
                augmented_processed.save(aug_path, 'PNG')
                saved_files.append((aug_name, aug_path))
                
            except Exception as e:
                print(f"  ⚠️  Error in {aug_name} for {img_path.name}: {e}")
        
        return {
            'status': 'success',
            'original': str(img_path),
            'saved_files': saved_files,
            'count': len(saved_files)
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'original': str(img_path),
            'error': str(e)
        }


def process_batch(
    img_paths: List[Path],
    source_root: Path,
    output_root: Path,
    transform_names: List[str],
    save_original: bool = True
) -> List[Dict]:
    """ประมวลผล batch ของรูปภาพ"""
    results = []
    for img_path in img_paths:
        result = process_single_image(
            img_path, source_root, output_root, transform_names, save_original
        )
        results.append(result)
    return results


# ========================================
# Main Augmentation Pipeline
# ========================================

def augment_dataset(
    source_dir: str,
    output_dir: str = 'readydata',
    transforms: Dict[str, Callable] = None,
    save_original: bool = True,
    num_workers: int = 4,
    dry_run: bool = False,
    auto_overwrite: bool = False
):
    """
    Augment ทั้ง dataset และบันทึกเป็น folder ใหม่
    
    Args:
        source_dir: Source directory (e.g., './Process/pHash_ViT_V3/Preprocess')
        output_dir: Output directory name (default: 'readydata')
        transforms: Dictionary ของ augmentation functions
        save_original: บันทึกรูปต้นฉบับ (resize+pad) หรือไม่
        num_workers: จำนวน parallel workers
        dry_run: ถ้า True จะแสดงแผนแต่ไม่ทำจริง
    """
    
    if transforms is None:
        transforms = transform_functions_pil
    
    # แปลง dict เป็น list of names เพื่อส่งไปยัง worker
    transform_names = list(transforms.keys())
    
    source_root = Path(source_dir)
    output_root = Path(output_dir)
    
    print("\n" + "="*70)
    print("OFFLINE AUGMENTATION PIPELINE")
    print("="*70)
    print(f"Source directory: {source_root}")
    print(f"Output directory: {output_root}")
    print(f"Save original: {save_original}")
    print(f"Workers: {num_workers}")
    print(f"Dry run: {dry_run}")
    print("="*70)
    
    # 1. Collect all images
    print("\n[Step 1] Collecting images...")
    all_images = collect_all_images(source_root)
    print(f"✓ Found {len(all_images)} images")
    
    if len(all_images) == 0:
        print("✗ No images found!")
        return
    
    # แสดง sample paths
    print("\nSample paths:")
    for img in all_images[:5]:
        print(f"  - {img.relative_to(source_root)}")
    if len(all_images) > 5:
        print(f"  ... and {len(all_images)-5} more")
    
    # 2. คำนวณขนาดของ output
    num_augmentations = len(transform_names) + (1 if save_original else 0)
    total_output_images = len(all_images) * num_augmentations
    
    print(f"\n[Step 2] Augmentation plan:")
    print(f"  - Input images: {len(all_images)}")
    print(f"  - Augmentations per image: {num_augmentations}")
    if save_original:
        print(f"    • original (resize+pad)")
    for aug_name in transform_names:
        print(f"    • {aug_name}")
    print(f"  - Total output images: {total_output_images}")
    
    # ประมาณขนาดไฟล์
    estimated_size_mb = total_output_images * 0.15  # ประมาณ 150KB per image
    print(f"  - Estimated size: ~{estimated_size_mb/1024:.2f} GB")
    
    if dry_run:
        print("\n⚠️  DRY RUN MODE - No files will be created")
        print("="*70)
        return
    
    # 3. สร้าง output directory
    print(f"\n[Step 3] Creating output directory...")
    if output_root.exists():
        if auto_overwrite:
            print(f"⚠️  '{output_root}' already exists. auto_overwrite=True -> ลบและสร้างใหม่")
            shutil.rmtree(output_root)
        else:
            response = input(f"⚠️  '{output_root}' already exists. Overwrite? (y/n): ")
            if response.lower() != 'y':
                print("Aborted.")
                return
            shutil.rmtree(output_root)
    
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"✓ Created {output_root}")
    
    # 4. Process images
    print(f"\n[Step 4] Processing images...")
    
    if num_workers > 1:
        # Parallel processing
        print(f"Using {num_workers} workers (parallel processing)")
        
        # แบ่ง images เป็น chunks
        chunk_size = max(1, len(all_images) // (num_workers * 4))
        chunks = [all_images[i:i+chunk_size] for i in range(0, len(all_images), chunk_size)]
        
        # Create partial function
        process_func = partial(
            process_batch,
            source_root=source_root,
            output_root=output_root,
            transform_names=transform_names,  # ส่ง list แทน dict
            save_original=save_original
        )
        
        # Process in parallel
        with mp.Pool(num_workers) as pool:
            results_nested = list(tqdm(
                pool.imap(process_func, chunks),
                total=len(chunks),
                desc="Processing batches"
            ))
        
        # Flatten results
        results = [r for batch in results_nested for r in batch]
    
    else:
        # Sequential processing
        print("Using 1 worker (sequential processing)")
        results = []
        for img_path in tqdm(all_images, desc="Processing images"):
            result = process_single_image(
                img_path, source_root, output_root, transform_names, save_original
            )
            results.append(result)
    
    # 5. Summary
    print(f"\n[Step 5] Summary:")
    
    success_count = sum(1 for r in results if r['status'] == 'success')
    error_count = sum(1 for r in results if r['status'] == 'error')
    total_saved = sum(r.get('count', 0) for r in results if r['status'] == 'success')
    
    print(f"  - Successfully processed: {success_count}/{len(results)} images")
    print(f"  - Total augmented images saved: {total_saved}")
    print(f"  - Errors: {error_count}")
    
    if error_count > 0:
        print("\n⚠️  Errors occurred:")
        for r in results:
            if r['status'] == 'error':
                print(f"  - {r['original']}: {r['error']}")
    
    # 6. Verify output structure
    print(f"\n[Step 6] Verifying output...")
    output_images = collect_all_images(output_root)
    print(f"✓ Output contains {len(output_images)} images")
    
    # แสดง sample output structure
    print("\nOutput structure (sample):")
    sample_files = list(output_root.rglob('*'))[:10]
    for f in sample_files:
        if f.is_file():
            rel_path = f.relative_to(output_root)
            print(f"  {rel_path}")
    
    print("\n" + "="*70)
    print("✅ AUGMENTATION COMPLETED!")
    print("="*70)
    print(f"\nOutput directory: {output_root.absolute()}")
    print(f"Ready to use for training!\n")
    
    # Save metadata
    import json
    metadata = {
        'source_dir': str(source_root),
        'output_dir': str(output_root),
        'total_input_images': len(all_images),
        'total_output_images': len(output_images),
        'augmentations': transform_names,
        'save_original': save_original,
        'success_count': success_count,
        'error_count': error_count
    }
    
    metadata_file = output_root / 'augmentation_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to: {metadata_file}")


# ========================================
# Specific Functions for K-Fold
# ========================================

def augment_kfold_dataset(
    source_dir: str,
    output_dir: str = 'readydata',
    num_folds: int = 4,
    transforms: Dict[str, Callable] = None,
    save_original: bool = True,
    num_workers: int = 4,
    auto_overwrite: bool = False
):
    """
    Augment dataset ที่มี K-Fold structure
    
    จะประมวลผลแต่ละ fold แยกกัน
    """
    
    if transforms is None:
        transforms = transform_functions_pil
    
    source_root = Path(source_dir)
    output_root = Path(output_dir)
    
    print("\n" + "="*70)
    print("K-FOLD OFFLINE AUGMENTATION")
    print("="*70)
    
    # ตรวจสอบว่ามี folds หรือไม่
    fold_paths = []
    for i in range(1, num_folds + 1):
        fold_path = source_root / f'Fold_{i}'
        if fold_path.exists():
            fold_paths.append(fold_path)
        else:
            print(f"⚠️  Warning: {fold_path} not found")
    
    if len(fold_paths) == 0:
        print("✗ No fold directories found!")
        print("   Running single-directory augmentation instead...")
        augment_dataset(source_dir, output_dir, transforms, save_original, num_workers,
                         auto_overwrite=auto_overwrite)
        return
    
    print(f"Found {len(fold_paths)} folds: {[f.name for f in fold_paths]}")
    
    # Process each fold
    for fold_idx, fold_path in enumerate(fold_paths):
        print(f"\n{'#'*70}")
        print(f"# PROCESSING {fold_path.name.upper()} ({fold_idx+1}/{len(fold_paths)})")
        print(f"{'#'*70}")
        
        fold_output = output_root / fold_path.name
        
        augment_dataset(
            source_dir=str(fold_path),
            output_dir=str(fold_output),
            transforms=transforms,
            save_original=save_original,
            num_workers=num_workers,
            dry_run=False,
            auto_overwrite=auto_overwrite
        )
    
    print("\n" + "="*70)
    print(f"✅ ALL {len(fold_paths)} FOLDS COMPLETED!")
    print("="*70)
    print(f"\nFinal output structure:")
    print(f"{output_root}/")
    for fold_path in fold_paths:
        print(f"├── {fold_path.name}/")
    print("\n")


# ========================================
# Utility Functions
# ========================================

def preview_augmentations(
    sample_image_path: str,
    output_dir: str = 'preview',
    transforms: Dict[str, Callable] = None
):
    """
    Preview augmentations บนรูปตัวอย่าง
    """
    import matplotlib.pyplot as plt
    
    if transforms is None:
        transforms = transform_functions_pil
    
    img = Image.open(sample_image_path).convert('RGB')
    
    num_augs = len(transforms) + 1  # +1 for original
    cols = min(3, num_augs)
    rows = (num_augs + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
    axes = axes.flatten() if num_augs > 1 else [axes]
    
    # Original
    original_processed = resize_and_zero_pad_to_224(img)
    axes[0].imshow(original_processed)
    axes[0].set_title("Original (resize+pad)")
    axes[0].axis('off')
    
    # Augmentations
    for idx, (aug_name, aug_func) in enumerate(transforms.items(), start=1):
        augmented = aug_func(img)
        augmented_processed = resize_and_zero_pad_to_224(augmented)
        
        axes[idx].imshow(augmented_processed)
        axes[idx].set_title(aug_name)
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(num_augs, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(output_dir) / 'augmentation_preview.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Preview saved to: {output_path}")
    plt.close()


# ========================================
# Main
# ========================================

if __name__ == '__main__':
    # ========================================
    # CONFIGURATION — แก้ค่าตรงนี้ที่เดียว
    # ========================================

    NUM_FOLDS = 4
    NUM_WORKERS = 4          # จำนวน parallel workers (ปรับตาม CPU)
    SAVE_ORIGINAL = True      # บันทึกรูปต้นฉบับ (resize+pad) ด้วยหรือไม่
    AUTO_OVERWRITE = True     # True = ถ้า output เดิมมีอยู่แล้ว ลบแล้วสร้างใหม่อัตโนมัติ (ไม่ค้างรอ input())

    # แต่ละโมเดล: source_dir = โฟลเดอร์ resize ของโมเดลนั้น (จาก resize_multi_folders.py)
    #             output_dir = โฟลเดอร์ readydata ปลายทางสำหรับเทรนโมเดลนั้น
    MODELS = [
        {"name": "ResNet-50",     "source_dir": "./Process/8_Models//ResNet-50/resized_data/V1/Microsuture_4Fold_Dataset",     "output_dir": "./Process/8_Models//ResNet-50/readydata"},
        {"name": "EfficientNetB0","source_dir": "./Process/8_Models//EfficientNetB0/resized_data/V1/Microsuture_4Fold_Dataset", "output_dir": "./Process/8_Models//EfficientNetB0/readydata"},
        {"name": "MobileNetV2",   "source_dir": "./Process/8_Models//MobileNetV2/resized_data/V1/Microsuture_4Fold_Dataset",    "output_dir": "./Process/8_Models//MobileNetV2/readydata"},
        {"name": "VGG-16",        "source_dir": "./Process/8_Models//VGG-16/resized_data/V1/Microsuture_4Fold_Dataset",         "output_dir": "./Process/8_Models//VGG-16/readydata"},
        {"name": "ViT-B16",       "source_dir": "./Process/8_Models//ViT-B16/resized_data/V1/Microsuture_4Fold_Dataset",        "output_dir": "./Process/8_Models//ViT-B16/readydata"},
        {"name": "Swin-B",        "source_dir": "./Process/8_Models//Swin-B/resized_data/V1/Microsuture_4Fold_Dataset",         "output_dir": "./Process/8_Models//Swin-B/readydata"},
        {"name": "DeiT-B",        "source_dir": "./Process/8_Models//DeiT-B/resized_data/V1/Microsuture_4Fold_Dataset",         "output_dir": "./Process/8_Models//DeiT-B/readydata"},
        {"name": "BEiT-Base",     "source_dir": "./Process/8_Models//BEiT-Base/resized_data/V1/Microsuture_4Fold_Dataset",      "output_dir": "./Process/8_Models//BEiT-Base/readydata"},
    ]

    # ========================================
    # RUN — augment ทีละโมเดล จาก resized data ของตัวเอง
    # ========================================

    print("\n" + "#" * 70)
    print(f"# MULTI-MODEL AUGMENTATION — {len(MODELS)} models")
    print("#" * 70)

    summary = []

    for i, model_cfg in enumerate(MODELS, start=1):
        name = model_cfg["name"]
        source_dir = model_cfg["source_dir"]
        output_dir = model_cfg["output_dir"]

        print("\n" + "=" * 70)
        print(f"[{i}/{len(MODELS)}] MODEL: {name}")
        print(f"  source: {source_dir}")
        print(f"  output: {output_dir}")
        print("=" * 70)

        if not Path(source_dir).exists():
            print(f"✗ ไม่พบโฟลเดอร์ resized data ของ {name}: {source_dir}")
            print(f"  -> ข้าม {name} (รัน resize_multi_folders.py ให้ครบก่อน)")
            summary.append((name, "SKIPPED - source not found"))
            continue

        augment_kfold_dataset(
            source_dir=source_dir,
            output_dir=output_dir,
            num_folds=NUM_FOLDS,
            transforms=transform_functions_pil,
            save_original=SAVE_ORIGINAL,
            num_workers=NUM_WORKERS,
            auto_overwrite=AUTO_OVERWRITE
        )
        summary.append((name, "DONE"))

    print("\n" + "#" * 70)
    print("# ALL MODELS SUMMARY")
    print("#" * 70)
    for name, status in summary:
        print(f"  {name:<15} -> {status}")
    print("#" * 70 + "\n")
