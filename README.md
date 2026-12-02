# Microsuture Duplicate Retrieval (2-stage, stitch-based 3-fold)

Retrieve duplicate microsurgical anastomosis photos (same stitch, position and view) with metric learning (triplet loss) + FAISS.
Data are split into 3 folds **by stitch** (train / val / test fold separated); results are the mean of 3 runs.

> The dataset, trained checkpoints, FAISS indexes and any patient/surgical images are **not** included.
> All paths are relative to one environment variable, `PROCESS_ROOT` (the root of the original project tree). Python scripts read it with `os.environ`, YAML configs use `${PROCESS_ROOT}/...` (expanded by `src/config.py`), and relative image paths in CSVs resolve against its parent folder. Sub-paths (e.g. `12_Anast_3Fold/`, `9_ROI_Crop/`) follow the original layout.

## Flow
| Step | Files |
|---|---|
| 0. Stitch-based 3-fold split, pair/triplet CSVs, run-folder setup | `split/` (`build_scheme.py`, `setup_exp1.py`, `setup_exp2.py`, `run_*.sh`, `submit_*.sh`) |
| **Stage 1** – whole image → resize 224 → offline augment ×10 (+zero padding) → train 8 models (ResNet-50, EfficientNet-B0, MobileNetV2, VGG-16, ViT-B/16, DeiT-B, Swin-B, BEiT-Base) | `preprocessing/data_augment_multi.py`, `stage1_whole/{src,scripts}`, `stage1_whole/configs/<model>.yaml` |
| **Stage 2** – centre crop → resize 224 → glare removal (inpainting) → augment ×10 → robust augment (train only) → DeiT-B / Swin-B | `preprocessing/{roi_detect,build_data,glare_reliance,build_data_exp2}.py`, `stage2_robust/{src,scripts}` (`src/data/robust_aug.py`), `stage2_robust/configs/` |
| Threshold from validation pairs (best F1), FAISS top-5 search, evaluation | `*/scripts/{build_index,compute_pair_similarity,eval,test_inference}.py`, `figures/make_threshold_figure.py` |
| Results (Recall@1, mAP, F1, End-to-End accuracy, bootstrap CI) | `results/`, `*/outputs/<model>/{eval_results,eval_box,logs}` |
| Single-image inference demo | `notebooks/inference_demo_exp2_deitb_3fold.ipynb` |
| Figure / poster generators | `figures/` |

## Usage (outline)
```bash
pip install -r requirements.txt
export PROCESS_ROOT=/path/to/your/Process   # data + run folders live here
python split/build_scheme.py <out_dir> 3          # split + CSVs (needs raw dataset)
python split/setup_exp1.py <out_dir> 3            # Stage 1 run folders
python split/setup_exp2.py <out_dir> 3            # Stage 2 run folders
python stage1_whole/scripts/run_pipeline.py ...   # see split/run_exp1_fold_job.sh for exact arguments
```
