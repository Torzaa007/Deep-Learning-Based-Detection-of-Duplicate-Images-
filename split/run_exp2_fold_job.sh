#!/bin/bash
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:7g.80gb:1
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# เทรน + ประเมิน 1 โมเดล x 1 fold ของการทดลองที่ 2 (ครอป+ลบแสง+robust aug) | ใช้: sbatch --job-name=<ชื่อ> run_exp2_fold_job.sh <scheme_dir> <Model> <fold>
# มีไฟล์ DONE_fold<k> แล้วจะข้ามการเทรน (สั่งซ้ำได้หลังล่ม) | GPU ที่มี process ค้างถือ memory จะรอแล้วตรวจซ้ำ (เหมือน run_fold_job.sh เดิม)
SCHEME="$1"; MODEL="$2"; FOLD="$3"
PYTHON="${PYTHON:-python}"
case "$MODEL" in
  ResNet-50) BB=resnet50 ;; EfficientNetB0) BB=efficientnet_b0 ;; MobileNetV2) BB=mobilenet_v2 ;; VGG-16) BB=vgg16 ;;
  ViT-B16) BB=vit_b16 ;; Swin-B) BB=swin_b ;; DeiT-B) BB=deit_b ;; BEiT-Base) BB=beit_base ;;
  *) echo "[ERROR] โมเดลไม่รู้จัก: $MODEL"; exit 2 ;;
esac
MIN_FREE_MIB=30000
for i in $(seq 1 72); do
  FREE=$("$PYTHON" -c "import torch; f, t = torch.cuda.mem_get_info(); print(int(f / 2**20))" 2>/dev/null)
  [ -n "$FREE" ] && [ "$FREE" -ge "$MIN_FREE_MIB" ] && { echo "[GPU] memory ว่าง ${FREE} MiB -> เริ่ม"; break; }
  echo "[GPU] memory ว่างแค่ ${FREE:-?} MiB -> รอ 5 นาที (${i}/72)"; [ "$i" -eq 72 ] && exit 1; sleep 300
done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$SCHEME/exp2_robust/$MODEL/project" || exit 2
CKPT="outputs/checkpoints/best_${BB}_fold${FOLD}_triplet.pt"; DONE="outputs/checkpoints/DONE_fold$FOLD"
echo "[1] $MODEL fold $FOLD | $SCHEME | $(hostname) | $(date '+%F %T')"
if [ -f "$DONE" ]; then echo "[2] มี DONE แล้ว -> ข้ามการเทรน"; else
  echo "[2] เทรน + สร้าง FAISS index"; rm -f "$CKPT"
  "$PYTHON" scripts/run_pipeline.py --fold "$FOLD" || { echo "[ERROR] เทรนล้ม"; exit 1; }
  mkdir -p outputs/checkpoints && date '+%F %T' > "$DONE"
fi
echo "[3] ประเมิน test fold $FOLD ($(date '+%T'))"
"$PYTHON" scripts/eval.py --checkpoint "$CKPT" --fold "$FOLD" --split test --index_type flat_ip \
    --retrieval_only --save_topk_csv --topk_output_dir "$SCHEME/exp2_robust/eval_topk_results" || FAIL=1
echo "[4] similarity ของคู่ภาพ val (ใช้หา threshold best-F1) ($(date '+%T'))"
"$PYTHON" scripts/compute_pair_similarity.py --checkpoint "$CKPT" --fold "$FOLD" --fold_mode single \
    --csv "$SCHEME/csv/exp2/both/fold$FOLD/val_pairs.csv" --output "outputs/pairwise_sim/val_pairs_with_sim_fold$FOLD.csv" || FAIL=1
echo "[5] จบ $(date '+%F %T') ${FAIL:+(มีขั้นที่ล้ม)}"; [ -z "$FAIL" ]
