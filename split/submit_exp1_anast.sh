#!/bin/bash
# ส่ง job การทดลองที่ 1 (ภาพเต็ม) ของ 8 โมเดล บนชุดแบ่งตามรอยเย็บระดับ Anastomosis (Heldout + 3 Fold) = 24 job ชื่อ a3_<Model>_f<k>
# สั่งซ้ำได้: ข้าม job ที่อยู่ในคิว/กำลังรัน (job ที่มี DONE แล้วจะข้ามการเทรนเอง)
# requires sbatch/squeue on PATH (set SLURM_CONF for your cluster if needed)
cd "$(dirname "$0")"
DIR=${PROCESS_ROOT:?set PROCESS_ROOT}/12_Anast_3Fold
QUEUED=$(squeue -u "$USER" -h -o "%j")
for model in ResNet-50 EfficientNetB0 MobileNetV2 VGG-16 ViT-B16 Swin-B DeiT-B BEiT-Base; do
  for fold in 1 2 3; do
    name="a3_${model}_f${fold}"
    echo "$QUEUED" | grep -qx "$name" && { echo "ข้าม $name (อยู่ในคิว)"; continue; }
    sbatch --parsable --job-name="$name" run_exp1_fold_job.sh "$DIR" "$model" "$fold" | sed "s/^/$name -> job /"
  done
done
