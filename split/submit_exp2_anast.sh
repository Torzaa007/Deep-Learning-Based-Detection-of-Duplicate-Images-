#!/bin/bash
# ส่ง job ทดลอง 2 (DeiT-B, Swin-B) ของชุดแบ่งระดับรอยเย็บ (12_Anast_3Fold): ชื่อ x3_<Model>_f<k> | ข้ามชื่อที่อยู่ในคิวแล้ว
# requires sbatch/squeue on PATH (set SLURM_CONF for your cluster if needed)
cd "$(dirname "$0")"
for MODEL in DeiT-B Swin-B; do for K in 1 2 3; do
  N="x3_${MODEL}_f${K}"
  squeue -u $USER -h -o %j | grep -qx "$N" && { echo "ข้าม $N (อยู่ในคิว)"; continue; }
  echo "$N -> $(sbatch --parsable --job-name=$N run_exp2_fold_job.sh ${PROCESS_ROOT:?set PROCESS_ROOT}/12_Anast_3Fold $MODEL $K)"
done; done
