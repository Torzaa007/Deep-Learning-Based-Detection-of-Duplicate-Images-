#!/bin/bash
#SBATCH --job-name=stitch_build
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%x-%j.out
# สร้างชุดข้อมูลแบ่งตามรอยเย็บ 1 วิธี (CPU ล้วน ไม่ใช้ GPU) | ใช้: sbatch --job-name=<ชื่อ> run_build_scheme.sh <3fold|4fold> <out_dir>
${PYTHON:-python} build_scheme.py "$1" "$2" "${3:-p}"
