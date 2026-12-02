"""
สร้างโฟลเดอร์รัน "การทดลองที่ 2 (ครอป + ลบแสง + robust augmentation)" ของ DeiT-B / Swin-B บนชุดข้อมูลแบ่งตามรอยเย็บ
    <scheme_dir>/exp2_robust/<Model>/project/{src,scripts,configs/config.yaml}
โค้ด src/scripts ก๊อปจาก 9_ROI_Crop/exp2_robust (มี robust_aug + grad checkpointing + แก้บั๊ก save_index แล้ว; DeiT-B กับ Swin-B เหมือนกัน)
config เอาจาก config ทดลอง 2 เดิมของแต่ละโมเดล แก้เฉพาะ path ข้อมูล/CSV/output + จำนวน fold
รัน: python setup_exp2.py <scheme_dir> <num_folds>
"""
import re, shutil, sys
from pathlib import Path
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

BASE = Path(f"{PROCESS_ROOT}/9_ROI_Crop/exp2_robust")
MODELS = {"DeiT-B": "project_deit_b", "Swin-B": "project_swin_b"}

if __name__ == "__main__":
    scheme, nf = Path(sys.argv[1]), int(sys.argv[2])
    for model, proj in MODELS.items():
        run = scheme / "exp2_robust" / model / "project"
        for sub in ("src", "scripts"):
            shutil.copytree(BASE / model / proj / sub, run / sub, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints"))
        text = (BASE / model / proj / "configs/config.yaml").read_text()
        sets = {r"(^\s*root_dir:\s*)\"[^\"]*\"": f'\\1"{scheme}/readydata_exp2"',
                r"(^\s*csv_root:\s*)\"[^\"]*\"": f'\\1"{scheme}/csv/exp2"',
                r"(^\s*num_folds:\s*)\d+": f"\\g<1>{nf}",
                r"(^\s*ckpt_dir:\s*)\"[^\"]*\"": f'\\1"{run}/outputs/checkpoints"',
                r"(^\s*log_dir:\s*)\"[^\"]*\"": f'\\1"{run}/outputs/logs"',
                r"(^\s*results_dir:\s*)\"[^\"]*\"": f'\\1"{run}/outputs/eval_box"'}
        for pat, rep in sets.items():
            text, n = re.subn(pat, rep, text, flags=re.M)
            assert n == 1, f"{model}: แก้ {pat} ได้ {n} จุด"
        (run / "configs").mkdir(parents=True, exist_ok=True)
        (run / "configs/config.yaml").write_text(text)
        print(f"{model:8s} -> {run}")
