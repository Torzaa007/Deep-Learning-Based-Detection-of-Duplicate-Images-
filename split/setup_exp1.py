"""
สร้างโฟลเดอร์รัน "การทดลองที่ 1 (ภาพเต็ม ไม่ครอป/ไม่ลบแสง)" ของ 8 โมเดล สำหรับชุดข้อมูลที่แบ่งตามรอยเย็บ 1 วิธี
    <scheme_dir>/exp1_whole/<Model>/project/{src,scripts,configs/config.yaml}   (outputs เขียนที่ project/outputs)
โค้ด src/scripts ก๊อปจาก 8_Models/DeiT-B (ตรวจ md5 แล้วว่าเหมือนกันทุกโมเดล) config เอามาจาก config เดิมของแต่ละโมเดล
แก้เฉพาะ path ข้อมูล/CSV/output + จำนวน fold ที่เหลือ hyper-parameter เหมือนเดิมทุกอย่าง
รัน: python setup_exp1.py <scheme_dir> <num_folds>
"""
import re, shutil, sys
from pathlib import Path
import os
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

BASE = Path(f"{PROCESS_ROOT}/8_Models")
MODELS = {"ResNet-50": "project_resnet50", "EfficientNetB0": "project_efficientnet_b0", "MobileNetV2": "project_mobilenetv2",
          "VGG-16": "project_vgg16", "ViT-B16": "project_vit16", "Swin-B": "project_swin_b", "DeiT-B": "project_deit_b",
          "BEiT-Base": "project_beit_b"}

if __name__ == "__main__":
    scheme, nf = Path(sys.argv[1]), int(sys.argv[2])
    for model, proj in MODELS.items():
        run = scheme / "exp1_whole" / model / "project"
        for sub in ("src", "scripts"):
            shutil.copytree(BASE / "DeiT-B/project_deit_b" / sub, run / sub, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints"))
        rp = run / "scripts/run_pipeline.py"       # บั๊กเดิม: ส่ง fold เกินเข้า save_index -> TypeError (ฟังก์ชันอ่าน fold จาก cfg เอง)
        rp.write_text(rp.read_text().replace("save_index(index, labels, cfg, fold, paths=paths)", "save_index(index, labels, cfg, paths=paths)"))
        text = (BASE / model / proj / "configs/config.yaml").read_text()
        sets = {r"(^\s*root_dir:\s*)\"[^\"]*\"": f'\\1"{scheme}/readydata_whole"',
                r"(^\s*csv_root:\s*)\"[^\"]*\"": f'\\1"{scheme}/csv/whole"',
                r"(^\s*num_folds:\s*)\d+": f"\\g<1>{nf}",
                r"(^\s*ckpt_dir:\s*)\"[^\"]*\"": f'\\1"{run}/outputs/checkpoints"',
                r"(^\s*log_dir:\s*)\"[^\"]*\"": f'\\1"{run}/outputs/logs"',
                r"(^\s*results_dir:\s*)\"[^\"]*\"": f'\\1"{run}/outputs/eval_results"'}
        for pat, rep in sets.items():
            text, n = re.subn(pat, rep, text, flags=re.M)
            assert n == 1, f"{model}: แก้ {pat} ได้ {n} จุด"
        (run / "configs").mkdir(parents=True, exist_ok=True)
        (run / "configs/config.yaml").write_text(text)
        print(f"{model:15s} -> {run}")
