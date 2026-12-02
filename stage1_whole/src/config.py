"""
โหลด config.yaml เป็น dict/attr-access object
ทุกไฟล์ในโปรเจกต์ import จากที่นี่ที่เดียว
"""
import os
import yaml
from pathlib import Path


class AttrDict(dict):
    """ให้เรียก cfg.train.lr ได้แทน cfg['train']['lr']"""
    def __getattr__(self, key):
        try:
            val = self[key]
        except KeyError:
            raise AttributeError(key)
        if isinstance(val, dict) and not isinstance(val, AttrDict):
            # แปลงเป็น AttrDict แล้ว "เก็บกลับ" เข้า dict แม่ ไม่ใช่สร้างสำเนาลอยๆ
            # ไม่งั้นการ set ค่า เช่น cfg.train.active_fold = 2 จะไม่ persist
            # (เพราะ __getattr__ จะสร้าง AttrDict ใหม่ทุกครั้งที่เรียก แล้วของเก่าถูกทิ้งไป)
            val = AttrDict(val)
            self[key] = val
        return val

    def __setattr__(self, key, value):
        self[key] = value


def to_plain_dict(obj):
    """
    แปลง AttrDict (หรือ dict ที่มี AttrDict ซ้อนอยู่ข้างใน) กลับเป็น dict/list ธรรมดาแบบ recursive
    ใช้ตอนจะเซฟ cfg ลง checkpoint (torch.save) เพื่อไม่ให้ custom class AttrDict หลุดเข้าไปใน pickle
    ซึ่งจะทำให้โหลดไม่ได้ตอน torch.load(weights_only=True) (ค่า default ใน PyTorch >= 2.6)
    """
    if isinstance(obj, dict):
        return {k: to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain_dict(v) for v in obj]
    return obj


def load_config(path: str = "configs/config.yaml") -> AttrDict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบ config file: {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    os.environ.setdefault("PROCESS_ROOT", "Process")   # path ใน yaml เขียนเป็น ${PROCESS_ROOT}/... | ตั้ง env นี้ให้ชี้ไปที่โฟลเดอร์ข้อมูลของคุณ
    return AttrDict(_expand_env(raw))


def _expand_env(obj):
    """แทน ${VAR} ในทุก string ของ config ด้วยค่า environment variable (recursive)"""
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    return os.path.expandvars(obj) if isinstance(obj, str) else obj
