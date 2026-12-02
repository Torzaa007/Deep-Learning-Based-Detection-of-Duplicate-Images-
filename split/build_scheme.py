"""
สร้างชุดข้อมูลแบบแบ่งตามรอยเย็บ (person/Anastomosis/P) โดยไม่ augment ใหม่ (ใช้ไฟล์ที่ augment แล้วจาก readydata เดิม ผูกด้วย hard link)
    ทั้งสอง scheme: test = Heldout_Test (ชุดเดียว ใช้ซ้ำทุก round) | แต่ละ round: val = Fold_k, train = Fold ที่เหลือ
    scheme 3fold : Heldout_Test + Fold_1..3 (train 2 fold/round)
    scheme 4fold : Heldout_Test + Fold_1..4 (train 3 fold/round)
ผลลัพธ์ใน <out>/ : split_manifest.csv, readydata_whole/ (ภาพเต็ม), readydata_exp2/ (ครอป+ลบแสง), csv/{whole,exp2}/both/fold*/ , verify.txt
รัน: python build_scheme.py <3fold|4fold> <out_dir> [p|anast]
    p     = หน่วยแบ่ง person/Anastomosis/P (117 กลุ่ม) — P1/P2 ของรอยเดียวกันแยกชุดได้ (รั่ว: P2 คือภาพกลับหัวของชิ้นเดียวกัน)
    anast = หน่วยแบ่ง person/Anastomosis (65 กลุ่ม) — ภาพทุกตำแหน่งของรอยเย็บเดียวกันอยู่ชุดเดียวกัน
"""
import csv, os, random, shutil, sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, f"{PROCESS_ROOT}/8_Models/DeiT-B/project_deit_b/scripts")
import split_dataset as S                          # noqa: E402  (create_near_duplicate_pairs / collect_images_by_folder เดิม)
PROCESS_ROOT = os.environ.get("PROCESS_ROOT", "Process")   # root of the original project tree (was /home/<user>/Process)

RAW = Path(f"{PROCESS_ROOT}/Microsuture_4Fold_Dataset/Microsuture_4Fold_Dataset")
OLD = {"whole": Path(f"{PROCESS_ROOT}/8_Models/DeiT-B/readydata"),
       "exp2": Path(f"{PROCESS_ROOT}/9_ROI_Crop/exp2_robust/data/readydata")}   # โครง Fold_x/person/anast/P/<stem>_<aug>.png
AUG_SUFFIX = ["original", "crop_5pct", "crop_10pct", "rotate_5deg", "rotate_10deg", "blur_1", "hue_p30", "hue_m30", "sat_low", "sat_high"]
IMG_EXTS = (".png", ".jpg", ".jpeg")
SEED = 42              # เปลี่ยน = จัดกลุ่มรอยเย็บ/สุ่มคู่แบบอื่น
NUM_TRAIN_TRIPLETS = 10000
SCHEMES = {"3fold": ["Heldout_Test", "Fold_1", "Fold_2", "Fold_3"],
           "4fold": ["Heldout_Test", "Fold_1", "Fold_2", "Fold_3", "Fold_4"]}


def split_stitches(names, depth=4):
    """รวมภาพทุกใบตามรอยเย็บ แล้วแจกใส่ชุดให้ขนาดใกล้กัน (กลุ่มใหญ่ก่อน ใส่ชุดที่ภาพน้อยสุด)"""
    st = defaultdict(list)
    for p in sorted(f for f in RAW.rglob("*") if f.suffix.lower() in IMG_EXTS and ".ipynb_checkpoints" not in f.parts):
        st["/".join(p.relative_to(RAW).parts[1:depth])].append(p)   # depth 4 = ถึง P, 3 = ถึง Anastomosis
    rng = random.Random(SEED)
    keys = list(st); rng.shuffle(keys); keys.sort(key=lambda k: -len(st[k]))
    sets, sizes, per = [[] for _ in names], [0] * len(names), [defaultdict(int) for _ in names]
    for k in keys:
        s = min(range(len(names)), key=lambda i: (sizes[i], per[i][k.split("/")[0]]))
        sets[s].append(k); sizes[s] += len(st[k]); per[s][k.split("/")[0]] += len(st[k])
    owner = {k: names[s] for s, ks in enumerate(sets) for k in ks}
    rows = [(owner[k], k, p.name, str(p.relative_to(RAW))) for k, ps in st.items() for p in ps]   # stitch = กลุ่มที่ใช้แบ่ง
    return rows, sets, sizes


def link_all(rows, out):
    """hard link ไฟล์ augment ทั้ง 10 แบบของทุกภาพ จาก readydata เดิม ไปโครงใหม่ (ไม่ก๊อป ไม่กินดิสก์)"""
    n = defaultdict(int)
    for kind, old_root in OLD.items():
        for fold, stitch, fname, old_rel in rows:
            parts = Path(old_rel).parts            # Fold_x, person, anast, P, file
            stem = Path(fname).stem
            dst_dir = out / f"readydata_{kind}" / fold / Path(*parts[1:4]); dst_dir.mkdir(parents=True, exist_ok=True)
            for suf in AUG_SUFFIX:
                src = old_root / parts[0] / Path(*parts[1:4]) / f"{stem}_{suf}.png"
                assert src.exists(), f"ไม่พบ {src}"
                dst = dst_dir / src.name
                if not dst.exists():
                    os.link(src, dst)
                n[kind] += 1
    return dict(n)


def make_triplets(folders, n, out_csv):
    """anchor=original, positive=augmented ของ anchor (หรือ original อื่นในโฟลเดอร์เดียวกัน), negative=ภาพอื่น"""
    keys, rows = list(folders), []
    while len(rows) < n:
        fd = folders[random.choice(keys)]
        if not fd["original"]:
            continue
        anchor = random.choice(fd["original"]); base = S.get_base_name(anchor.name)
        pool = [a for a in fd["augmented"] if S.get_base_name(a.name) == base] + [o for o in fd["original"] if o.name != anchor.name]
        nf = folders[random.choice(keys)]
        neg = [x for x in nf["original"] + nf["augmented"] if S.get_base_name(x.name) != base]
        if pool and neg:
            rows.append({"anchor": str(anchor), "positive": str(random.choice(pool)), "negative": str(random.choice(neg))})
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def make_csvs(scheme, ready, out):
    folds = [n for n in SCHEMES[scheme] if n != "Heldout_Test"]
    col = lambda names: S.collect_images_by_folder([ready / n for n in names])
    random.seed(SEED)
    held = None
    for k, name in enumerate(folds):
        val, train, test = [name], [f for f in folds if f != name], ["Heldout_Test"]
        d = out / "both" / f"fold{k + 1}"; d.mkdir(parents=True, exist_ok=True)
        print(f"== {scheme} round {k + 1}: train={train} val={val} test={test}")
        S.create_near_duplicate_pairs(str(ready), col(val), "val", output_dir=d)
        fo = col(train); S.create_near_duplicate_pairs(str(ready), fo, "train", output_dir=d)
        make_triplets(fo, NUM_TRAIN_TRIPLETS, d / "train_triplets.csv")
        if held is None:                           # test เหมือนกันทุก round -> สร้างครั้งเดียว แล้วใช้ไฟล์เดียวกัน
            held = S.create_near_duplicate_pairs(str(ready), col(test), "test", output_dir=d)
        else:
            held.to_csv(d / "test_pairs.csv", index=False)


def verify(rows, out, n=15):
    """เทียบภาพ original ใน readydata เดิมกับที่ resize จากภาพดิบใหม่ (สุ่ม n ใบ) ว่ามาจากภาพดิบชุดเดียวกัน"""
    import numpy as np
    from PIL import Image
    ok, lines = 0, []
    for fold, stitch, fname, old_rel in random.Random(1).sample(rows, n):
        raw = Image.open(RAW / old_rel).convert("RGB").resize((224, 224), Image.LANCZOS)
        mine = Image.open(out / "readydata_whole" / fold / Path(*Path(old_rel).parts[1:4]) / f"{Path(fname).stem}_original.png").convert("RGB")
        d = np.abs(np.asarray(raw, int) - np.asarray(mine, int)).mean()
        ok += d < 3; lines.append(f"{old_rel}  mean|diff|={d:.2f}")
    lines.append(f"ตรงกัน {ok}/{n}")
    return "\n".join(lines)


if __name__ == "__main__":
    scheme, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    names = SCHEMES[scheme]
    depth = {"p": 4, "anast": 3}[sys.argv[3] if len(sys.argv) > 3 else "p"]
    rows, sets, sizes = split_stitches(names, depth)
    assert len({r[1] for r in rows}) == sum(map(len, sets)), "รอยเย็บซ้ำข้ามชุด"
    with open(out / "split_manifest.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["set", "stitch", "file", "old_path"]); w.writerows(rows)
    print(f"[1] {scheme}: รอยเย็บ {sum(map(len, sets))} | ภาพ {len(rows)}")
    for nm, ks, sz in zip(names, sets, sizes):
        print(f"    {nm:13s} รอยเย็บ {len(ks):3d} ภาพ {sz}")
    print("[2] hard link ไฟล์ augment:", link_all(rows, out))
    for kind in OLD:
        make_csvs(scheme, out / f"readydata_{kind}", out / "csv" / kind)
    v = verify(rows, out); (out / "verify.txt").write_text(v); print("[4] ตรวจที่มาของภาพ\n" + v)
    print("เสร็จ:", out)
