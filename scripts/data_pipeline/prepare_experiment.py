r"""
เตรียมข้อมูลสำหรับการทดลอง A–D แบบหมุน val ครบทุกรูปแบบ (cross-validation)
วางไฟล์นี้ไว้ใน AUCC\scripts คู่กับ extract_and_augment_seeds.py และ synthetic_overlap_seeds.py
ข้อมูลเข้า: AUCC\data\original (train\ + data.yaml, มี valid\ ด้วยก็ได้)

โหมด "holdout" :
    AUCC\data\holdout\  train = original\train, val = original\valid

โหมด "experiments" : สร้างข้อมูลแยกโฟลเดอร์ 1 ชุดต่อ 1 รูปแบบใน VAL_LAYOUTS
    AUCC\data\square\   val = square, train = รูปแบบที่เหลือ
    AUCC\data\grid\     val = grid,   train = รูปแบบที่เหลือ
    AUCC\data\circle\   val = circle, train = รูปแบบที่เหลือ
    แต่ละโฟลเดอร์มี train\, train_recolor\, valid\, synthetic_same\, synthetic_mixed\, exp_A–E.yaml
    ภาพสังเคราะห์ของแต่ละชุดสร้างจาก train ของชุดนั้นเท่านั้น (ไม่รั่วไป val)

โหมด "final" : ใช้ทุกภาพเทรน สำหรับโมเดลส่งจริง
    AUCC\data\final\    train\, train_recolor\, synthetic_same\, synthetic_mixed\, exp_FINAL.yaml

train_recolor : เปลี่ยนสีโน้ตในภาพจริงของ train (เฉพาะ train ไม่แตะ valid) เป็นสีอื่นใน NOTE_COLORS
                ของ extract_and_augment_seeds.py พื้นหลังและ label เดิมไม่เปลี่ยน (42 ภาพ -> ~210 ภาพ)
test_real     : (สเปก v2) ชุดทดสอบภาพบอร์ดจริง ~120 ภาพ (6 สภาพ x 20) จาก AUCC\data\test_real
                ที่สร้างด้วย make_gt.py (images\, labels\ แบบ polygon, gt\*.json, test_meta.csv)
                ถูกคัดลอกเข้าทุกชุดเป็น test_real\ + ใส่ "test:" ใน yaml + ไฟล์รายชื่อภาพแยกสภาพ
                test_real\cond_<สภาพ>.txt (notebook เทรนใช้วัดผลแยกสภาพ) ไม่ใช้เทรนเด็ดขาด
                ถ้าไม่มี test_real แต่มี real_handwritten (แบบเดิม) จะใช้ real_handwritten แทน
valid_real    : (สเปก v2) ภาพบอร์ดจริงที่ถ่ายคนละรอบกับ test ใน AUCC\data\real_val (สร้างด้วย make_gt.py)
                โหมด final ใช้เป็น val แทน "val = train" เดิม ทำให้ early stopping / best.pt มีความหมาย
ตรวจรั่ว      : เทียบ MD5 ของภาพ train / val / test ถ้ามีภาพซ้ำข้ามชุดจะแจ้งเตือน
exp yaml      : A = จริง, B = จริง + same, C = จริง + mixed,
                D = จริง + recolor + same + mixed, E = จริง + recolor
                exp_FINAL = แบบ D (ถ้า notebook กำหนดแค่ A–D ต้องเพิ่ม E เอง)

ไฟล์ใน AUCC\data\original ไม่ถูกย้ายหรือแก้ไข (สคริปต์คัดลอกไปใช้)

ติดตั้ง:  pip install pillow numpy opencv-python pyyaml
รัน:      python scripts\data_pipeline\prepare_experiment.py   (รันจากโฟลเดอร์ไหนก็ได้)
อัปโหลด:  บีบอัดโฟลเดอร์ AUCC\data\final เป็น zip แล้วอัปโหลดไป Google Drive
"""

import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

# ======================= ตำแหน่งไฟล์ (อิงจากโฟลเดอร์สคริปต์) =======================
# โครงสร้าง:  AUCC\scripts\data_pipeline\<สคริปต์นี้>
#             AUCC\data\original\   (ภาพ + label ต้นฉบับ, data.yaml)
#             AUCC\data\final\      (ผลลัพธ์จาก prepare_experiment.py)
# ย้ายโฟลเดอร์ AUCC ไปเครื่องไหนก็รันได้ ไม่ต้องแก้ path
SCRIPT_DIR = Path(__file__).resolve().parent      # AUCC\scripts\data_pipeline
ROOT = SCRIPT_DIR.parents[1]                       # AUCC (สคริปต์อยู่ใน AUCC\scripts\data_pipeline)
DATA_DIR = ROOT / "data"                           # AUCC\data

BASE = DATA_DIR                         # โฟลเดอร์ทำงาน (seeds ชั่วคราวจะถูกล้างจากที่นี่)
DATA = DATA_DIR / "original"            # ภาพจริง + data.yaml (ไม่ถูกแก้ไข)
TRAIN = DATA / "train"
VALID = DATA / "valid"                  # ใช้ในโหมด holdout / final (ไม่มีก็ได้ในโหมด final)
OUT = DATA_DIR                          # ผลลัพธ์: AUCC\data\<ชื่อชุด> เช่น AUCC\data\final

# ======================= ตั้งค่าการทำงาน =======================

MODE = "final"                        # "holdout" = val จาก original\valid
                                        # "experiments" = หมุน val ตามรูปแบบ | "final" = เทรนส่งจริง
VAL_LAYOUTS = ["square", "grid", "circle"]   # รูปแบบที่จะหมุนเป็น val (ลดจำนวนได้)

KEEP_SEEDS = False      # False = ลบโฟลเดอร์ seeds หลังใช้เสร็จ (ไฟล์เยอะ ไม่ต้องอัปโหลด)
ASK_BEFORE_DELETE = True
SEED = 42

# --- train_recolor: เปลี่ยนสีโน้ตในภาพจริง ---
ADD_RECOLOR = True      # False = ไม่สร้าง train_recolor (exp_E จะไม่ถูกสร้าง)
INK_DARK = 0.6          # train_recolor: พิกเซลที่มืดกว่า INK_DARK x ความสว่างกลางของกระดาษ = หมึก/ลายมือ (ไม่เปลี่ยนสี)

# --- ชุดทดสอบ / validation ภาพบอร์ดจริง (สเปก v2) ---
REAL_TEST_DIR = DATA_DIR / "test_real"        # ผลจาก make_gt.py (ไม่มีโฟลเดอร์นี้ = ใช้ real_handwritten แบบเดิมถ้ามี)
REAL_VAL_DIR = DATA_DIR / "real_val"          # ผลจาก make_gt.py ภาพบอร์ดจริงคนละรอบถ่ายกับ test (ไม่มี = ข้าม)
REAL_HW_DIR = DATA_DIR / "real_handwritten"   # ชุดลายมือจริงแบบเดิม (ใช้เมื่อไม่มี test_real)
# ชุดทดสอบสังเคราะห์สำหรับ E2 (ผลเสริม; E2 หลักต้องเป็นภาพจริง): สภาพถ่ายเท่ากันทุกแบบ ป้ายสภาพ/ช่อง/หมึกจากตัวสร้าง
#   -> AUCC\data\test_<name> (images, labels, gt/*.json ผ่าน make_gt.py) zip ไปใช้ใน E1/E2 ได้เลย | None = ไม่สร้าง
#   ใช้ seed คนละค่ากับชุดเทรน (ภาพไม่ซ้ำ) แต่โน้ตตัดมาจากภาพชุดเดียวกับที่ใช้เทรน -> ใน paper บอกว่าเป็นผลเสริม
SYNTH_COND_TEST = dict(name="synth_cond", num=60, seed=2026)   # 60 ภาพ = 10 ภาพ x 6 สภาพ
SYNTH_TEST_DIR = DATA_DIR / "test_synth"      # ชุดลองระบบจาก make_gt (โน้ตสังเคราะห์บนบอร์ดจริง) ใช้เมื่อไม่มีสองชุดบน
HANDWRITTEN_ROLE = "test"   # "test" = ใส่เป็น test: วัดผลแยกตอนท้ายเท่านั้น (แนะนำ)
                            # "val"  = ใช้ชุดทดสอบเป็น val ด้วย (ไม่แนะนำในสเปก v2: ใช้ real_val แทน)
RECOLOR_GROW = 2        # ขยายขอบ polygon ออกกี่พิกเซล (label มักตีขอบในกว่ากระดาษจริงเล็กน้อย)
RIM_GROW = 6            # ตรวจพิกเซลสีเดิมที่ยังเหลือรอบโน้ตอีกกี่พิกเซล (ลบเส้นสีเดิมรอบขอบ)
# =======================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LEGACY = ["seeds", "seeds_augmented", "synthetic_same", "synthetic_same_preview",
          "synthetic_mixed", "synthetic_mixed_preview"]


# ---------------- เครื่องมือ ----------------
def load_names():
    d = yaml.safe_load((DATA / "data.yaml").read_text(encoding="utf-8")) or {}
    names = d.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return list(names)


def list_images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS) if folder.exists() else []


def copy_pairs(imgs, src_root, dst_root):
    """คัดลอกภาพ + label คู่กัน"""
    (dst_root / "images").mkdir(parents=True, exist_ok=True)
    (dst_root / "labels").mkdir(parents=True, exist_ok=True)
    for img in imgs:
        shutil.copy2(img, dst_root / "images" / img.name)
        lbl = src_root / "labels" / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy2(lbl, dst_root / "labels" / lbl.name)


def count_classes(label_dir):
    cls = Counter()
    for lbl in label_dir.glob("*.txt"):
        for line in lbl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cls[int(line.split()[0])] += 1
    return cls


def restore_old_valid():
    """สคริปต์เวอร์ชันก่อนย้ายภาพไป data\\valid -> ย้ายกลับเข้า train ให้ครบ"""
    old = DATA / "valid" / "images"
    if not old.exists():
        return
    moved = 0
    for img in list_images(old):
        shutil.move(str(img), TRAIN / "images" / img.name)
        lbl = DATA / "valid" / "labels" / (img.stem + ".txt")
        if lbl.exists():
            shutil.move(str(lbl), TRAIN / "labels" / lbl.name)
        moved += 1
    shutil.rmtree(DATA / "valid", ignore_errors=True)
    for c in DATA.rglob("*.cache"):
        c.unlink()
    if moved:
        print(f"    ย้ายภาพจาก data\\valid (เวอร์ชันเก่า) กลับเข้า train {moved} ภาพ")


# ---------------- ขั้น 1: ล้างของเก่า ----------------
def step_clean(fold_names):
    targets = [OUT / f for f in fold_names if (OUT / f).exists()]
    targets += [BASE / d for d in LEGACY if (BASE / d).exists()]
    targets += sorted(BASE.glob("exp_*.yaml"))
    if not targets:
        return
    print("\n[ขั้น 1] ลบผลลัพธ์เดิมต่อไปนี้:")
    for t in targets:
        print(f"    - {t.relative_to(BASE)}")
    if ASK_BEFORE_DELETE:
        ans = input("    ลบถาวร (กู้คืนไม่ได้)? พิมพ์ y เพื่อยืนยัน: ").strip().lower()
        if ans != "y":
            sys.exit("ยกเลิก")
    for t in targets:
        shutil.rmtree(t) if t.is_dir() else t.unlink()
    print("    ลบเรียบร้อย")


# ---------------- ขั้น 2: แบ่งข้อมูล ----------------
def step_split(fold_dir, val_layout, names):
    imgs = list_images(TRAIN / "images")
    vimgs = list_images(VALID / "images")
    if val_layout is None:                       # final: ใช้ทุกภาพ รวม valid
        copy_pairs(imgs, TRAIN, fold_dir / "train")
        copy_pairs(vimgs, VALID, fold_dir / "train")
        print(f"    train: {len(imgs) + len(vimgs)} ภาพ (ใช้ทั้งหมด)")
        return
    if val_layout == "__holdout__":
        if not vimgs:
            sys.exit(f"ไม่พบภาพใน {VALID / 'images'}")
        copy_pairs(imgs, TRAIN, fold_dir / "train")
        copy_pairs(vimgs, VALID, fold_dir / "valid")
        cls = count_classes(fold_dir / "valid" / "labels")
        missing = [n for i, n in enumerate(names) if not cls.get(i)]
        print(f"    train: {len(imgs)} ภาพ | valid: {len(vimgs)} ภาพ"
              + (f"   <-- val ไม่มีคลาส: {missing}" if missing else " (ครบทุกคลาส)"))
        return
    prefix = val_layout.lower() + "_"
    val = [p for p in imgs if p.name.lower().startswith(prefix)]
    tr = [p for p in imgs if p not in val]
    if not val:
        sys.exit(f"ไม่พบภาพที่ขึ้นต้นด้วย '{prefix}'")
    copy_pairs(tr, TRAIN, fold_dir / "train")
    copy_pairs(val, TRAIN, fold_dir / "valid")

    cls = count_classes(fold_dir / "valid" / "labels")
    missing = [n for i, n in enumerate(names) if not cls.get(i)]
    print(f"    train: {len(tr)} ภาพ | valid: {len(val)} ภาพ"
          + (f"   <-- val ไม่มีคลาส: {missing}" if missing else " (ครบทุกคลาส)"))


# ---------------- ขั้น 3: สร้างภาพสังเคราะห์ ----------------
def make_synth_cond_test(fold_dir, sy):
    """สร้างชุดทดสอบ E2 สังเคราะห์ (ใช้ seeds_augmented ของชุดนี้) แล้วแปลงเป็น GT ด้วย make_gt.py"""
    c = SYNTH_COND_TEST
    print(f"[ขั้น 3.1] ชุดทดสอบสังเคราะห์แยกสภาพถ่าย {c['name']} ({c['num']} ภาพ, seed {c['seed']})")
    src = sy.main_test_set(c["name"], c["num"], c["seed"], "mixed", overwrite=True)
    if not src:
        return
    gt_dir = SCRIPT_DIR.parent / "ground_truth"
    sys.path.insert(0, str(gt_dir))
    import make_gt
    make_gt.AUTO_COLUMNS = False                       # ช่องมาจาก meta ของตัวสร้างอยู่แล้ว
    make_gt.run_job(Path(src), DATA_DIR / f"test_{c['name']}", True)
    print(f"    zip โฟลเดอร์ {DATA_DIR / ('test_' + c['name'])} ไปใช้เป็น TEST_ZIP ใน evaluate_E1_E4 (DATASET_NAME = test_{c['name']})")


def step_generate(fold_dir, names, ex, sy, fold_idx):
    random.seed(SEED + fold_idx)
    np.random.seed(SEED + fold_idx)
    names_map = {i: n for i, n in enumerate(names)}

    ex.BASE = sy.BASE = fold_dir                 # synthetic_* จะถูกสร้างในโฟลเดอร์ชุดนี้
    ex.INPUT_DIR = sy.INPUT_DIR = fold_dir / "train"
    ex.SEED_DIR = fold_dir / "seeds"
    ex.AUG_DIR = sy.SEED_DIR = fold_dir / "seeds_augmented"
    ex.load_class_names = lambda: {str(k): v for k, v in names_map.items()}
    sy.load_class_names = lambda: dict(names_map)

    ex.run_extract()
    ex.run_augment()
    if getattr(ex, "RECOLOR", False):
        ex.color_rng = random.Random(SEED + 1 + fold_idx)   # ผลแต่ละชุดไม่ขึ้นกับลำดับที่รัน
        ex.run_recolor()
    sy.main()
    if SYNTH_COND_TEST and fold_idx == 0:
        make_synth_cond_test(fold_dir, sy)

    if not KEEP_SEEDS:
        shutil.rmtree(fold_dir / "seeds", ignore_errors=True)
        shutil.rmtree(fold_dir / "seeds_augmented", ignore_errors=True)


# ---------------- ขั้น 3.5: train_recolor ----------------
def step_recolor(fold_dir, ex, fold_idx):
    """เปลี่ยนสีโน้ตในภาพจริงของ train ชุดนี้ -> train_recolor (ใช้ label เดิม)
    ข้ามภาพที่ไม่มี label หรือมีแต่ bbox เพราะจะทาสีทับพื้นหลัง"""
    import cv2
    from PIL import Image, ImageDraw, ImageOps

    src = fold_dir / "train"
    dst = fold_dir / "train_recolor"
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED + 100 + fold_idx)
    colors = list(ex.NOTE_COLORS)
    n_img, n_skip, per_color = 0, 0, Counter()
    k_grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RECOLOR_GROW + 1,) * 2) if RECOLOR_GROW else None
    k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RIM_GROW + 1,) * 2) if RIM_GROW else None

    for img_path in list_images(src / "images"):
        lbl = src / "labels" / (img_path.stem + ".txt")
        if not lbl.exists():
            n_skip += 1
            continue
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        W, H = img.size
        polys = []
        for line in lbl.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) >= 7:
                n = [float(x) for x in v[1:]]
                polys.append([(n[i] * W, n[i + 1] * H) for i in range(0, len(n) - 1, 2)])
        if not polys:
            n_skip += 1
            continue

        m = Image.new("L", (W, H), 0)
        for pts in polys:
            ImageDraw.Draw(m).polygon(pts, fill=255)
        core = np.array(m) > 0
        apply = core.copy()
        if k_grow is not None:
            apply = cv2.dilate(core.astype(np.uint8), k_grow) > 0
        rgb = np.array(img)
        hsv = np.array(img.convert("HSV")).astype(np.float64)
        # หมึก/ลายมือ = พิกเซลที่มืดกว่ากระดาษชัดเจน: ไม่เปลี่ยนสี และไม่ใช้คำนวณสีกระดาษ
        ink = core & (hsv[..., 2] < INK_DARK * np.median(hsv[..., 2][core]))
        apply &= ~ink
        core = core & ~ink
        src_color = ex.detect_color(hsv.astype(np.uint8), core)
        if k_rim is not None:
            # ขอบรอบโน้ตที่ยังเป็นสีเดิม (hue ใกล้ และสดพอ) ให้เปลี่ยนด้วย
            rim = (cv2.dilate(core.astype(np.uint8), k_rim) > 0) & ~apply
            h_med = np.median(hsv[..., 0][core])
            s_med = np.median(hsv[..., 1][core])
            dh = np.abs(hsv[..., 0] - h_med)
            dh = np.minimum(dh, 255 - dh) * 360 / 255
            apply |= rim & (dh < 25) & (hsv[..., 1] > 0.35 * s_med)

        for color in colors:
            if color == src_color:
                continue
            out = ex.recolor_array(rgb, core, apply, color, rng)
            name = f"{img_path.stem}_col-{color}"
            Image.fromarray(out).save(dst / "images" / f"{name}.jpg", quality=95)
            shutil.copy2(lbl, dst / "labels" / f"{name}.txt")
            n_img += 1
            per_color[color] += 1
    print(f"    train_recolor: {n_img} ภาพ (" + ", ".join(f"{c} {n}" for c, n in per_color.most_common()) + ")"
          + (f" | ข้าม {n_skip} ภาพ (ไม่มี label แบบ polygon)" if n_skip else ""))


# ---------------- ขั้น 4: yaml ----------------
# ---------------- ขั้น 3.6: ชุดทดสอบโน้ตลายมือจริง ----------------
def test_source():
    """(โฟลเดอร์ต้นทาง, ชื่อโฟลเดอร์ในชุด) ของชุดทดสอบ: test_real (สเปก v2) หรือ real_handwritten (เดิม)"""
    if REAL_TEST_DIR.exists():
        return REAL_TEST_DIR, "test_real"
    if REAL_HW_DIR.exists():
        return REAL_HW_DIR, "test_handwritten"
    if SYNTH_TEST_DIR.exists():                 # ชั่วคราว: ยังไม่มีภาพโน้ตจริง ใช้ชุดสังเคราะห์ 15 ภาพแทน
        print("    !! ยังไม่มี test_real: ใช้ test_synth (โน้ตสังเคราะห์) เป็นชุดทดสอบชั่วคราว ไม่ใช่ผลตามสเปก")
        return SYNTH_TEST_DIR, "test_synth"
    return None, None


def _md5(path):
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def step_real(fold_dir, ex, src_dir, dst_name):
    """คัดลอกภาพจริงที่มี label (test_real / real_val / real_handwritten) -> <ชุด>/<dst_name> คืนจำนวนภาพ
    ถ้ามี test_meta.csv (จาก make_gt.py) จะคัดลอกไปด้วย และเขียน cond_<สภาพ>.txt ไว้วัดผลแยกสภาพ"""
    import csv
    dst = fold_dir / dst_name
    n = copy_real(fold_dir, ex, src_dir, dst)
    for extra in ["test_meta.csv", "notes_gt.csv", "gt"]:
        if (src_dir / extra).is_file():
            shutil.copy2(src_dir / extra, dst / extra)
        elif (src_dir / extra).is_dir():
            shutil.copytree(src_dir / extra, dst / extra, dirs_exist_ok=True)
    meta = dst / "test_meta.csv"
    if n and meta.exists():
        have = {p.stem: p.name for p in list_images(dst / "images")}
        by_cond = {}
        for r in csv.DictReader(meta.open(encoding="utf-8")):
            if r.get("image_id") in have:
                by_cond.setdefault(r.get("condition") or "unknown", []).append(have[r["image_id"]])
        for c, files in sorted(by_cond.items()):
            (dst / f"cond_{c}.txt").write_text(
                "\n".join(f"./images/{f}" for f in sorted(files)) + "\n", encoding="utf-8")   # ./ = โฟลเดอร์ของไฟล์ txt
        print("    แยกสภาพ: " + ", ".join(f"{c} {len(v)}" for c, v in sorted(by_cond.items()))
              + "  (เป้าหมายสเปก v2: 6 สภาพ x 20 ภาพ)")
    return n


def check_leak(fold_dir, parts):
    """เตือนถ้ามีภาพเดียวกัน (MD5 ตรงกัน) อยู่ข้ามชุด train / val / test"""
    seen = {}
    for name in parts:
        for img in list_images(fold_dir / name / "images"):
            seen.setdefault(_md5(img), set()).add(name)
    dup = [v for v in seen.values() if len(v) > 1]
    if dup:
        print(f"    !! พบภาพซ้ำข้ามชุด {len(dup)} ภาพ เช่น {sorted(dup[0])} -> ข้อมูลรั่ว ต้องเอาออกก่อนเทรน")
    else:
        print(f"    ตรวจรั่ว: ไม่พบภาพซ้ำข้ามชุด ({', '.join(parts)})")


def copy_real(fold_dir, ex, src_dir, dst):
    """คัดลอกภาพ + label YOLO จาก src_dir (รองรับ images/labels หรือ export Roboflow) คืนจำนวนภาพ"""
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    train_stems = {p.stem for p in list_images(TRAIN / "images")}
    n, n_nolabel, leak = 0, 0, []
    for img in sorted(p for p in src_dir.rglob("*") if p.suffix.lower() in IMG_EXTS
                      and "gt" not in p.relative_to(src_dir).parts):
        fmt, lbl = ex.find_label(img)
        if fmt != "yolo":
            n_nolabel += 1
            continue
        if img.stem in train_stems:
            leak.append(img.name)
        shutil.copy2(img, dst / "images" / img.name)
        shutil.copy2(lbl, dst / "labels" / f"{img.stem}.txt")
        n += 1
    cls = count_classes(dst / "labels")
    n_box = sum(1 for f in (dst / "labels").glob("*.txt") for l in f.read_text().splitlines() if len(l.split()) == 5)
    print(f"    {dst.name}: {n} ภาพ, โน้ต {sum(cls.values())} ใบ"
          + (f" | ข้าม {n_nolabel} ภาพที่ไม่มี label YOLO" if n_nolabel else ""))
    if n_box:
        print(f"    !! มี label แบบกรอบสี่เหลี่ยม (ไม่ใช่ polygon) {n_box} ใบ: วัด Mask IoU ไม่ได้ ต้องตีเป็น polygon")
    if leak:
        print(f"    !! ภาพ {len(leak)} ภาพมีชื่อซ้ำกับ train (ข้อมูลรั่ว) เช่น {leak[:3]}")
    if n and n < 20:
        print("    * แนะนำอย่างน้อย 20 ภาพ เพื่อให้ผลวัดเชื่อถือได้")
    return n


def write_yaml(path, train, val, names, comment, test=None):
    cfg = {"path": path.parent.as_posix(), "train": train, "val": val}
    if test:
        cfg["test"] = test
    cfg.update(nc=len(names), names=names)
    path.write_text(f"# {comment}\n" + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")


def step_yaml(fold_dir, val_layout, names, n_hw=0, test_name="test_handwritten", n_val=0):
    rc = ["train_recolor/images"] if ADD_RECOLOR else []
    test = f"{test_name}/images" if n_hw else None
    hw_val = bool(test) and HANDWRITTEN_ROLE == "val"
    tdesc = "บอร์ดจริง (test_real)" if test_name == "test_real" else "โน้ตลายมือจริง"
    if val_layout is None:
        val = test if hw_val else ("valid_real/images" if n_val else "train/images")
        vdesc = (f"val = {tdesc}" if hw_val else "val = บอร์ดจริงแยกรอบถ่าย (valid_real)" if n_val
                 else "val ชี้ไปที่ train จึงไม่ใช่การวัดผลจริง (ใส่ภาพใน data\\real_val เพื่อแก้)")
        write_yaml(fold_dir / "exp_FINAL.yaml",
                   ["train/images"] + rc + ["synthetic_same/images", "synthetic_mixed/images"],
                   val, names, "exp_FINAL: ข้อมูลทั้งหมด (แบบ D) | " + vdesc + (f" | test = {tdesc}" if test else ""),
                   test=test)
        print("    สร้าง exp_FINAL.yaml")
        return
    if val_layout == "__holdout__":
        val_layout = "holdout (original\\valid)"
    sets = {
        "A": (["train/images"], "ภาพจริงอย่างเดียว"),
        "B": (["train/images", "synthetic_same/images"], "จริง + same"),
        "C": (["train/images", "synthetic_mixed/images"], "จริง + mixed"),
        "D": (["train/images"] + rc + ["synthetic_same/images", "synthetic_mixed/images"],
              "จริง + recolor + ทั้งสองแบบ" if rc else "จริง + ทั้งสองแบบ"),
    }
    if rc:
        sets["E"] = (["train/images"] + rc, "จริง + recolor")
    for k, (train, desc) in sets.items():
        write_yaml(fold_dir / f"exp_{k}.yaml", train, test if hw_val else "valid/images", names,
                   f"exp_{k}: {desc} | val = {tdesc if hw_val else val_layout}"
                   + (f" | test = {tdesc}" if test else ""), test=test)
    print(f"    สร้าง exp_A.yaml – exp_{'E' if rc else 'D'}.yaml")


# ---------------- main ----------------
def main():
    if MODE not in ("holdout", "experiments", "final"):
        sys.exit("MODE ต้องเป็น 'holdout', 'experiments' หรือ 'final'")
    if not (TRAIN / "images").exists():
        sys.exit(f"ไม่พบ {TRAIN / 'images'}")

    names = load_names()
    print(f"คลาสจาก data.yaml ({len(names)}): {names}")
    if DATA.name == "data" and MODE == "experiments":
        restore_old_valid()                       # เฉพาะข้อมูลชุดเก่าที่เคยถูกย้าย

    if MODE == "final":
        folds = [(None, "final")]
    elif MODE == "holdout":
        folds = [("__holdout__", "holdout")]
    else:
        folds = [(v, v) for v in VAL_LAYOUTS]
    step_clean([f for _, f in folds])

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import extract_and_augment_seeds as ex
    import synthetic_overlap_seeds as sy

    for i, (val_layout, fold_name) in enumerate(folds):
        fold_dir = OUT / fold_name
        title = ("final (ทุกภาพ)" if val_layout is None else
                 "holdout (val = original\\valid)" if val_layout == "__holdout__" else f"val = {val_layout}")
        print(f"\n================ ชุด {i + 1}/{len(folds)}: {title} ================")
        print("[ขั้น 2] แบ่งข้อมูล")
        step_split(fold_dir, val_layout, names)
        print("[ขั้น 3] แยกเมล็ด + สร้างภาพสังเคราะห์")
        step_generate(fold_dir, names, ex, sy, i)
        if ADD_RECOLOR:
            print("[ขั้น 3.5] เปลี่ยนสีโน้ตในภาพจริง (train_recolor)")
            step_recolor(fold_dir, ex, i)
        n_hw, n_val = 0, 0
        src, test_name = test_source()
        if src:
            print(f"[ขั้น 3.6] ชุดทดสอบภาพจริง ({test_name})")
            n_hw = step_real(fold_dir, ex, src, test_name)
        if val_layout is None and REAL_VAL_DIR.exists():
            print("[ขั้น 3.7] validation ภาพบอร์ดจริง (valid_real)")
            n_val = step_real(fold_dir, ex, REAL_VAL_DIR, "valid_real")
        parts = ["train"] + [d for d in ("valid", "valid_real", test_name) if d and (fold_dir / d).exists()]
        check_leak(fold_dir, parts)
        print("[ขั้น 4] สร้าง yaml")
        step_yaml(fold_dir, val_layout, names, n_hw, test_name or "test_handwritten", n_val)

    print(f"\nเสร็จทุกขั้นตอน! ผลลัพธ์อยู่ที่ {OUT}")
    print("ก่อนอัปโหลด: เปิดดูโฟลเดอร์ synthetic_*_preview ในแต่ละชุดสัก 10–20 ภาพ")
    print("อัปโหลด: บีบอัดโฟลเดอร์ของชุดที่ต้องการ (เช่น data\\final) เป็น zip แล้วอัปโหลดไป Google Drive")


if __name__ == "__main__":
    main()
