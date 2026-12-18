r"""
ขั้นที่ 1 : แยกเมล็ดออกทีละเมล็ด จาก polygon ที่ label ไว้ใน AUCC\data\original
            บันทึกเป็น PNG พื้นหลังโปร่งใส (ตัดพื้นหลังตามเส้น label แบบแม่นยำ)
ขั้นที่ 2 : augment เมล็ด (เฉพาะเรขาคณิต ไม่ยุ่งกับ สี / แสง / เงา)
            รักษาพื้นหลังโปร่งใสไว้ นำไปวางซ้อนในสคริปต์สังเคราะห์ต่อได้ทันที
ขั้นที่ 3 : เปลี่ยนสี sticky note เป็น 6 สียอดนิยม (เหลือง ชมพู เขียว ฟ้า ส้ม ม่วง)
            หาสีเดิมของโน้ตให้อัตโนมัติ แล้วสร้างอีก 5 สีที่เหลือ
            คงความสว่างของแต่ละพิกเซลตามสัดส่วน รอยยับและเงาบนกระดาษจึงยังอยู่
            ไฟล์อยู่ในโฟลเดอร์ class เดิม (label ยังเป็น class เดิม) ชื่อไฟล์มีสีกำกับ เช่น ..._col-blue.png
ข้อความ   : (ขั้นที่ 2–3) เขียนข้อความ/ลายมือสุ่มลงบนโน้ตทุกภาพที่สร้าง เพื่อให้โมเดลยังเจอโน้ตที่มีลายมือ
            สุ่มความหนาแน่น (ว่าง / นิดหน่อย / กลาง ๆ / เต็มแผ่น),
            หมึกปากกาสีน้ำตราม้า น้ำเงิน / แดง / ดำ (+ mixed = หลายสีในใบเดียว) ตามสเปก v2
            ชื่อไฟล์มีสีหมึกกำกับ เช่น ..._ink-blue.png (_ink-none = โน้ตว่าง)
            ฟอนต์ไทย-อังกฤษ (รวมฟอนต์ลายมือใน AUCC\data\fonts), ขนาด, เอียง และให้บางคำล้นขอบกระดาษ
            ลำดับ: เปลี่ยนสีกระดาษ -> เขียนข้อความ -> หมุน/เฉือน/ย่อขยาย
            (ข้อความจึงบิดไปพร้อมโน้ต ส่วนสีหมึกไม่ถูกเปลี่ยนตามสีกระดาษ)

รองรับ label (ตรวจให้อัตโนมัติ):
  - YOLO segmentation (.txt)  วางคู่กับภาพ หรือแยก images/ กับ labels/
  - LabelMe (.json)           วางคู่กับภาพ

ผลลัพธ์ (แยกโฟลเดอร์ตาม class):
  AUCC\data\seeds\<class>\<ชื่อภาพ>_seed001.png
  AUCC\data\seeds_augmented\<class>\<ชื่อภาพ>_seed001_aug1_rotate_ink-blue.png
  AUCC\data\seeds_augmented\<class>\<ชื่อภาพ>_seed001_col-blue_ink-red.png  (ขั้นที่ 3)
  AUCC\data\seeds_augmented\<class>\<ชื่อภาพ>_seed001_col-blue_aug1_scale_ink-mixed.png

หมายเหตุ: โปรแกรมดูภาพบางตัวแสดงส่วนโปร่งใสเป็นสีดำหรือลายตาราง ไม่ใช่ข้อผิดพลาด

ติดตั้ง:  pip install pillow numpy pyyaml
รัน:      python scripts\data_pipeline\extract_and_augment_seeds.py   (รันจากโฟลเดอร์ไหนก็ได้)
"""

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw

# ======================= ตำแหน่งไฟล์ (อิงจากโฟลเดอร์สคริปต์) =======================
# โครงสร้าง:  AUCC\scripts\data_pipeline\<สคริปต์นี้>
#             AUCC\data\original\   (ภาพ + label ต้นฉบับ, data.yaml)
#             AUCC\data\final\      (ผลลัพธ์จาก prepare_experiment.py)
# ย้ายโฟลเดอร์ AUCC ไปเครื่องไหนก็รันได้ ไม่ต้องแก้ path
SCRIPT_DIR = Path(__file__).resolve().parent      # AUCC\scripts\data_pipeline
ROOT = SCRIPT_DIR.parents[1]                       # AUCC (สคริปต์อยู่ใน AUCC\scripts\data_pipeline)
DATA_DIR = ROOT / "data"                           # AUCC\data

BASE = DATA_DIR                         # โฟลเดอร์ทำงาน (prepare_experiment.py จะเปลี่ยนค่านี้เอง)
INPUT_DIR = DATA_DIR / "original"       # ภาพ + label ต้นฉบับ
SEED_DIR = DATA_DIR / "seeds"           # เมล็ดที่แยกออกมา
AUG_DIR = DATA_DIR / "seeds_augmented"  # เมล็ดหลัง augment

# ======================= ตั้งค่าการทำงาน =======================

RUN_EXTRACT = True     # ทำขั้นที่ 1
RUN_AUGMENT = True     # ทำขั้นที่ 2 (และขั้นที่ 3 ถ้า RECOLOR = True)

# --- ขั้นที่ 1: แยกเมล็ด ---
MARGIN = 0.10              # ระยะขอบโปร่งใสรอบเมล็ด (สัดส่วน)
MIN_SEED_AREA = 50         # polygon เล็กกว่านี้ (ตารางพิกเซล) ข้าม
SKIP_EDGE_SEEDS = True     # ข้ามเมล็ดที่ถูกขอบภาพตัด (เมล็ดไม่เต็ม เอาไปวางกลางภาพจะดูไม่เป็นธรรมชาติ)
EDGE_TOL = 2               # ห่างขอบภาพไม่เกินกี่พิกเซล ถือว่าโดนขอบตัด

# --- ขั้นที่ 2: augment ---
COPY_ORIGINAL = True       # คัดลอกเมล็ดต้นฉบับไปด้วย
ROTATE_90 = False          # หมุนครบ 90, 180, 270 องศา: ปิดตามสเปก v2 (โน้ตติดบอร์ดในทิศปกติ ข้อความไม่กลับหัว)
AUG_PER_SEED = 5           # จำนวนภาพสุ่ม augment เพิ่มต่อเมล็ด (0 = ไม่สุ่ม)
ROTATE_RANGE = (-15, 15)   # มุมหมุนแบบสุ่ม (สเปก v2: เอียงได้ แต่ไม่กลับหัว เดิม 0–360)
SCALE_RANGE = (0.8, 1.2)   # ย่อ/ขยาย
SHEAR_MAX = 0.15
SEED = 42

# --- ขั้นที่ 3: เปลี่ยนสี sticky note ---
RECOLOR = True             # False = ปิดการเปลี่ยนสี
NOTE_COLORS = {            # ชื่อสี: RGB อ้างอิงของกระดาษ (เพิ่ม/ลบ/แก้ได้)
    "yellow": (255, 236, 110),
    "pink":   (255, 140, 195),
    "green":  (190, 232, 105),
    "blue":   (130, 200, 240),
    "orange": (255, 160, 75),
    "purple": (190, 160, 235),
}
AUG_PER_COLOR = 2          # ภาพสุ่ม augment (เรขาคณิต) เพิ่มต่อ 1 สี
COLOR_JITTER = 0.06        # สุ่มความสว่าง/ความสดของสีใหม่ ± สัดส่วนนี้
HUE_JITTER = 4             # สุ่มเลื่อน hue ± องศา

# --- ข้อความ / ลายมือบนโน้ต ---
ADD_TEXT = True            # False = โน้ตว่างทั้งหมด (แบบเดิม)
# ข้อความบนโน้ต = ชื่องาน (task) สั้น ๆ แบบ kanban จริง ไม่เขียนยาว (ผู้ใช้กำหนด 10 ธ.ค.) เช่น "Task 01 - ทำหน้า Login"
TEXT_DENSITY = {           # สัดส่วนรูปแบบข้อความ (รวมไม่ต้องเท่ากับ 1 จะถูกปรับให้เอง)
    "blank":     0.15,     # โน้ตว่าง
    "task":      0.55,     # ชื่องานสั้น 1 บรรทัด (ยาวเกินกว้างโน้ตจะตัดเป็น 2 บรรทัด) ตัวใหญ่
    "task_meta": 0.30,     # ชื่องาน + บรรทัดเล็กอีก 1 บรรทัด (รหัสงาน / ชื่อคน / วันที่)
}
TASK_ID_PROB = 0.4         # โอกาสขึ้นต้นด้วยรหัสงาน เช่น "Task 03 — ..." / "#12 ..."
# สเปก v2: ใช้เฉพาะปากกาสีน้ำตราม้า (Horse) หมึก น้ำเงิน / แดง / ดำ (ไม่มีปากกาเมจิกแล้ว)
INKS = {                   # ชื่อ: (สี RGB, ความหนาเส้นเพิ่ม, น้ำหนักการสุ่ม) ปรับน้ำหนักตามการใช้งานจริงของทีมได้
    "blue":   ((35, 55, 150), 0, 1 / 3),
    "red":    ((190, 35, 45), 0, 1 / 3),
    "black":  ((30, 30, 35), 0, 1 / 3),
}
# ค่าสีข้างบนเป็นค่าประมาณ ถ้ามีภาพถ่ายลายมือจริง ให้วางใน data\ink_samples\blue, \red, \black
# (ภาพโน้ตที่เขียนด้วยหมึกสีนั้นสีเดียว ถ่ายใกล้ ๆ กี่ภาพก็ได้) สคริปต์จะวัดสีหมึกจริงมาแทนให้เอง
INK_SAMPLE_DIR = DATA_DIR / "ink_samples"
INK_STROKE = (0, 1)        # ความหนาเส้นเพิ่ม (สุ่มในช่วงนี้) ปากกาสีน้ำหัวกลางเส้นหนากว่าฟอนต์เล็กน้อย
INK_MIXED_PROB = 0.12      # โอกาสที่โน้ต 1 ใบเขียนหลายสีหมึก (ป้ายกำกับ "mixed" ไม่ใช่สีหมึกที่ 4)
FONT_DIR = DATA_DIR / "fonts"   # ใส่ไฟล์ .ttf/.otf เพิ่มได้ (แนะนำฟอนต์ลายมือไทย เช่น Itim, Mali, Sriracha)
USE_SYSTEM_FONTS = True    # ใช้ฟอนต์ของ Windows ด้วย (Tahoma, Leelawadee UI, Segoe Print, Ink Free ฯลฯ ถ้ามี)
THAI_RATIO = 0.6           # โอกาสที่ข้อความเป็นภาษาไทย (ที่เหลือเป็นอังกฤษ)
TEXT_TILT = 8              # ข้อความเอียงสุ่ม ± องศา
OVERFLOW_PROB = 0.0        # ข้อความสั้นจึงไม่ล้นขอบ (เดิม 0.15)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# =======================================================

random.seed(SEED)


# ================= อ่าน label =================
def find_label(img_path):
    js = img_path.with_suffix(".json")
    if js.exists():
        return "labelme", js
    txt = img_path.with_suffix(".txt")
    if txt.exists():
        return "yolo", txt
    parts = list(img_path.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
        cand = Path(*parts).with_suffix(".txt")
        if cand.exists():
            return "yolo", cand
    return None, None


def read_yolo(path, w, h):
    objs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) == 5:  # bbox -> polygon
            xc, yc, bw, bh = (float(x) for x in v[1:])
            x1, y1, x2, y2 = (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h
            objs.append((v[0], [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]))
        elif len(v) >= 7:
            n = [float(x) for x in v[1:]]
            objs.append((v[0], [(n[i] * w, n[i + 1] * h) for i in range(0, len(n) - 1, 2)]))
    return objs


def read_labelme(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    objs = []
    for shp in data.get("shapes", []):
        st = shp.get("shape_type") or "polygon"
        pts = [tuple(p) for p in shp.get("points", [])]
        if st == "rectangle" and len(pts) == 2:
            (x1, y1), (x2, y2) = pts
            pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        elif st != "polygon" or len(pts) < 3:
            continue
        objs.append((shp.get("label", "unknown"), pts))
    return objs


def load_class_names():
    """อ่านชื่อ class จาก classes.txt หรือ data.yaml (ถ้ามี) สำหรับ YOLO"""
    for p in list(INPUT_DIR.rglob("classes.txt")) + list(BASE.glob("classes.txt")):
        lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        return {str(i): n for i, n in enumerate(lines)}
    for p in list(INPUT_DIR.rglob("*.y*ml")) + list(BASE.glob("*.y*ml")):
        try:
            import yaml
            names = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("names")
        except Exception:
            names = None
        if isinstance(names, list):
            return {str(i): n for i, n in enumerate(names)}
        if isinstance(names, dict):
            return {str(k): v for k, v in names.items()}
    return {}


def safe_name(s):
    return re.sub(r'[\\/:*?"<>|]', "_", str(s)).strip() or "unknown"


def poly_area(pts):
    n = len(pts)
    return abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
                   for i in range(n))) / 2


# ================= ขั้นที่ 1: แยกเมล็ด =================
def extract_seed(img, pts):
    """ตัดเมล็ดตามเส้น polygon -> RGBA พื้นหลังโปร่งใส
    กรอบเป็นจัตุรัสขนาดเท่าเส้นทแยง เพื่อให้หมุนได้รอบตัวโดยไม่หลุดขอบ"""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    side = max(8, int(math.ceil(diag * (1 + 2 * MARGIN))))
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))

    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    W, H = img.size
    sx1, sy1 = max(left, 0), max(top, 0)
    sx2, sy2 = min(left + side, W), min(top + side, H)
    if sx2 > sx1 and sy2 > sy1:
        canvas.paste(img.crop((sx1, sy1, sx2, sy2)), (sx1 - left, sy1 - top))

    mask = Image.new("L", (side, side), 0)
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in pts], fill=255)
    # ส่วนที่อยู่นอกภาพจริงต้องโปร่งใสเสมอ
    inside = Image.new("L", (side, side), 0)
    if sx2 > sx1 and sy2 > sy1:
        inside.paste(255, (sx1 - left, sy1 - top, sx2 - left, sy2 - top))
    mask = Image.fromarray(np.minimum(np.array(mask), np.array(inside)))
    return clean_rgba(canvas.convert("RGBA"), mask)


def clean_rgba(rgba, alpha):
    """ใส่ alpha แบบขอบคม (0 หรือ 255) และล้างสีของพิกเซลโปร่งใสเป็น 0
    เพื่อไม่ให้มีสีพื้นหลังเดิมหลงเหลือ"""
    a = np.array(alpha) > 127
    arr = np.array(rgba)
    arr[~a] = 0
    arr[..., 3] = a * 255
    return Image.fromarray(arr, "RGBA")


def run_extract():
    if not INPUT_DIR.exists():
        print(f"ไม่พบโฟลเดอร์: {INPUT_DIR}")
        return
    class_names = load_class_names()
    images = [p for p in INPUT_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS]
    print(f"[ขั้นที่ 1] พบภาพ {len(images)} ไฟล์")

    n_seed, n_nolabel, n_edge, per_class = 0, 0, 0, {}
    for img_path in images:
        fmt, lbl = find_label(img_path)
        if fmt is None:
            n_nolabel += 1
            continue
        try:
            img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        except Exception as e:
            print(f"ข้ามไฟล์ {img_path.name}: {e}")
            continue
        w, h = img.size
        objs = read_yolo(lbl, w, h) if fmt == "yolo" else read_labelme(lbl)

        for idx, (cls, pts) in enumerate(objs, start=1):
            if poly_area(pts) < MIN_SEED_AREA:
                continue
            if SKIP_EDGE_SEEDS:
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                if (min(xs) <= EDGE_TOL or min(ys) <= EDGE_TOL or
                        max(xs) >= w - EDGE_TOL or max(ys) >= h - EDGE_TOL):
                    n_edge += 1
                    continue
            cname = safe_name(class_names.get(str(cls), cls))
            out_dir = SEED_DIR / cname
            out_dir.mkdir(parents=True, exist_ok=True)
            extract_seed(img, pts).save(out_dir / f"{img_path.stem}_seed{idx:03d}.png")
            n_seed += 1
            per_class[cname] = per_class.get(cname, 0) + 1

    print(f"[ขั้นที่ 1] แยกได้ {n_seed} เมล็ด -> {SEED_DIR}")
    for c, n in sorted(per_class.items()):
        print(f"    {c}: {n}")
    if n_edge:
        print(f"    * เมล็ดที่ถูกขอบภาพตัด (ข้าม): {n_edge} เมล็ด")
    if n_nolabel:
        print(f"    * ภาพที่ไม่พบ label (ข้าม): {n_nolabel} ไฟล์")


# ================= เปลี่ยนสี (ใช้ร่วมกับ prepare_experiment.py) =================
color_rng = random.Random(SEED + 1)      # แยกจาก random หลัก ผลของขั้นที่ 1–2 จึงไม่เปลี่ยน


def _rgb_to_hsv(rgb):
    """RGB (0–255) -> (h องศา, s 0–1, v 0–1)"""
    h, s, v = Image.new("RGB", (1, 1), tuple(int(c) for c in rgb)).convert("HSV").getpixel((0, 0))
    return h * 360 / 255, s / 255, v / 255



def note_hsv():
    """HSV อ้างอิงของแต่ละสี (คำนวณใหม่ทุกครั้ง เผื่อแก้ NOTE_COLORS ระหว่างรัน)"""
    return {k: _rgb_to_hsv(v) for k, v in NOTE_COLORS.items()}


def hue_dist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def detect_color(hsv_arr, mask):
    """หาสีโน้ตจาก hue เฉลี่ย (median) ของพิกเซลที่สดพอในบริเวณ mask
    hsv_arr = ภาพ HSV ของ PIL (0–255) เป็น numpy, mask = bool"""
    px = hsv_arr[mask]
    if len(px) == 0:
        return None
    # ตัดพิกเซลหมึก/ลายมือออก (มืดกว่าเนื้อกระดาษชัดเจน) ใช้เฉพาะพื้นกระดาษหาสี
    paper = px[:, 2] >= 0.6 * np.median(px[:, 2])
    if paper.sum() > 20:
        px = px[paper]
    sat = px[:, 1] > 40
    if sat.sum() > 20:
        px = px[sat]
    # hue วนเป็นวง ใช้ค่าเฉลี่ยเชิงมุม
    ang = px[:, 0].astype(np.float64) * 2 * np.pi / 255
    h = math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360
    return min(note_hsv().items(), key=lambda kv: hue_dist(h, kv[1][0]))[0]


def recolor_array(rgb, core, apply_mask, target, rng=None):
    """เปลี่ยนสีพิกเซลใน apply_mask ให้เป็นสี target
    core = บริเวณเนื้อโน้ต ใช้หาค่ากลางของความสด/ความสว่าง
    ความสว่างและความสดของแต่ละพิกเซลเทียบกับค่ากลาง ถูกคงไว้ตามสัดส่วน (รอยยับ/เงายังอยู่)
    rgb = numpy uint8 (H, W, 3) คืนค่าเป็น numpy uint8 ใหม่"""
    rng = rng or color_rng
    hsv = np.array(Image.fromarray(rgb, "RGB").convert("HSV")).astype(np.float64)
    if core.sum() == 0:
        return rgb.copy()
    s_med = max(np.median(hsv[..., 1][core]), 1.0)
    v_med = max(np.median(hsv[..., 2][core]), 1.0)

    th, ts, tv = note_hsv()[target]
    th = (th + rng.uniform(-HUE_JITTER, HUE_JITTER)) % 360
    ts = min(ts * (1 + rng.uniform(-COLOR_JITTER, COLOR_JITTER)), 1.0)
    tv = min(tv * (1 + rng.uniform(-COLOR_JITTER, COLOR_JITTER)), 1.0)

    out = hsv.copy()
    m = apply_mask
    out[..., 0][m] = th * 255 / 360
    out[..., 1][m] = np.clip(hsv[..., 1][m] / s_med * ts * 255, 0, 255)
    out[..., 2][m] = np.clip(hsv[..., 2][m] / v_med * tv * 255, 0, 255)
    return np.array(Image.fromarray(out.round().astype(np.uint8), "HSV").convert("RGB"))


def recolor_rgba(rgba, target, rng=None):
    """เปลี่ยนสีโน้ต PNG พื้นโปร่งใส (เปลี่ยนเฉพาะพิกเซลที่ไม่โปร่งใส)"""
    arr = np.array(rgba)
    mask = arr[..., 3] > 127
    rgb = recolor_array(np.ascontiguousarray(arr[..., :3]), mask, mask, target, rng)
    out = np.dstack([rgb, arr[..., 3]])
    return clean_rgba(Image.fromarray(out, "RGBA"), Image.fromarray(arr[..., 3]))


def run_recolor():
    """ขั้นที่ 3: ทำหลัง augment ทั้งหมด เพื่อให้ไฟล์ของขั้นที่ 2 เหมือนเดิมทุกไบต์"""
    seeds = [p for p in SEED_DIR.rglob("*.png")]
    print(f"[ขั้นที่ 3] เปลี่ยนสีโน้ต {len(seeds)} ภาพ เป็นสีอื่นจาก {list(NOTE_COLORS)}")
    n, per_src = 0, Counter()
    for p in seeds:
        img = Image.open(p).convert("RGBA")
        w, h = img.size
        arr = np.array(img)
        mask = arr[..., 3] > 127
        src = detect_color(np.array(img.convert("RGB").convert("HSV")), mask)
        per_src[src] += 1
        out_dir = AUG_DIR / p.parent.relative_to(SEED_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        for color in NOTE_COLORS:
            if color == src:
                continue
            rc = recolor_rgba(img, color)
            stem = f"{p.stem}_col-{color}"
            t = add_text(rc)
            t.save(out_dir / ink_tag(f"{stem}.png"))
            n += 1
            for i in range(AUG_PER_COLOR):
                ops = random.sample(OPS, k=random.randint(1, 3))
                name = f"{stem}_aug{i + 1}_" + "_".join(op.__name__[3:] for op in ops) + ".png"
                t = text_then_warp(rc, ops, w, h)
                t.save(out_dir / ink_tag(name))
                n += 1
    print("    สีเดิมที่ตรวจพบ: " + ", ".join(f"{k}: {v}" for k, v in sorted(per_src.items(), key=str)))
    print(f"[ขั้นที่ 3] สร้างภาพเปลี่ยนสี {n} ภาพ -> {AUG_DIR}")


# ================= เขียนข้อความ / ลายมือ =================
text_rng = random.Random(SEED + 2)       # แยกจาก random หลัก ตำแหน่ง/มุมของ augment จึงเหมือนเดิม

WORDS_TH = ["ประชุม", "ส่งงาน", "แก้บั๊ก", "ออกแบบ", "ทดสอบ", "ลูกค้า", "รายงาน", "สรุปผล", "เช็คอีเมล",
            "อัปเดต", "หน้าเว็บ", "ฐานข้อมูล", "เตรียมสไลด์", "นัดทีม", "โทรหา", "ซื้อของ", "ด่วน", "รอตรวจ",
            "เสร็จแล้ว", "แก้ไข", "วันจันทร์", "พรุ่งนี้", "งบประมาณ", "เอกสาร", "สัญญา", "แผนงาน", "ไอเดีย",
            "ทำต่อ", "เขียนโค้ด", "ล็อกอิน", "ระบบ", "หน้าแรก", "ติดตาม", "อนุมัติ", "นำเสนอ", "ส่งให้หัวหน้า"]
WORDS_EN = ["Fix", "bug", "login", "Deploy", "Test", "API", "UI", "Design", "Meeting", "Review", "Report",
            "Email", "client", "Update", "docs", "Refactor", "Sprint", "TODO", "Done", "Urgent!", "Call",
            "Database", "Backup", "Slides", "Budget", "Plan", "Idea", "Check", "Release", "v2.1", "QA",
            "Frontend", "Backend", "Mon", "Fri", "Deadline", "Sign-up", "Invoice", "Research", "Draft"]
EXTRAS = ["1.", "2.", "3.", "-", "*", "!!", "?", "12/5", "9:00", "x3", "->", "#14", "50%", "OK"]
# ชื่องานสั้น ๆ (2–4 คำ) แบบที่เขียนบนบอร์ด kanban
TASKS_TH = ["ทำหน้า Login", "แก้บั๊กหน้าแรก", "ออกแบบฐานข้อมูล", "ทดสอบระบบ", "เขียนรายงาน", "ประชุมลูกค้า",
            "เตรียมสไลด์", "อัปเดตเอกสาร", "ทำ API สมัครสมาชิก", "ตรวจโค้ด", "ส่งงานหัวหน้า", "ออกแบบหน้าจอ",
            "สรุปผลทดสอบ", "ติดตั้งเซิร์ฟเวอร์", "แก้ UI มือถือ", "ทำหน้าโปรไฟล์", "เชื่อมระบบชำระเงิน",
            "สำรองข้อมูล", "เก็บ requirement", "ทำ unit test", "ปรับความเร็วเว็บ", "ทำหน้า Dashboard",
            "แก้ไขสัญญา", "วางแผน Sprint", "รีวิวดีไซน์", "ส่งใบเสนอราคา", "ทำคู่มือผู้ใช้", "แก้ฟอร์มสมัคร"]
TASKS_EN = ["Login page", "Fix home bug", "Design DB", "Write tests", "API sign-up", "Code review",
            "Deploy v1.2", "Update docs", "Client meeting", "Profile page", "Fix mobile UI", "Payment API",
            "Setup server", "Sprint plan", "Dashboard UI", "Backup DB", "Refactor auth", "QA checklist",
            "Release notes", "Search bar", "Email alerts", "Fix logout", "Report draft", "User manual"]
TASK_META_TH = ["นัท", "พี่บี", "มิว", "ต้น", "ฝ้าย", "ภูมิ", "12/12", "ศุกร์นี้", "ด่วน!", "2 วัน", "รอตรวจ", "จันทร์"]
TASK_META_EN = ["Nat", "Bee", "Mew", "Ton", "Fri", "12/12", "Mon", "2d", "urgent", "@QA", "P1", "v1.2"]
SYSTEM_FONT_NAMES = ["tahoma.ttf", "tahomabd.ttf", "LeelawUI.ttf", "LeelaUIb.ttf", "leelawad.ttf",
                     "angsana.ttc", "ANGSA.TTF", "cordia.ttc", "CORDIA.TTF", "browa.ttc", "BROWA.TTF",
                     "segoepr.ttf", "segoesc.ttf", "Inkfree.ttf", "comic.ttf", "arial.ttf", "calibri.ttf"]
_FONTS = None


def _supports(font_path, ch):
    """ฟอนต์มีตัวอักษร ch จริงไหม (เทียบกับรูปของตัวที่ไม่มีในฟอนต์)"""
    try:
        from PIL import ImageFont
        f = ImageFont.truetype(str(font_path), 40)
        a, b = np.array(f.getmask(ch)), np.array(f.getmask("\uffff"))
        return a.size > 0 and (a.shape != b.shape or (a != b).any())
    except Exception:
        return False


def load_fonts():
    """คืน {"th": [ฟอนต์ที่มีภาษาไทย], "en": [ฟอนต์ภาษาอังกฤษ]}"""
    global _FONTS
    if _FONTS is not None:
        return _FONTS
    import os
    cands = sorted(FONT_DIR.glob("*.[ot]t[fc]")) if FONT_DIR.exists() else []
    if USE_SYSTEM_FONTS:
        dirs = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
                Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts"]
        for d in dirs:
            cands += [d / n for n in SYSTEM_FONT_NAMES if (d / n).exists()]
        if not cands:   # Linux / Colab
            for d in [Path("/usr/share/fonts")]:
                if d.exists():
                    cands += sorted(d.rglob("*.ttf"))[:40]
    th = [f for f in cands if _supports(f, "ก")]
    en = [f for f in cands if _supports(f, "A")]
    _FONTS = {"th": th, "en": en}
    print(f"    ฟอนต์สำหรับเขียนข้อความ: ไทย {len(th)} ตัว, อังกฤษ {len(en)} ตัว"
          + ("" if th else "  (!! ไม่พบฟอนต์ไทย ใส่ .ttf ใน " + str(FONT_DIR) + ")"))
    return _FONTS


def _phrase(rng, lang, n_words):
    words = WORDS_TH if lang == "th" else WORDS_EN
    out = [rng.choice(words) for _ in range(n_words)]
    if rng.random() < 0.25:
        out.insert(0 if rng.random() < 0.5 else len(out), rng.choice(EXTRAS))
    return " ".join(out)


def add_text(rgba, rng=None, density=None):
    """เขียนข้อความสุ่มลงบนโน้ต RGBA (เฉพาะบริเวณที่ไม่โปร่งใส) คืนภาพใหม่ (alpha เดิม)"""
    from PIL import ImageFont, ImageFilter
    rng = rng or text_rng
    add_text.last_ink = "none"                            # โน้ตว่าง = ไม่มีหมึก
    if not ADD_TEXT:
        return rgba
    if density is None:
        keys = list(TEXT_DENSITY)
        density = rng.choices(keys, weights=[TEXT_DENSITY[k] for k in keys])[0]
    if density == "blank":
        return rgba
    fonts = load_fonts()
    arr = np.array(rgba)
    note = arr[..., 3] > 127
    if note.sum() < 100:
        return rgba
    ys, xs = np.where(note)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    nw, nh = x1 - x0 + 1, y1 - y0 + 1

    lang = "th" if (fonts["th"] and rng.random() < THAI_RATIO) else "en"
    pool = fonts[lang] or fonts["th"] or fonts["en"]
    inks = calibrated_inks()
    names_ = list(inks)
    ink_name = rng.choices(names_, weights=[inks[k][2] for k in names_])[0]
    stroke = rng.randint(*INK_STROKE) + inks[ink_name][1]

    # ชื่องานสั้น + (ไม่บังคับ) รหัสงาน
    task = rng.choice(TASKS_TH if lang == "th" else TASKS_EN)
    if rng.random() < TASK_ID_PROB:
        n_ = rng.randint(1, 30)
        task = rng.choice([f"Task {n_:02d} - {task}", f"#{n_} {task}", f"{n_}. {task}"])
    font_path = rng.choice(pool) if pool else None

    def make_font(sz):
        try:
            return ImageFont.truetype(str(font_path), sz) if font_path else ImageFont.load_default(size=sz)
        except Exception:
            return ImageFont.load_default(size=sz)

    # ขนาดตัวอักษร: ใหญ่แบบเขียนชื่องานบนโน้ต แต่ไม่เกินกว้างโน้ต (ยาวไปตัดเป็น 2 บรรทัดที่ช่องว่าง)
    size = max(8, int(nw * rng.uniform(0.11, 0.17)))
    font = make_font(size)
    lines = [task]
    if font.getlength(task) > nw * 0.88 and " " in task:
        words = task.split(" ")
        cut = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
        lines = [" ".join(words[:cut]), " ".join(words[cut:])]
    while size > 8 and max(font.getlength(l) for l in lines) > nw * 0.85:
        size = int(size * 0.9)
        font = make_font(size)
    fonts_ = [font] * len(lines)
    if density == "task_meta":                           # บรรทัดเล็ก: รหัสงาน / ชื่อคน / วันที่
        lines.append(rng.choice(TASK_META_TH if lang == "th" else TASK_META_EN))
        fonts_.append(make_font(max(8, int(size * rng.uniform(0.6, 0.8)))))

    # สีหมึกต่อบรรทัด: ปกติใช้สีเดียวทั้งใบ, mixed = บางบรรทัดเปลี่ยนสี (ต้องมีอย่างน้อย 2 บรรทัด)
    line_inks = [ink_name] * len(lines)
    if len(lines) >= 2 and len(names_) >= 2 and rng.random() < INK_MIXED_PROB:
        other = rng.choice([k for k in names_ if k != ink_name])
        idx = rng.sample(range(len(lines)), k=rng.randint(1, max(1, len(lines) // 2)))
        for i in idx:
            line_inks[i] = other
    layers = {k: Image.new("L", rgba.size, 0) for k in set(line_inks)}
    line_h = size * rng.uniform(1.2, 1.5)
    total_h = line_h * len(lines)
    y = y0 + max(nh * 0.05, (nh - total_h) * rng.uniform(0.2, 0.6))
    for ln, ink_k, font in zip(lines, line_inks, fonts_):
        if rng.random() < OVERFLOW_PROB:                  # บรรทัดยาวล้นขอบ
            ln = ln + " " + _phrase(rng, lang, 3)
        free = max(0.04, 0.96 - font.getlength(ln) / nw)        # ไม่ให้ข้อความล้นขอบขวา
        x = x0 + nw * rng.uniform(0.04, min(0.18, free))
        ImageDraw.Draw(layers[ink_k]).text((x, y + rng.uniform(-0.08, 0.08) * size), ln, font=font, fill=255,
               stroke_width=stroke, stroke_fill=255)
        y += line_h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    angle = rng.uniform(-TEXT_TILT, TEXT_TILT)
    blur = rng.uniform(0.2, 0.7)
    strength = rng.uniform(0.8, 1.0)
    rgb = arr[..., :3].astype(np.float64)
    for ink_k, layer in layers.items():
        ink = tuple(np.clip(c + rng.uniform(-15, 15), 0, 255) for c in inks[ink_k][0])
        layer = layer.rotate(angle, resample=Image.BICUBIC, center=(cx, cy))
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
        a = np.array(layer).astype(np.float64) / 255 * strength
        a[~note] = 0                                      # ส่วนที่ล้นนอกโน้ตถูกตัดทิ้ง
        rgb = rgb * (1 - a[..., None]) + np.array(ink, np.float64) * a[..., None]
    arr[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[~note] = 0
    add_text.last_ink = "mixed" if len(layers) > 1 else ink_name
    return Image.fromarray(arr, "RGBA")


add_text.last_ink = "none"


def ink_tag(name):
    """ต่อท้ายชื่อไฟล์ด้วยสีหมึกของข้อความล่าสุด เช่น x.png -> x_ink-blue.png (synthetic อ่านไปใส่ metadata)"""
    p = Path(name)
    return f"{p.stem}_ink-{add_text.last_ink}{p.suffix}"


_INKS_CAL = None


def calibrated_inks():
    """INKS ที่ปรับสีจากภาพตัวอย่างหมึกจริงใน INK_SAMPLE_DIR (ถ้ามี) วัดครั้งเดียวแล้วจำไว้"""
    global _INKS_CAL
    if _INKS_CAL is not None:
        return _INKS_CAL
    _INKS_CAL = {k: tuple(v) for k, v in INKS.items()}
    for k in INKS:
        d = Path(INK_SAMPLE_DIR) / k
        files = [p for p in d.glob("*") if p.suffix.lower() in IMG_EXTS] if d.is_dir() else []
        px = []
        for f in files:
            rgb = np.array(ImageOps.exif_transpose(Image.open(f)).convert("RGB")).reshape(-1, 3).astype(np.float64)
            v = rgb.max(1)
            px.append(rgb[v < 0.55 * np.median(v)])       # พิกเซลหมึก = มืดกว่ากระดาษชัดเจน
        px = np.concatenate(px) if px else np.zeros((0, 3))
        if len(px) >= 200:
            col = tuple(int(c) for c in np.median(px, 0))
            _INKS_CAL[k] = (col, INKS[k][1], INKS[k][2])
            print(f"    หมึก {k}: วัดจากภาพจริง {len(files)} ภาพ = RGB{col} (ค่าเดิม {INKS[k][0]})")
    return _INKS_CAL


# ================= ขั้นที่ 2: augment =================
def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def about_center(M, w, h):
    T1 = [[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]]
    T2 = [[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]]
    return mat_mul(T1, mat_mul(M, T2))


def op_hflip(w, h):
    return [[-1, 0, w], [0, 1, 0], [0, 0, 1]]


def op_vflip(w, h):
    return [[1, 0, 0], [0, -1, h], [0, 0, 1]]


def op_rotate(w, h):
    a = math.radians(random.uniform(*ROTATE_RANGE))
    c, s = math.cos(a), math.sin(a)
    return about_center([[c, -s, 0], [s, c, 0], [0, 0, 1]], w, h)


def op_scale(w, h):
    f = random.uniform(*SCALE_RANGE)
    return about_center([[f, 0, 0], [0, f, 0], [0, 0, 1]], w, h)


def op_shear(w, h):
    s = random.uniform(-SHEAR_MAX, SHEAR_MAX)
    return about_center([[1, s, 0], [0, 1, 0], [0, 0, 1]], w, h)


OPS = [op_hflip, op_vflip, op_rotate, op_scale, op_shear]


def warp(rgba, M):
    """แปลงภาพ RGBA โดยรักษาความโปร่งใส
    ใช้โหมด premultiplied (RGBa) เพื่อไม่ให้ขอบเมล็ดมีคราบดำ"""
    a, b, c = M[0]
    d, e, f = M[1]
    det = a * e - b * d
    inv = (e / det, -b / det, (b * f - c * e) / det, -d / det, a / det, (c * d - a * f) / det)
    out = rgba.convert("RGBa").transform(rgba.size, Image.AFFINE, inv,
                                         resample=Image.BICUBIC, fillcolor=(0, 0, 0, 0))
    out = out.convert("RGBA")
    return clean_rgba(out, out.getchannel("A"))


def text_then_warp(img, ops, w, h):
    """พลิกโน้ตเปล่าก่อน (ไม่ให้ตัวหนังสือกลับด้านแบบกระจก) -> เขียนข้อความ -> หมุน/ย่อขยาย/เฉือน
    ข้อความจึงบิดไปพร้อมโน้ต แต่ยังอ่านได้ปกติเหมือนลายมือจริง"""
    base = img
    M = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for op in ops:
        if op is op_hflip:
            base = ImageOps.mirror(base)
        elif op is op_vflip:
            base = ImageOps.flip(base)
        else:
            M = mat_mul(op(w, h), M)
    return warp(add_text(base), M)


def run_augment():
    seeds = [p for p in SEED_DIR.rglob("*.png")]
    print(f"[ขั้นที่ 2] พบเมล็ด {len(seeds)} ภาพ")
    n = 0
    for p in seeds:
        img = Image.open(p).convert("RGBA")
        w, h = img.size
        out_dir = AUG_DIR / p.parent.relative_to(SEED_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)

        # ทุกภาพที่บันทึกถูกสุ่มข้อความใหม่ (add_text) ก่อนหมุน/บิด ข้อความจึงบิดไปพร้อมโน้ต
        if COPY_ORIGINAL:
            t = add_text(img)
            t.save(out_dir / ink_tag(p.name))

        # หมุนครบ 90, 180, 270 องศา
        if ROTATE_90:
            for angle in (90, 180, 270):
                t = add_text(img)
                t.rotate(angle, expand=True).save(out_dir / ink_tag(f"{p.stem}_rot{angle}.png"))
                n += 1

        # สุ่ม augment เพิ่ม
        for i in range(AUG_PER_SEED):
            ops = random.sample(OPS, k=random.randint(1, 3))
            name = f"{p.stem}_aug{i + 1}_" + "_".join(op.__name__[3:] for op in ops) + ".png"
            t = text_then_warp(img, ops, w, h)
            t.save(out_dir / ink_tag(name))
            n += 1
    print(f"[ขั้นที่ 2] สร้างภาพใหม่ {n} ภาพ -> {AUG_DIR}")


if __name__ == "__main__":
    if RUN_EXTRACT:
        run_extract()
    if RUN_AUGMENT:
        run_augment()
        if RECOLOR:
            run_recolor()
