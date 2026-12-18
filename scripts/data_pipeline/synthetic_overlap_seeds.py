r"""
สร้างภาพสังเคราะห์: นำเมล็ดจาก AUCC\data\seeds_augmented (PNG พื้นโปร่งใส)
มาวางเพิ่มลงบน "ภาพจริงจาก AUCC\data\original" ให้เกาะกลุ่ม/ซ้อนทับตามเกณฑ์
แล้วสร้าง label YOLO segmentation ให้อัตโนมัติ

สร้างได้ 2 แบบ (เลือกใน MODES):
  "same"  : เมล็ดที่เพิ่มในภาพเป็น class เดียวกันทั้งหมด
            และเลือกภาพพื้นหลังที่เมล็ดเดิมเป็น class นั้น (ถ้ามี)
            -> AUCC\data\synthetic_same
  "mixed" : เมล็ดคละหลาย class ในภาพเดียว (อย่างน้อย 2 class)
            -> AUCC\data\synthetic_mixed

- พื้นหลัง = ภาพจริงทั้งภาพ (พื้นผิว แสง เงาจริงของถาด)
- เมล็ดเดิมในภาพยังอยู่พร้อม label เดิม และถูกนับรวมในเกณฑ์การบังด้วย
- เมล็ดที่ถูกบัง ได้ label เฉพาะส่วนที่มองเห็น (เหมือน label ภาพจริง)
- ไม่เปลี่ยนสี แสง หรือเพิ่มเงา, เมล็ดที่วางใช้แค่พลิก/หมุน 90° (ไม่เสียคุณภาพ)

รูปแบบการวาง (LAYOUT):
  "kanban"  : (ค่าเริ่มต้น) ย่อโน้ตเป็นขนาดบนบอร์ดจริง แล้วเรียงจากบนลงล่างตามคอลัมน์ของบอร์ด (BOARD_COLUMNS)
              พื้นหลัง = ภาพบอร์ดเปล่าใน AUCC\data\boards (ถ้ามี) ไม่อย่างนั้นวาดบอร์ดจำลองให้
              แบบ same = โน้ตสีเดียวทั้งภาพ, mixed = คละสี
              ภาพบอร์ดจริงต้องมีไฟล์ <ชื่อภาพ>.json คู่กัน (ไม่มี = ข้ามภาพนั้น) ระบุพื้นที่วางโน้ตของแต่ละช่อง:
                แบบ LabelMe (แนะนำ): polygon 1 รูปต่อช่อง label = Backlog/Todo/Doing/Review/Done
                  ขอบบน = ใต้ตัวหัวข้อ, ซ้าย/ขวา = เส้นแบ่งช่อง, ขอบล่าง = เหนือรางวางปากกา
                แบบเก่า: {"columns": [[x1, x2], ...], "top": y_บน, "bottom": y_ล่าง}  (หน่วยพิกเซล)
              โน้ตทุกใบถูกวางให้อยู่ "ในช่องเดียว" ทั้งใบ (ไม่ทับหัวข้อ ไม่คร่อมเส้น ไม่ออกนอกบอร์ด)
              ยกเว้นที่จงใจคาบเส้นตาม STRADDLE_PROB (ติดป้าย ambiguous)
              สเปก v2: บอร์ดที่รู้จัก + ถ่ายหน้าตรง, ~20 ใบ/บอร์ด, สุ่มสภาพถ่าย (CONDITIONS) ต่อภาพ
              และบันทึก metadata ต่อภาพใน synthetic_*/meta/<ชื่อภาพ>.json + synthetic_*/meta.csv
              (condition, column_id/คอลัมน์, สีกระดาษ, สีหมึก, 4 มุม TL/TR/BR/BL ของโน้ตแต่ละใบ)
  "cluster" : วิธีเดิม วางเกาะกลุ่มบนภาพจริงจาก INPUT_DIR (ผลเหมือนสคริปต์เดิมทุกประการ)

ลำดับการใช้งาน:
  1) python scripts\data_pipeline\extract_and_augment_seeds.py   (สร้าง seeds_augmented แบบพื้นโปร่งใส)
  2) python scripts\data_pipeline\synthetic_overlap_seeds.py
  (หรือรัน prepare_experiment.py ทีเดียว ซึ่งเรียกทั้งสองสคริปต์ให้เอง)

ติดตั้ง:  pip install pillow numpy opencv-python pyyaml
"""

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import cv2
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

BASE = DATA_DIR                             # ผลลัพธ์ synthetic_* จะอยู่ใต้โฟลเดอร์นี้
INPUT_DIR = DATA_DIR / "original"           # ภาพจริง + label (ใช้เป็นพื้นหลัง)
SEED_DIR = DATA_DIR / "seeds_augmented"     # เมล็ด PNG พื้นโปร่งใส แยกโฟลเดอร์ตาม class

# ======================= ตั้งค่าการทำงาน =======================

MODES = ["same", "mixed"]      # สร้างทั้ง 2 แบบ (ลบตัวที่ไม่ต้องการออกได้)
NUM_IMAGES = 200               # จำนวนภาพต่อ 1 แบบ
SEEDS_PER_IMAGE = (5, 20)      # จำนวนเมล็ดที่ "เพิ่ม" ต่อภาพ

# --- เกณฑ์การซ้อนทับ ---
MAX_OCCLUSION = 0.30           # แต่ละเมล็ด (ทั้งเดิมและใหม่) ถูกบังเพิ่มได้ไม่เกิน 30%
CLUSTER_PROB = 0.6             # โอกาสวางเมล็ดใหม่ชิด/ซ้อนเมล็ดอื่น (ยิ่งสูงยิ่งเกาะกลุ่ม)
MAX_TRIES = 50                 # จำนวนครั้งที่ลองหาตำแหน่งที่ผ่านเกณฑ์ต่อ 1 เมล็ด

LOSSLESS_FLIP_ROT90 = True     # สุ่มพลิก/หมุน 90° ก่อนวาง (ไม่เสียคุณภาพ)
MIN_SEED_AREA = 50
PREVIEW_LIMIT = 20             # จำนวนภาพ preview ต่อ 1 แบบ
SEED = 42

# --- รูปแบบ kanban (ใช้เมื่อ LAYOUT = "kanban") ---
LAYOUT = "kanban"              # "kanban" หรือ "cluster" (วิธีเดิม)
BOARD_DIR = DATA_DIR / "boards"   # ภาพบอร์ดเปล่าจริง (ไม่มีก็ได้ จะวาดบอร์ดจำลองให้)
BOARD_SIZE = (1280, 960)       # ขนาดบอร์ดจำลอง (กว้าง, สูง)
BOARD_COLUMNS = ["Backlog", "Todo", "Doing", "Review", "Done"]   # บอร์ดจริงของทีม (สเปก REV 3) column_id = ลำดับ 0–4
COLUMN_WIDTH_VAR = 0.35        # บอร์ดจำลอง: ความกว้างแต่ละช่องต่างกันได้ ± สัดส่วนนี้ (REV 3: ไม่บังคับให้ช่องกว้างเท่ากัน)
COLUMN_MARGIN = 0.006          # โน้ตต้องอยู่ห่างขอบช่อง (เส้นแบ่ง/ใต้หัวข้อ) อย่างน้อยสัดส่วนนี้ของความกว้างภาพ
STRADDLE_PROB = 0.03           # โอกาสต่อโน้ตที่จงใจวางคาบเส้นแบ่ง (column = "ambiguous", column_id = -1) 0 = ไม่มีเลย
NOTES_PER_IMAGE = (12, 26)     # จำนวนโน้ตเป้าหมายต่อภาพ (สเปก v2 ~20 ใบ/บอร์ด; โน้ตใหญ่จะใส่ได้น้อยกว่า)
NOTE_SIZE = (0.06, 0.10)       # ความกว้างโน้ตเทียบความกว้างภาพ (ขนาดที่บอร์ดใส่ได้ ~20 ใบ)
NOTE_SIZE_VAR = 0.10           # โน้ตในภาพเดียวกันขนาดต่างกันได้ ± สัดส่วนนี้
NOTE_TILT = 5                  # เอียงสุ่มได้ ± องศา (สภาพปกติ)
NOTE_TILT_TILTED = 20          # เอียงสุ่มได้ ± องศา เมื่อสภาพ = "tilted" (หรือ combined ที่มี tilted)

# --- สภาพการถ่าย (สเปก v2: 6 กลุ่มเหมือนชุดทดสอบ) สุ่มต่อภาพตามน้ำหนัก ---
CONDITIONS = {
    "normal":        0.25,     # ปกติ
    "low_light":     0.15,     # แสงน้อย (มืด + noise)
    "bright":        0.15,     # แสงมาก (สว่างจ้า สีซีด)
    "uneven_shadow": 0.15,     # แสงไม่สม่ำเสมอ / เงาพาดบอร์ด
    "tilted":        0.15,     # โน้ตเอียงมาก
    "combined":      0.15,     # หลายปัจจัยร่วมกัน (2–3 อย่าง)
}
BLUR_PROB = 0.15               # โอกาสภาพเบลอ (กล้องสั่น/โฟกัสพลาด) ในทุกสภาพยกเว้น normal
OVERLAP_IMAGE_PROB = 0.3       # สัดส่วนภาพที่ยอมให้โน้ตทับกัน (ถูกบังไม่เกิน MAX_OCCLUSION)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# =======================================================

random.seed(SEED)
np.random.seed(SEED)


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
        if len(v) == 5:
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
    for p in list(INPUT_DIR.rglob("classes.txt")) + list(BASE.glob("classes.txt")):
        lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        return {i: n for i, n in enumerate(lines)}
    for p in list(INPUT_DIR.rglob("*.y*ml")) + list(BASE.glob("*.y*ml")):
        try:
            import yaml
            names = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("names")
        except Exception:
            names = None
        if isinstance(names, list):
            return {i: n for i, n in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): v for k, v in names.items()}
    return {}


class ClassMap:
    """แปลงชื่อ/เลข class ให้ตรงกับเลขเดิมของ dataset"""
    def __init__(self):
        self.names = load_class_names()                      # id -> name
        self.name_to_id = {str(v): k for k, v in self.names.items()}

    def get_id(self, key, is_yolo_id=False):
        key = str(key)
        if is_yolo_id and key.isdigit():
            return int(key)
        if key in self.name_to_id:
            return self.name_to_id[key]
        if key.isdigit():
            return int(key)
        new_id = max(list(self.names) + [-1]) + 1
        self.names[new_id] = key
        self.name_to_id[key] = new_id
        return new_id

    def name(self, cid):
        return self.names.get(cid, str(cid))


# ================= โหลดข้อมูล =================
def load_seeds(cmap):
    by_class = {}
    for cls_dir in sorted(p for p in SEED_DIR.iterdir() if p.is_dir()):
        cid = cmap.get_id(cls_dir.name)
        for f in cls_dir.glob("*.png"):
            im = Image.open(f)
            if im.mode != "RGBA":
                continue                    # ข้ามไฟล์พื้นดำแบบเก่า
            box = im.getchannel("A").getbbox()
            if not box:
                continue
            im = im.crop(box)
            if (np.array(im.getchannel("A")) > 127).sum() >= MIN_SEED_AREA:
                by_class.setdefault(cid, []).append(im)
    return by_class


def label_classes(fmt, lbl, cmap):
    """อ่านเฉพาะเลข class ของเมล็ดเดิมในภาพ (ไม่ต้องเปิดภาพ)"""
    if fmt == "yolo":
        ids = []
        for line in lbl.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) == 5 or len(v) >= 7:
                ids.append(cmap.get_id(v[0], is_yolo_id=True))
        return ids
    return [cmap.get_id(c) for c, _ in read_labelme(lbl)]


def load_backgrounds(cmap):
    bgs = []
    for img_path in sorted(p for p in INPUT_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS):
        fmt, lbl = find_label(img_path)
        if fmt is None:
            continue
        ids = label_classes(fmt, lbl, cmap)
        cnt = Counter(ids)
        bgs.append({"path": img_path, "fmt": fmt, "lbl": lbl,
                    "classes": set(cnt),
                    "dominant": cnt.most_common(1)[0][0] if cnt else None})
    return bgs


def open_background(item, cmap):
    img = ImageOps.exif_transpose(Image.open(item["path"])).convert("RGB")
    w, h = img.size
    raw = read_yolo(item["lbl"], w, h) if item["fmt"] == "yolo" else read_labelme(item["lbl"])
    objs = [(cmap.get_id(c, is_yolo_id=(item["fmt"] == "yolo")), pts) for c, pts in raw]
    return item["path"].stem, img, objs


class Cycler:
    """วนหยิบของจากรายการแบบสุ่ม ให้ทั่วถึงทุกชิ้นก่อนจะซ้ำ"""
    def __init__(self, items):
        self.items, self.pool = list(items), []

    def next(self):
        if not self.pool:
            self.pool = self.items[:]
            random.shuffle(self.pool)
        return self.pool.pop()


# ================= สร้างภาพ =================
def prepare_seed(im):
    if LOSSLESS_FLIP_ROT90:
        if random.random() < 0.5:
            im = ImageOps.mirror(im)
        k = random.randint(0, 3)
        if k:
            im = im.rotate(90 * k, expand=True)
    return im


def compose(bg_img, bg_objs, by_class, class_plan):
    """class_plan = รายการ class ของเมล็ดที่จะเพิ่ม ตามลำดับ"""
    W, H = bg_img.size
    canvas = bg_img.copy()
    owner = np.full((H, W), -1, np.int32)     # พิกเซลนี้เป็นของเมล็ดไหน (บนสุด)
    placed = []

    # ใส่เมล็ดเดิมของภาพจริงเข้าแผนที่
    for cid, pts in bg_objs:
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).polygon(pts, fill=1)
        owner[np.array(m, bool)] = len(placed)
        placed.append({"id": cid, "orig_pts": pts, "changed": False,
                       "cx": None, "cy": None, "size": None})
    for i, p in enumerate(placed):
        ys, xs = np.where(owner == i)
        p["area"] = p["visible"] = len(xs)
        if len(xs):
            p["cx"], p["cy"] = xs.mean(), ys.mean()
            p["size"] = max(np.ptp(xs), np.ptp(ys)) + 1
    placed_ok = [p for p in placed if p["visible"] > 0]

    # วางเมล็ดใหม่
    for cid in class_plan:
        s = prepare_seed(random.choice(by_class[cid]))
        sw, sh = s.size
        if sw >= W or sh >= H:
            continue
        m = np.array(s.getchannel("A")) > 127
        area = int(m.sum())

        for _ in range(MAX_TRIES):
            if placed_ok and random.random() < CLUSTER_PROB:
                ref = random.choice(placed_ok)
                r = 0.5 * (max(sw, sh) + ref["size"]) * random.uniform(0.4, 1.0)
                t = random.uniform(0, 2 * math.pi)
                x = int(ref["cx"] + r * math.cos(t) - sw / 2)
                y = int(ref["cy"] + r * math.sin(t) - sh / 2)
            else:
                x, y = random.randint(0, W - sw), random.randint(0, H - sh)
            if x < 0 or y < 0 or x + sw > W or y + sh > H:
                continue

            region = owner[y:y + sh, x:x + sw]
            under = region[m]
            under = under[under >= 0]
            ids, cnts = np.unique(under, return_counts=True)
            if not all(1 - (placed[i]["visible"] - c) / placed[i]["area"] <= MAX_OCCLUSION
                       for i, c in zip(ids, cnts)):
                continue

            for i, c in zip(ids, cnts):
                placed[i]["visible"] -= int(c)
                placed[i]["changed"] = True
            region[m] = len(placed)
            canvas.paste(s.convert("RGB"), (x, y), Image.fromarray((m * 255).astype(np.uint8)))
            p = {"id": cid, "orig_pts": None, "changed": True, "area": area, "visible": area,
                 "cx": x + sw / 2, "cy": y + sh / 2, "size": max(sw, sh)}
            placed.append(p)
            placed_ok.append(p)
            break

    # สร้าง label
    labels = []                                  # (cluster)
    for i, p in enumerate(placed):
        if p["visible"] <= 0:
            continue
        if not p["changed"] and p["orig_pts"] is not None:
            labels.append((p["id"], p["orig_pts"], 0.0))   # เมล็ดเดิมที่ไม่ถูกบัง ใช้เส้นเดิม
            continue
        vm = (owner == i).astype(np.uint8)
        contours, _ = cv2.findContours(vm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
        if len(c) >= 3:
            labels.append((p["id"], [tuple(map(float, q)) for q in c], 1 - p["visible"] / p["area"]))
    n_new = len(placed) - len(bg_objs)
    return canvas, labels, n_new


def save_preview(img, labels, path):
    pv = img.copy()
    d = ImageDraw.Draw(pv)
    colors = [(255, 0, 0), (0, 255, 0), (0, 128, 255), (255, 255, 0),
              (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255)]
    for cid, pts, _ in labels:
        pts = [tuple(map(int, q)) for q in pts]
        d.line(pts + [pts[0]], fill=colors[cid % len(colors)], width=2)
    pv.save(path, quality=90)


# ================= แผนแต่ละแบบ =================
def plan_same(k, classes, class_cycle, bgs, bg_by_class, warned):
    """แบบ same: วน class ให้ทั่วถึง แล้วหาพื้นหลังที่เข้ากับ class นั้น"""
    cid = class_cycle.next()
    n = random.randint(*SEEDS_PER_IMAGE)
    cyc = bg_by_class.get(cid)
    tier_ok = cyc is not None and any(cid in b["classes"] for b in cyc.items)
    if not tier_ok and cid not in warned:
        warned.add(cid)
        print(f"    * class {cid}: ไม่มีภาพพื้นหลังที่มี class นี้ ใช้ภาพพื้นหลังอื่นแทน")
    if cyc is None:
        cyc = bg_by_class["_all"]
    return cyc.next(), [cid] * n


def plan_mixed(k, classes, bg_cycle):
    """แบบ mixed: คละ class อย่างน้อย 2 class ต่อภาพ"""
    n = random.randint(*SEEDS_PER_IMAGE)
    first = random.sample(classes, k=min(2, len(classes)))
    plan = first + [random.choice(classes) for _ in range(max(0, n - len(first)))]
    random.shuffle(plan)
    return bg_cycle.next(), plan


def run_mode(mode, cmap, by_class, bgs):
    out_dir = BASE / f"synthetic_{mode}"
    prev_dir = BASE / f"synthetic_{mode}_preview"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)

    classes = sorted(by_class)
    class_cycle = Cycler(classes)
    all_cycle = Cycler(bgs)

    # พื้นหลังสำหรับแบบ same เลือกตามลำดับ:
    #   1) เมล็ดเดิมเป็น class นี้ล้วน  2) class นี้เป็นส่วนใหญ่  3) มี class นี้อยู่
    #   4) ไม่ใช่ภาพที่เป็น class อื่นล้วน
    bg_by_class = {"_all": all_cycle}
    for c in classes:
        tiers = [
            [b for b in bgs if b["classes"] == {c}],
            [b for b in bgs if b["dominant"] == c],
            [b for b in bgs if c in b["classes"]],
        ]
        found = next((t for t in tiers if t), None)
        if found:
            bg_by_class[c] = Cycler(found)
        else:
            others = [b for b in bgs if not (len(b["classes"]) == 1)]
            bg_by_class[c] = None if not others else Cycler(others)
    warned = set()

    print(f"\n[แบบ {mode}] -> {out_dir}")
    total_new = total_occ = 0
    per_class = Counter()
    for k in range(1, NUM_IMAGES + 1):
        if mode == "same":
            bg_item, plan = plan_same(k, classes, class_cycle, bgs, bg_by_class, warned)
        else:
            bg_item, plan = plan_mixed(k, classes, all_cycle)

        stem, bg, objs = open_background(bg_item, cmap)
        img, labels, n_new = compose(bg, objs, by_class, plan)
        W, H = img.size
        name = f"{stem}_{mode}{k:04d}"
        img.save(out_dir / "images" / f"{name}.jpg", quality=95)
        with open(out_dir / "labels" / f"{name}.txt", "w", encoding="utf-8") as f:
            for cid, pts, _ in labels:
                f.write(f"{cid} " + " ".join(
                    f"{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}" for x, y in pts) + "\n")
        if k <= PREVIEW_LIMIT:
            save_preview(img, labels, prev_dir / f"{name}.jpg")
        total_new += n_new
        total_occ += sum(1 for *_, occ in labels if occ > 0.01)
        per_class.update(cid for cid, *_ in labels)

    max_id = max(cmap.names) if cmap.names else max(by_class)
    (out_dir / "classes.txt").write_text(
        "\n".join(cmap.name(i) for i in range(max_id + 1)) + "\n", encoding="utf-8")

    print(f"    สร้าง {NUM_IMAGES} ภาพ, เพิ่มเมล็ดใหม่ {total_new} เมล็ด "
          f"(ถูกบังบางส่วน {total_occ} เมล็ด, ไม่เกิน {MAX_OCCLUSION:.0%})")
    print("    จำนวนเมล็ดใน label ทั้งหมดแยกตาม class:")
    for cid in sorted(per_class):
        print(f"        class {cid} ({cmap.name(cid)}): {per_class[cid]}")
    print(f"    ตรวจเส้น label: {prev_dir}")


# ================= รูปแบบ kanban =================
NOTE_COLOR_HUES = {"yellow": 52, "pink": 330, "green": 85, "blue": 200, "orange": 28, "purple": 268}
COL_RE = re.compile(r"_col-([a-z]+)")
INK_RE = re.compile(r"_ink-([a-z]+)")


def guess_color(name, im):
    """สีของโน้ต: อ่านจากชื่อไฟล์ (_col-xxx) ถ้าไม่มีให้เดาจาก hue"""
    m = COL_RE.search(name)
    if m:
        return m.group(1)
    hsv = np.array(im.convert("RGB").convert("HSV")).astype(np.float64)
    a = np.array(im.getchannel("A")) > 127
    px = hsv[a]
    paper = px[:, 2] >= 0.6 * np.median(px[:, 2]) if len(px) else px[:, 2] > 0   # ตัดหมึก/ลายมือออก
    px = px[paper] if paper.sum() > 20 else px
    px = px[px[:, 1] > 40] if (px[:, 1] > 40).sum() > 20 else px
    if not len(px):
        return "unknown"
    ang = px[:, 0] * 2 * np.pi / 255
    h = math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360
    return min(NOTE_COLOR_HUES, key=lambda k: min(abs(h - NOTE_COLOR_HUES[k]) % 360,
                                                   360 - abs(h - NOTE_COLOR_HUES[k]) % 360))


def load_notes(cmap):
    """โหลดโน้ตสำหรับ kanban: [(class_id, สี, ภาพ RGBA, สีหมึก)]
    ข้ามไฟล์ที่หมุนมาก (_rot90/180/270 และ _rotate แบบสุ่ม 0–360) เพราะโน้ตบนบอร์ดตั้งตรง"""
    notes = []
    for cls_dir in sorted(p for p in SEED_DIR.iterdir() if p.is_dir()):
        cid = cmap.get_id(cls_dir.name)
        for f in sorted(cls_dir.glob("*.png")):
            if re.search(r"_rot\d+|_rotate", f.stem):
                continue
            im = Image.open(f)
            if im.mode != "RGBA":
                continue
            box = im.getchannel("A").getbbox()
            if not box:
                continue
            im = im.crop(box)
            if (np.array(im.getchannel("A")) > 127).sum() >= MIN_SEED_AREA:
                mi = INK_RE.search(f.stem)
                notes.append((cid, guess_color(f.stem, im), im, mi.group(1) if mi else "unknown"))
    return notes


def draw_board(W, H):
    """วาดบอร์ด kanban จำลอง: พื้นไล่เฉดสีขาว/เทา หัวคอลัมน์ และเส้นแบ่ง"""
    base = np.array(random.choice([(245, 245, 245), (232, 228, 220), (225, 228, 232), (250, 250, 250)]), float)
    gy, gx = np.mgrid[0:H, 0:W]
    ang = random.uniform(0, 2 * math.pi)
    grad = ((gx / W - 0.5) * math.cos(ang) + (gy / H - 0.5) * math.sin(ang)) * random.uniform(10, 45)
    arr = base[None, None, :] - grad[..., None] + np.random.normal(0, 1.5, (H, W, 1))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)

    n = len(BOARD_COLUMNS)
    margin = int(W * 0.01)
    ws = np.array([random.uniform(1 - COLUMN_WIDTH_VAR, 1 + COLUMN_WIDTH_VAR) for _ in range(n)])
    edges = margin + np.concatenate([[0], np.cumsum(ws / ws.sum())]) * (W - 2 * margin)
    header_h = int(H * 0.07)
    line = random.choice([(30, 50, 110), (20, 20, 20), (130, 20, 30)])
    lw = max(1, W // 600)
    d.line([(margin, header_h), (W - margin, header_h)], fill=line, width=lw)
    headers = BOARD_COLUMNS
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=max(12, H // 45))
    except Exception:
        font = None
    columns = []
    for i in range(n):
        x1, x2 = float(edges[i]), float(edges[i + 1])
        if i:
            d.line([(x1, int(H * 0.02)), (x1, int(H * 0.97))], fill=line, width=lw)
        tx = (x1 + x2) / 2
        d.text((tx, header_h * 0.55), headers[i % len(headers)], fill=line, font=font, anchor="mm")
        columns.append((x1, x2))
    return img, columns_to_polys({"columns": columns, "names": list(headers),
                                  "top": header_h + H * 0.01, "bottom": int(H * 0.97)})


def load_boards():
    """ภาพบอร์ดเปล่าจริงที่มี json ขอบเขตช่องคู่กัน (ไม่มี json = ข้าม ไม่เดาแบ่งเท่า ๆ กัน)"""
    if not BOARD_DIR.exists():
        return []
    imgs = sorted(p for p in BOARD_DIR.iterdir() if p.suffix.lower() in IMG_EXTS)
    ok = [p for p in imgs if p.with_suffix(".json").exists()]
    for p in imgs:
        if p not in ok:
            print(f"    !! ข้ามบอร์ด {p.name}: ไม่มี {p.with_suffix('.json').name} (วาด polygon ช่องด้วย LabelMe ก่อน)")
    return ok


def columns_to_polys(layout):
    """แปลง layout แบบเก่า (columns [[x1,x2]], top, bottom) เป็น polygon 4 จุดต่อช่อง (TL, TR, BR, BL)"""
    t, b = float(layout["top"]), float(layout["bottom"])
    layout["polys"] = [np.array([[x1, t], [x2, t], [x2, b], [x1, b]], np.float32)
                       for x1, x2 in layout["columns"]]
    return layout


def read_board_json(js, W, H):
    d = json.loads(js.read_text(encoding="utf-8"))
    if "shapes" in d:                                   # LabelMe
        sx = W / float(d.get("imageWidth") or W)
        sy = H / float(d.get("imageHeight") or H)
        order = {n.lower(): i for i, n in enumerate(BOARD_COLUMNS)}
        cols = []
        for sh in d["shapes"]:
            pts = np.array(sh["points"], np.float32) * [sx, sy]
            if sh.get("shape_type") == "rectangle":
                (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
                pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
            if len(pts) < 3:
                continue
            if len(pts) != 4:                           # polygon หลายจุด -> สี่เหลี่ยมที่ครอบ (ลำดับ TL, TR, BR, BL)
                pts = cv2.boxPoints(cv2.minAreaRect(pts))
            pts = order_corners(pts).astype(np.float32)
            cols.append((order.get(sh["label"].strip().lower(), 99), float(pts[:, 0].mean()), sh["label"].strip(), pts))
        cols.sort(key=lambda c: (c[0], c[1]))           # เรียงตามชื่อช่อง ถ้าชื่อไม่ตรงเรียงซ้าย->ขวา
        names = [BOARD_COLUMNS[c[0]] if c[0] < 99 else c[2] for c in cols]
        return {"polys": [c[3] for c in cols], "names": names}
    d.setdefault("top", int(H * 0.07))
    d.setdefault("bottom", H)
    d.setdefault("names", BOARD_COLUMNS if len(BOARD_COLUMNS) == len(d["columns"])
                 else [f"C{i + 1}" for i in range(len(d["columns"]))])
    return columns_to_polys(d)


def open_board(path):
    """เปิดภาพบอร์ดจริง + json ขอบเขตช่อง (REV 3: ห้ามแบ่งเท่า ๆ กันโดยไม่ตรวจบอร์ด)"""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    W, H = img.size
    return img, read_board_json(path.with_suffix(".json"), W, H)


def prepare_note(im, width, tilt=NOTE_TILT):
    """ย่อโน้ตให้กว้างตามที่กำหนด แล้วเอียงสุ่ม ± tilt องศา"""
    w, h = im.size
    nh = max(4, int(round(h * width / w)))
    im = im.resize((max(4, int(round(width))), nh), Image.LANCZOS)
    if tilt:
        im = im.rotate(random.uniform(-tilt, tilt), resample=Image.BICUBIC, expand=True)
    a = (np.array(im.getchannel("A")) > 127)
    arr = np.array(im)
    arr[~a] = 0
    arr[..., 3] = a * 255
    im = Image.fromarray(arr, "RGBA")
    box = im.getchannel("A").getbbox()
    return im.crop(box) if box else im


def _edge_x(p, q, y):
    """x ของเส้นตรง p->q ที่ระดับ y"""
    if abs(q[1] - p[1]) < 1e-6:
        return float(p[0])
    return float(p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1]))


def _inside(poly, pts, margin):
    """ทุกจุดอยู่ใน polygon และห่างขอบอย่างน้อย margin พิกเซล"""
    c = poly.reshape(-1, 1, 2).astype(np.float32)
    return all(cv2.pointPolygonTest(c, (float(x), float(y)), True) >= margin for x, y in pts)


def compose_kanban(board, layout, notes_plan, tilt=NOTE_TILT):
    """วางโน้ตในช่องของบอร์ดจากบนลงล่าง คืน (ภาพ, labels, จำนวนโน้ตที่วาง, metadata ต่อโน้ต)
    layout["polys"] = polygon ต่อช่อง (TL, TR, BR, BL) = พื้นที่ใต้หัวข้อระหว่างเส้นแบ่ง
    โน้ตทุกใบต้องอยู่ใน polygon ของช่องตัวเองทั้งใบ (ห่างขอบ COLUMN_MARGIN)
    ยกเว้นโน้ตที่จงใจคาบเส้น (STRADDLE_PROB) ซึ่งได้ column = "ambiguous", column_id = -1
    notes_plan = รายการ (class_id, ภาพ RGBA, dict ข้อมูลโน้ต เช่น สี/หมึก) ตามลำดับที่จะวาง
    labels[i] คู่กับ metadata[i] (โน้ตที่ถูกบังมิดถูกตัดออกทั้งสองรายการ)"""
    W, H = board.size
    canvas = board.copy()
    owner = np.full((H, W), -1, np.int32)
    placed = []
    allow_overlap = random.random() < OVERLAP_IMAGE_PROB
    margin = COLUMN_MARGIN * W

    polys = [np.asarray(p, np.float32) for p in layout["polys"]]
    col_names = layout.get("names") or [f"C{i + 1}" for i in range(len(polys))]
    base_w = random.uniform(*NOTE_SIZE) * W
    gap = base_w * random.uniform(0.08, 0.3)

    def col_x(ci, y):
        tl, tr, br, bl = polys[ci][:4]
        return _edge_x(tl, bl, y), _edge_x(tr, br, y)

    # แต่ละช่องแบ่งเป็นแถวย่อย (lane) 1–2 แถวตามความกว้าง เก็บเป็นสัดส่วน u ของความกว้างช่อง
    lanes = []
    for ci, pg in enumerate(polys):
        tl, tr, br, bl = pg[:4]
        cw = min(tr[0] - tl[0], br[0] - bl[0])
        k = int(min(2, max(1, (cw - 2 * margin - gap) // (base_w * 1.15 + gap))))
        for j in range(k):
            lanes.append({"u1": j / k, "u2": (j + 1) / k, "y": max(tl[1], tr[1]) + margin + gap * 0.3,
                          "bottom": min(bl[1], br[1]) - margin, "col": ci})
    weights = [random.random() ** 2 for _ in lanes]

    def paste(s, x, y, ci, straddle=None):
        """วางถ้าไม่ทับเกินกำหนด คืน True ถ้าวางได้"""
        sw, sh = s.size
        m = np.array(s.getchannel("A")) > 127
        area = int(m.sum())
        region = owner[y:y + sh, x:x + sw]
        under = region[m]
        under = under[under >= 0]
        ids, cnts = np.unique(under, return_counts=True)
        ok = (not len(ids)) or (allow_overlap and all(
            1 - (placed[i]["visible"] - c) / placed[i]["area"] <= MAX_OCCLUSION for i, c in zip(ids, cnts)))
        if not ok:
            return False
        for i, c in zip(ids, cnts):
            placed[i]["visible"] -= int(c)
        region[m] = len(placed)
        canvas.paste(s.convert("RGB"), (x, y), Image.fromarray((m * 255).astype(np.uint8)))
        # 4 มุมของกระดาษทั้งแผ่น (ก่อนถูกบัง) จาก minAreaRect: GT สำหรับวัดการแก้เอียง (E4)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        corners = order_corners(cv2.boxPoints(cv2.minAreaRect(max(cs, key=cv2.contourArea))) + [x, y])
        if straddle is None:
            cinfo = dict(column_id=ci, column=col_names[ci] if ci < len(col_names) else "")
        else:
            cinfo = dict(column_id=-1, column="ambiguous",
                         straddle=[col_names[c] if c < len(col_names) else "" for c in straddle])
        placed.append({"id": cid, "area": area, "visible": area,
                       "info": dict(info, **cinfo,
                                    corners=[[round(float(a), 1), round(float(b), 1)] for a, b in corners])})
        return True

    def note_pts(s, x, y):
        a = np.array(s.getchannel("A")) > 127
        ys, xs = np.nonzero(a)
        if not len(xs):
            return []
        pts = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)).reshape(-1, 2)
        return pts + [x, y]

    for cid, src, info in notes_plan:
        # (ก) จงใจคาบเส้นแบ่ง (ป้าย ambiguous) นาน ๆ ครั้ง
        if STRADDLE_PROB and len(polys) > 1 and random.random() < STRADDLE_PROB:
            ci = random.randrange(len(polys) - 1)
            a_, b_ = polys[ci][:4], polys[ci + 1][:4]
            union = np.array([a_[0], b_[1], b_[2], a_[3]], np.float32)
            s = prepare_note(src, base_w * random.uniform(1 - NOTE_SIZE_VAR, 1 + NOTE_SIZE_VAR), tilt)
            sw, sh = s.size
            y0, y1 = max(a_[0][1], b_[1][1]) + margin, min(a_[3][1], b_[2][1]) - margin - sh
            if y1 > y0:
                y = int(random.uniform(y0, y1))
                xd = _edge_x(a_[1], a_[2], y + sh / 2)            # เส้นแบ่งระหว่างช่อง ci กับ ci+1
                x = int(xd - sw * random.uniform(0.3, 0.7))
                if 0 <= x and x + sw <= W and _inside(union, note_pts(s, x, y), margin):
                    paste(s, x, y, ci, straddle=(ci, ci + 1))
            continue

        # (ข) ปกติ: อยู่ในช่องเดียวทั้งใบ
        open_lanes = [i for i, ln in enumerate(lanes) if ln["y"] < ln["bottom"]]
        if not open_lanes:
            break
        li = random.choices(open_lanes, weights=[weights[i] + 1e-3 for i in open_lanes])[0]
        ln = lanes[li]
        ci = ln["col"]
        y = int(ln["y"] + random.uniform(-0.05, 0.3) * gap)
        xl, xr = col_x(ci, y)
        lx1, lx2 = xl + (xr - xl) * ln["u1"] + margin, xl + (xr - xl) * ln["u2"] - margin
        nw = base_w * random.uniform(1 - NOTE_SIZE_VAR, 1 + NOTE_SIZE_VAR)
        nw = min(nw, (lx2 - lx1) * 0.92)
        if nw < base_w * 0.5:                              # ช่องแคบเกินไป
            ln["y"] = ln["bottom"] + 1
            continue
        s = prepare_note(src, nw, tilt)
        sw, sh = s.size
        if y + sh > ln["bottom"]:
            ln["y"] = ln["bottom"] + 1                     # ช่องนี้เต็ม
            continue
        # ขอบช่องที่ระดับบน/ล่างของโน้ต (เส้นแบ่งเอียงได้) -> ช่วง x ที่ปลอดภัย
        xl2, xr2 = col_x(ci, y + sh)
        lo = max(xl, xl2) + (max(xr, xr2) - min(xl, xl2)) * ln["u1"] + margin
        hi = min(xr, xr2) - (max(xr, xr2) - min(xl, xl2)) * (1 - ln["u2"]) - margin - sw
        if hi < lo:
            lo = hi = (lo + hi) / 2
        x = int(round(random.uniform(lo, hi) if random.random() < 0.7 else (lo + hi) / 2))
        pts = note_pts(s, x, y)
        if x < 0 or y < 0 or x + sw > W or y + sh > H or not _inside(polys[ci], pts, margin * 0.5):
            ln["y"] += sh * 0.25                           # ไม่พอดีช่อง ลองต่ำลง
            continue
        if not paste(s, x, y, ci):
            ln["y"] += sh * 0.25
            continue
        step = sh * random.uniform(0.75, 0.95) if allow_overlap and random.random() < 0.5 else sh + gap
        ln["y"] = y + step

    labels, metas = [], []
    for i, p in enumerate(placed):
        if p["visible"] <= 0:
            continue
        vm = (owner == i).astype(np.uint8)
        contours, _ = cv2.findContours(vm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
        if len(c) >= 3:
            occ = 1 - p["visible"] / p["area"]
            labels.append((p["id"], [tuple(map(float, q)) for q in c], occ))
            xs, ys = c[:, 0], c[:, 1]
            metas.append(dict(p["info"], bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                              occluded=round(occ, 3)))
    return canvas, labels, len(placed), metas


def order_corners(pts):
    """เรียง 4 จุดเป็น TL, TR, BR, BL (ตามสเปก v2)"""
    pts = np.asarray(pts, np.float64).reshape(4, 2)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                    # เรียงตามเข็มนาฬิกา (แกน y ชี้ลง)
    tl = int(np.argmin(pts.sum(1)))
    return np.roll(pts, -tl, axis=0)


# ================= สภาพการถ่าย (แสง/เงา/เบลอ) =================
def _smooth_field(H, W, lo, hi):
    """สนามค่าเรียบ ๆ ทั้งภาพ (ใช้ทำแสงไม่สม่ำเสมอ) ค่าอยู่ในช่วง lo..hi"""
    small = np.random.rand(random.randint(2, 4), random.randint(2, 4))
    f = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    f = (f - f.min()) / (np.ptp(f) + 1e-6)
    return lo + f * (hi - lo)


def _shadow(H, W):
    """เงาพาดบอร์ด: polygon มืดขอบนุ่ม (เช่น เงาคน/ตู้) คูณค่าความสว่าง"""
    m = np.zeros((H, W), np.float32)
    if random.random() < 0.5:                     # เงาแนวตั้ง
        x0 = random.uniform(-0.2, 0.8) * W
        pts = [[x0, -10], [x0 + random.uniform(0.2, 0.6) * W, -10],
               [x0 + random.uniform(0.1, 0.8) * W, H + 10], [x0 + random.uniform(-0.3, 0.3) * W, H + 10]]
    else:                                         # เงาแนวนอน
        y0 = random.uniform(-0.2, 0.8) * H
        pts = [[-10, y0], [-10, y0 + random.uniform(0.2, 0.6) * H],
               [W + 10, y0 + random.uniform(0.1, 0.8) * H], [W + 10, y0 + random.uniform(-0.3, 0.3) * H]]
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1.0)
    k = int(max(H, W) * random.uniform(0.03, 0.12)) | 1
    m = cv2.GaussianBlur(m, (k, k), 0)
    return 1 - m * random.uniform(0.35, 0.65)


def apply_condition(img, cond):
    """ปรับภาพทั้งภาพตามสภาพถ่าย คืน (ภาพใหม่, รายการปัจจัยที่ใช้จริง)
    (การเอียงของโน้ตทำตอนวางใน compose_kanban แล้ว ที่นี่ทำแค่แสง/เงา/เบลอ)"""
    if cond == "normal":
        return img, ["normal"]
    factors = [cond]
    if cond == "combined":
        factors = random.sample(["low_light", "bright", "uneven_shadow", "tilted"], k=random.randint(2, 3))
        if "low_light" in factors and "bright" in factors:
            factors.remove(random.choice(["low_light", "bright"]))
        if "tilted" not in factors:
            factors.append("tilted")              # combined วางโน้ตเอียงมากเสมอ
    a = np.asarray(img).astype(np.float32) / 255
    H, W = a.shape[:2]
    if "low_light" in factors:
        a = a ** random.uniform(1.2, 1.8) * random.uniform(0.45, 0.7)
        a = a * np.array([1.0, random.uniform(0.95, 1.0), random.uniform(0.8, 0.95)], np.float32)  # แสงอมเหลือง
        a = a + np.random.normal(0, random.uniform(0.01, 0.03), a.shape).astype(np.float32)        # noise
    if "bright" in factors:
        a = a * random.uniform(1.15, 1.4) + random.uniform(0.0, 0.05)
        if random.random() < 0.5:                 # แสงสะท้อนเป็นหย่อม (glare)
            cx, cy, r = random.uniform(0.2, 0.8) * W, random.uniform(0.2, 0.8) * H, random.uniform(0.15, 0.4) * W
            gy, gx = np.mgrid[0:H, 0:W]
            a = a + random.uniform(0.2, 0.4) * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * r * r))[..., None].astype(np.float32)
    if "uneven_shadow" in factors:
        a = a * _smooth_field(H, W, random.uniform(0.45, 0.7), 1.0)[..., None].astype(np.float32)
        if random.random() < 0.7:
            a = a * _shadow(H, W)[..., None]
    if random.random() < BLUR_PROB:
        factors.append("blur")
        if random.random() < 0.5:
            a = cv2.GaussianBlur(a, (0, 0), random.uniform(1.0, 2.5))
        else:                                     # motion blur (มือสั่น)
            k = random.randint(5, 13)
            ker = np.zeros((k, k), np.float32)
            ker[k // 2, :] = 1
            M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1)
            ker = cv2.warpAffine(ker, M, (k, k))
            a = cv2.filter2D(a, -1, ker / max(float(ker.sum()), 1e-6))
    a = np.clip(a * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(a, "RGB"), factors


def run_mode_kanban(mode, cmap, notes, boards, out_dir=None, num_images=None, balanced=False):
    """balanced=True: สภาพถ่ายเท่ากันทุกแบบ (ชุดทดสอบ E2 เสริม) แทนการสุ่มตามน้ำหนัก CONDITIONS"""
    NUM_IMAGES = num_images or globals()["NUM_IMAGES"]
    out_dir = Path(out_dir) if out_dir else BASE / f"synthetic_{mode}"
    prev_dir = out_dir.parent / f"{out_dir.name}_preview"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    (out_dir / "meta").mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)
    cond_names = list(CONDITIONS)
    cond_w = [CONDITIONS[c] for c in cond_names]
    meta_rows = []
    per_cond, per_ink = Counter(), Counter()

    by_color = {}
    for cid, color, im, ink in notes:
        by_color.setdefault(color, []).append((cid, im, {"note_color": color, "ink_color": ink}))
    colors = sorted(by_color)
    color_cycle = Cycler(colors)
    board_cycle = Cycler(boards) if boards else None

    print(f"\n[แบบ {mode} / kanban] -> {out_dir}")
    total_new = total_occ = 0
    per_class, per_color = Counter(), Counter()
    for k in range(1, NUM_IMAGES + 1):
        if board_cycle:
            bpath = board_cycle.next()
            board, layout = open_board(bpath)
            stem = bpath.stem
        else:
            board, layout = draw_board(*BOARD_SIZE)
            stem = "board"
        n = random.randint(*NOTES_PER_IMAGE)
        if mode == "same":
            col = color_cycle.next()
            plan = [random.choice(by_color[col]) for _ in range(n)]
            per_color[col] += n
        else:
            cs = random.sample(colors, k=min(2, len(colors))) if n >= 2 else []
            cs += [random.choice(colors) for _ in range(max(0, n - len(cs)))]
            random.shuffle(cs)
            plan = [random.choice(by_color[c]) for c in cs]
            per_color.update(cs)

        cond = (cond_names[(k - 1) % len(cond_names)] if balanced
                else random.choices(cond_names, weights=cond_w)[0])
        tilt_now = NOTE_TILT_TILTED if cond in ("tilted", "combined") else NOTE_TILT
        img, labels, n_new, metas = compose_kanban(board, layout, plan, tilt_now)
        img, factors = apply_condition(img, cond)
        W, H = img.size
        name = f"{stem}_{mode}{k:04d}"
        img.save(out_dir / "images" / f"{name}.jpg", quality=95)
        per_cond[cond] += 1
        notes_meta = []
        for j, mt in enumerate(metas):
            notes_meta.append(dict(instance_id=f"NOTE_{j + 1:03d}", **mt))
            per_ink[mt.get("ink_color", "unknown")] += 1
        (out_dir / "meta" / f"{name}.json").write_text(json.dumps(
            {"image_id": name, "width": W, "height": H, "condition": cond, "factors": factors,
             "board": stem, "columns": layout.get("names"), "notes": notes_meta},
            ensure_ascii=False, indent=1), encoding="utf-8")
        meta_rows.append(f"{name},{cond},{'+'.join(factors)},{len(labels)}")
        with open(out_dir / "labels" / f"{name}.txt", "w", encoding="utf-8") as f:
            for cid, pts, _ in labels:
                f.write(f"{cid} " + " ".join(
                    f"{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}" for x, y in pts) + "\n")
        if k <= PREVIEW_LIMIT:
            save_preview(img, labels, prev_dir / f"{name}.jpg")
        total_new += n_new
        total_occ += sum(1 for *_, occ in labels if occ > 0.01)
        per_class.update(cid for cid, *_ in labels)

    max_id = max(cmap.names) if cmap.names else max(n[0] for n in notes)
    (out_dir / "classes.txt").write_text(
        "\n".join(cmap.name(i) for i in range(max_id + 1)) + "\n", encoding="utf-8")

    (out_dir / "meta.csv").write_text("image_id,condition,factors,n_notes\n" + "\n".join(meta_rows) + "\n",
                                      encoding="utf-8")
    print(f"    สร้าง {NUM_IMAGES} ภาพ, วางโน้ต {total_new} ใบ (เฉลี่ย {total_new / NUM_IMAGES:.1f} ใบ/ภาพ, "
          f"ถูกบังบางส่วน {total_occ} ใบ, ไม่เกิน {MAX_OCCLUSION:.0%})")
    print("    จำนวนโน้ตใน label แยกตาม class:")
    for cid in sorted(per_class):
        print(f"        class {cid} ({cmap.name(cid)}): {per_class[cid]}")
    print("    สภาพถ่าย: " + ", ".join(f"{c} {per_cond[c]}" for c in cond_names))
    print("    สีหมึก: " + ", ".join(f"{k} {v}" for k, v in per_ink.most_common()))
    print(f"    ตรวจเส้น label: {prev_dir}")


def main_kanban():
    if not SEED_DIR.exists():
        print(f"ไม่พบโฟลเดอร์: {SEED_DIR}")
        return
    cmap = ClassMap()
    notes = load_notes(cmap)
    if not notes:
        print("ไม่พบโน้ตพื้นโปร่งใสใน seeds_augmented ให้รัน extract_and_augment_seeds.py ก่อน")
        return
    cnt = Counter(n[1] for n in notes)
    print("โน้ตที่ใช้วาง (ข้ามไฟล์ที่หมุนมาก): " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    boards = load_boards()
    print(f"พื้นหลัง: {'ภาพบอร์ดจริง %d ภาพจาก %s' % (len(boards), BOARD_DIR) if boards else 'บอร์ดจำลอง (ไม่พบ ' + str(BOARD_DIR) + ')'}")
    for mode in MODES:
        if mode not in ("same", "mixed"):
            print(f"ไม่รู้จักแบบ '{mode}' ข้าม")
            continue
        run_mode_kanban(mode, cmap, notes, boards)


def main_test_set(name, num, seed, mode, overwrite=False):
    r"""ชุดทดสอบสังเคราะห์สำหรับ E2 (ผลเสริม ไม่ใช่ E2 หลักที่ต้องวัดบนภาพจริง)
    -> AUCC\data\<name>\images, labels, meta (สภาพถ่ายเท่ากันทุกแบบ, seed คนละค่ากับชุดเทรน = ภาพไม่ซ้ำกับตอนเทรน)
    แล้วรัน: python scripts\ground_truth\make_gt.py <name> --src data\<name> --out data\test_<name>"""
    st_py, st_np = random.getstate(), np.random.get_state()   # คืนสถานะสุ่มเดิมทีหลัง (ไม่กระทบชุดเทรน)
    try:
        return _test_set(name, num, seed, mode, overwrite)
    finally:
        random.setstate(st_py); np.random.set_state(st_np)


def _test_set(name, num, seed, mode, overwrite):
    random.seed(seed); np.random.seed(seed)
    cmap = ClassMap()
    notes = load_notes(cmap)
    if not notes:
        print("ไม่พบโน้ตพื้นโปร่งใสใน seeds_augmented ให้รัน extract_and_augment_seeds.py ก่อน")
        return
    boards = load_boards()
    out = BASE / name
    if out.exists() and overwrite:
        import shutil
        shutil.rmtree(out, ignore_errors=True); shutil.rmtree(out.parent / f"{out.name}_preview", ignore_errors=True)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"มี {out} อยู่แล้ว ใช้ชื่ออื่น หรือลบโฟลเดอร์นั้นก่อน")
    run_mode_kanban(mode, cmap, notes, boards, out_dir=out, num_images=num, balanced=True)
    print(f"\nต่อไป: python scripts\\ground_truth\\make_gt.py {name} --src data\\{name} --out data\\test_{name}")
    return out


# ================= main =================
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="สร้างภาพสังเคราะห์ (ค่าเริ่มต้น = synthetic_same / synthetic_mixed สำหรับเทรน)")
    ap.add_argument("--test-set", metavar="ชื่อ", help="สร้างชุดทดสอบ E2 (เสริม) แทน เช่น synth_cond -> AUCC\\data\\synth_cond")
    ap.add_argument("--num", type=int, default=60, help="จำนวนภาพของชุดทดสอบ (ค่าเริ่มต้น 60 = 10 ภาพต่อสภาพ)")
    ap.add_argument("--seed", type=int, default=2026, help="seed ของชุดทดสอบ (ต้องไม่ใช่ SEED ของชุดเทรน)")
    ap.add_argument("--mode", default="mixed", choices=["mixed", "same"], help="แบบของชุดทดสอบ")
    a = ap.parse_args(argv or [])     # เรียกจาก prepare_experiment.py (sy.main()) = ไม่มีอาร์กิวเมนต์ -> ชุดเทรนตามเดิม
    if a.test_set:
        if a.seed == SEED:
            raise SystemExit("--seed ต้องต่างจาก SEED ของชุดเทรน ไม่งั้นได้ภาพซ้ำกับตอนเทรน")
        return main_test_set(a.test_set, a.num, a.seed, a.mode)
    if LAYOUT == "kanban":
        return main_kanban()
    for d in (INPUT_DIR, SEED_DIR):
        if not d.exists():
            print(f"ไม่พบโฟลเดอร์: {d}")
            return
    cmap = ClassMap()
    by_class = load_seeds(cmap)
    if not by_class:
        print("ไม่พบเมล็ดพื้นโปร่งใสใน seeds_augmented "
              "ให้รัน extract_and_augment_seeds.py เวอร์ชันใหม่ก่อน")
        return
    print("เมล็ดที่ใช้วาง:")
    for cid in sorted(by_class):
        print(f"    class {cid} ({cmap.name(cid)}): {len(by_class[cid])} ภาพ")

    bgs = load_backgrounds(cmap)
    if not bgs:
        print("ไม่พบภาพที่มี label ใน data สำหรับใช้เป็นพื้นหลัง")
        return
    n_pure = sum(1 for b in bgs if len(b["classes"]) == 1)
    print(f"ภาพพื้นหลังจาก data: {len(bgs)} ภาพ (มีเมล็ด class เดียวล้วน {n_pure} ภาพ)")

    for mode in MODES:
        if mode not in ("same", "mixed"):
            print(f"ไม่รู้จักแบบ '{mode}' ข้าม")
            continue
        run_mode(mode, cmap, by_class, bgs)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
