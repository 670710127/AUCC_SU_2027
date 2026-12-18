r"""
สร้าง Ground Truth ของชุดทดสอบ / validation ภาพบอร์ดจริง ตามสเปก Track 1 v2
(ใช้คู่กับคู่มือ LABELING_GUIDE.md และไฟล์ตั้งค่า labelme_aucc.yaml)

ข้อมูลเข้า (เลือกได้ 2 แบบ ต่อภาพ):
  1) LabelMe (แนะนำ): ภาพ + <ชื่อภาพ>.json คู่กันในโฟลเดอร์เดียว
       - flag ของภาพ  = สภาพถ่าย 1 อย่าง: normal / low_light / bright / uneven_shadow / tilted / combined
                         (+ blur ติ๊กเพิ่มได้ถ้าภาพเบลอ)
       - shape "stickynote" (polygon) = ขอบกระดาษทั้งแผ่น รวมบริเวณลายมือ 1 shape ต่อ 1 ใบ
         flag ของ shape = สีหมึก ink_blue / ink_red / ink_black (ติ๊กมากกว่า 1 = mixed, ไม่ติ๊ก = unknown)
         และสีกระดาษ (ไม่บังคับ) color_yellow / color_pink / ... ถ้าไม่ติ๊ก สคริปต์เดาจากสีให้
         และช่องบนบอร์ด (REV 3, ไม่บังคับ) col_backlog / col_todo / col_doing / col_review / col_done
         หรือ col_ambiguous (คาบเส้น ตัดสินไม่ได้) ถ้าไม่ติ๊ก สคริปต์หาช่องจาก board_template ให้
       - shape "corners" (polygon 4 จุด, ไม่บังคับ) = 4 มุมจริงของโน้ต เรียง TL, TR, BR, BL
         ใส่ Group ID เดียวกับ stickynote ใบนั้น ถ้าไม่ใส่ สคริปต์หา 4 มุมจาก polygon ให้ (corners_source = auto)
  2) Roboflow (COCO Segmentation): แตก zip ที่ export มาไว้ในโฟลเดอร์ต้นทาง (มี _annotations.coco.json + ภาพ)
       - วาด polygon รอบโน้ตแต่ละใบ ตั้งชื่อ class = สีหมึก: ink_blue / ink_red / ink_black / ink_mixed
         (class อื่น เช่น stickynote = หมึก unknown)
       - ช่องบนบอร์ด (ภาพถ่ายจริง กล้องขยับได้): ตี polygon/กล่อง 5 อันต่อภาพ class col_backlog / col_todo /
         col_doing / col_review / col_done ครอบพื้นที่แต่ละช่อง สคริปต์ดูว่าโน้ตอยู่ช่องไหนจากกรอบในภาพนั้นเอง
         ไม่ตี = ใช้ board_template.json (ใช้ได้เฉพาะกล้องตั้งนิ่งตำแหน่งเดียวกับภาพบอร์ดเปล่า)
         หรือภาพชื่อ ..._bg<N>_... (ภาพซ้อนบนรูปบอร์ดเปล่า N) ใช้ data\boards\*_<N>.json
       - 4 มุมหาจาก polygon ให้, สีกระดาษเดาจากภาพ
       - สภาพถ่าย: จาก conditions.csv (ถ้ามี) ไม่อย่างนั้นอ่านจากชื่อไฟล์ เช่น board01_lowlight_003.jpg
         (normal / lowlight / bright / shadow / tilted / combined, มีคำว่า blur = เบลอ)
       - ชื่อภาพตัดส่วน "_jpg.rf.xxxx" ที่ Roboflow เติมออกให้
  3) YOLO segmentation (.txt): ใช้ได้แต่ไม่มีสีหมึก (= unknown)
       สภาพถ่ายอ่านจาก conditions.csv ในโฟลเดอร์ต้นทาง (คอลัมน์: image,condition) หรือจากชื่อไฟล์

ผลลัพธ์ (OUT_DIR เช่น AUCC\data\test_real):
  images\            ภาพต้นฉบับ (ไม่ย่อ ไม่แก้สี)
  labels\            YOLO segmentation (polygon) คลาส 0 = stickynote  -> ใช้กับ ultralytics ได้ทันที
  gt\<image_id>.json GT เต็มต่อภาพ: polygon, bbox_xyxy, corners (TL,TR,BR,BL), rotation_deg,
                     note_color, ink_color_gt, gt_column_id / gt_column / gt_column_status, condition
                     (พิกัดอ้างอิงภาพต้นฉบับ)

ขอบเขตคอลัมน์ (REV 3): AUCC\data\board_template.json = ไฟล์ LabelMe ของภาพบอร์ดเปล่าจริง 1 ภาพ
  วาด polygon แต่ละช่อง ตั้งชื่อ label เป็น Backlog / Todo / Doing / Review / Done แล้ว Save As เป็นชื่อนี้
  (กล้องคงที่: พิกัดถูกย่อ/ขยายตามขนาดภาพ ถ้ากล้องขยับต้องลงทะเบียนภาพก่อน ยังไม่ได้ทำในสคริปต์นี้)
  ไม่มีไฟล์นี้และไม่ได้ติ๊ก col_* = gt_column_status "unassigned"
  notes_gt.csv       1 แถวต่อโน้ต (ใช้ทำ note_results.csv / วิเคราะห์แยกสีหมึก)
  test_meta.csv      1 แถวต่อภาพ: image_id, condition, blur, board, width, height, n_notes
  preview\           ภาพตรวจ GT (เส้น polygon เขียว, 4 มุม แดง + จุด TL) เปิดดูทุกภาพก่อนใช้
  แล้วรัน prepare_experiment.py ต่อ (test_real -> test:, real_val -> val:)

ติดตั้ง:  pip install pillow numpy opencv-python
ข้อมูลเข้า: แตก zip จาก Roboflow / วาง LabelMe ไว้ที่ AUCC\scripts\ground_truth\data\<ชุด>
           ชุด = val / test / synth (หรือชื่ออื่น) ผลออกที่ AUCC\data\real_val / test_real / test_synth (/ <ชื่อ>)
รัน:      python scripts\ground_truth\make_gt.py val            (ชุดเดียว)
          python scripts\ground_truth\make_gt.py val test synth (หลายชุด)
          python scripts\ground_truth\make_gt.py --help         (ตัวเลือกทั้งหมด)
"""

import csv
import json
import math
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

# ======================= ตำแหน่งไฟล์ =======================
SCRIPT_DIR = Path(__file__).resolve().parent      # AUCC\scripts\ground_truth
DATA_DIR = SCRIPT_DIR.parents[1] / "data"         # AUCC\data (สคริปต์อยู่ใน AUCC\scripts\ground_truth)

LABEL_DIR = SCRIPT_DIR / "data"                   # AUCC\scripts\ground_truth\data\<ชุด>  = ภาพ + label ที่ export มา

# ชุดที่รู้จัก: ชื่อที่พิมพ์ใน command line -> (โฟลเดอร์ผลลัพธ์ใน AUCC\data, ต้องระบุสภาพถ่ายไหม)
#   ผลลัพธ์อยู่ที่เดิม (prepare_experiment.py / โน้ตบุ๊กใช้ชื่อพวกนี้) | สภาพถ่ายบังคับเฉพาะชุดทดสอบ (แยกผล E2)
SPLITS = {
    "test":  ("test_real", True),    # ชุดทดสอบภาพจริง ~120 ภาพ (6 สภาพ x 20)
    "val":   ("real_val", False),    # validation คนละชุดกับ test ใช้เลือก epoch (ไม่ต้องใส่สภาพถ่าย)
    "synth": ("test_synth", True),   # ชุดลองระบบ: โน้ตสังเคราะห์ซ้อนบนรูปบอร์ดเปล่า
    "synth_cond": ("test_synth_cond", True),   # ชุด E2 สังเคราะห์จาก synthetic_overlap_seeds.py --test-set (สภาพจาก meta)
}
# ชื่ออื่น (เช่น test2): ต้นทาง data\<ชื่อ> -> ผลลัพธ์ AUCC\data\<ชื่อ> (ไม่บังคับสภาพถ่าย ใส่ --need-condition ถ้าต้องการ)

# ======================= ตั้งค่า =======================
CONDITIONS = ["normal", "low_light", "bright", "uneven_shadow", "tilted", "combined"]
INK_COLORS = ["blue", "red", "black"]               # ปากกาสีน้ำตราม้า (สเปก v2)
NOTE_COLOR_HUES = {"yellow": 52, "pink": 330, "green": 85, "blue": 200, "orange": 28, "purple": 268}
NOTE_LABELS = {"stickynote", "note", "sticky_note"}  # ชื่อ label ของโน้ตที่ยอมรับ
CORNER_LABEL = "corners"
BOARD_LABELS = {"board", "board_corners", "board_corner", "whiteboard", "kanban_board"}   # class มุมบอร์ด -> ข้าม (ไม่นับเป็นโน้ต)
COLUMNS = ["Backlog", "Todo", "Doing", "Review", "Done"]   # column_id 0–4 ตามสเปก REV 3 (ซ้ายไปขวา)
BOARD_TEMPLATE = DATA_DIR / "board_template.json"
BOARD_DIR = DATA_DIR / "boards"   # ภาพบอร์ดเปล่าหลายแบบ + json ช่อง (ชื่อลงท้าย _1, _2, ...) ใช้กับภาพชื่อ ..._bg1_... / board01_...
BOARD_NUM_RE = re.compile(r"(?:^|[^a-z])bg0*(\d+)", re.I)   # เฉพาะภาพที่ "ซ้อนบนรูปบอร์ดเปล่า" bg<N> (ตำแหน่งตรงกันเป๊ะ)
AMBIGUOUS_FRAC = 0.70   # สัดส่วนพื้นที่ mask ในช่องที่มากที่สุดต่ำกว่านี้ = คาบเส้น -> ambiguous
BOARD_RE = re.compile(r"(board\d+|layout\d+|bg\d+)", re.I)   # ชื่อไฟล์ขึ้นต้น board01_... = การจัดวางบอร์ด
PREVIEW = True
# ขอบเขตช่องอัตโนมัติ: ภาพที่ไม่ได้ตี col_* / ไม่มี board_template.json / ไม่ใช่ภาพ bg<N>
#   -> หาเองด้วย EasyOCR อ่านหัวข้อ Backlog/Todo/Doing/Review/Done + หาเส้นแบ่งแนวตั้ง (column_assign.py ตัวเดียวกับ pipeline)
#   ช่องที่ตีเองใน Roboflow/LabelMe (col_*) ยังใช้ก่อนเสมอ | ต้อง pip install easyocr shapely (ครั้งแรกโหลดโมเดล OCR ~100 MB)
AUTO_COLUMNS = True
CA_DIRS = [SCRIPT_DIR.parent / "pipeline", SCRIPT_DIR.parents[1] / "final" / "seg"]   # ที่หา column_assign.py
CLEAN_OUT = True        # ลบโฟลเดอร์ผลลัพธ์เดิมก่อนสร้างใหม่
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# =======================================================


def order_corners(pts):
    """เรียง 4 จุดเป็น TL, TR, BR, BL (TL = มุมที่ x+y น้อยสุดหลังเรียงตามเข็มนาฬิกา)"""
    pts = np.asarray(pts, np.float64).reshape(4, 2)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)


def corners_from_polygon(poly):
    """หา 4 มุมจาก polygon: approxPolyDP (เพิ่ม epsilon จนเหลือ 4 จุด) ไม่ได้ -> minAreaRect"""
    c = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for f in np.linspace(0.01, 0.1, 19):
        ap = cv2.approxPolyDP(hull, f * peri, True)
        if len(ap) == 4:
            return order_corners(ap.reshape(4, 2)), "auto_approx"
        if len(ap) < 4:
            break
    return order_corners(cv2.boxPoints(cv2.minAreaRect(c))), "auto_minrect"


def rotation_deg(corners):
    """มุมของขอบบน (TL -> TR) เทียบแนวนอน หน่วยองศา ในพิกัดภาพ (y ชี้ลง): ค่าลบ = ขอบบนเชิดขึ้นทางขวา"""
    (x1, y1), (x2, y2) = corners[0], corners[1]
    return math.degrees(math.atan2(y2 - y1, x2 - x1))


def guess_note_color(rgb, poly):
    """เดาสีกระดาษจาก hue เฉลี่ย (ตัดหมึกที่มืดออก)"""
    m = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(poly, np.int32)], 1)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.float64)
    px = hsv[m > 0]
    if len(px) < 20:
        return "unknown"
    px = px[px[:, 2] >= 0.6 * np.median(px[:, 2])]
    px = px[px[:, 1] > 40] if (px[:, 1] > 40).sum() > 20 else px
    ang = px[:, 0] * 2 * np.pi / 255
    h = math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360
    return min(NOTE_COLOR_HUES, key=lambda k: min(abs(h - NOTE_COLOR_HUES[k]), 360 - abs(h - NOTE_COLOR_HUES[k])))


def ink_from_flags(flags):
    inks = [k for k in INK_COLORS if flags.get(f"ink_{k}")]
    return "mixed" if len(inks) > 1 else (inks[0] if inks else "unknown")


def read_labelme(js_path, W, H):
    d = json.loads(js_path.read_text(encoding="utf-8"))
    flags = d.get("flags") or {}
    conds = [c for c in CONDITIONS if flags.get(c)]
    notes, corners_by_group = [], {}
    for s in d.get("shapes", []):
        lab = (s.get("label") or "").strip().lower()
        pts = [(float(x), float(y)) for x, y in s.get("points", [])]
        if s.get("shape_type") == "rectangle" and len(pts) == 2:
            (x1, y1), (x2, y2) = pts
            pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if lab == CORNER_LABEL:
            if len(pts) == 4:
                corners_by_group[s.get("group_id")] = order_corners(pts)
            continue
        if lab in NOTE_LABELS and len(pts) >= 3:
            sf = s.get("flags") or {}
            color = next((k for k in NOTE_COLOR_HUES if sf.get(f"color_{k}")), None)
            cols = [i for i, c in enumerate(COLUMNS) if sf.get(f"col_{c.lower()}")]
            col = ("ambiguous" if sf.get("col_ambiguous") or len(cols) > 1 else cols[0] if cols else None)
            notes.append({"polygon": pts, "group_id": s.get("group_id"), "ink_color_gt": ink_from_flags(sf),
                          "note_color": color, "box_only": s.get("shape_type") == "rectangle", "column": col})
    for n in notes:
        g = n.pop("group_id")
        if g is not None and g in corners_by_group:
            n["corners"], n["corners_source"] = corners_by_group[g], "manual"
    return notes, (conds[0] if len(conds) == 1 else ("+".join(conds) if conds else "")), bool(flags.get("blur"))


def read_yolo(txt, W, H):
    notes = []
    for line in txt.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        n = [float(x) for x in v[1:]]
        if len(n) == 4:                       # bbox xywh -> สี่เหลี่ยม (ไม่ใช่ mask จริง)
            cx, cy, w, h = n
            pts = [((cx - w / 2) * W, (cy - h / 2) * H), ((cx + w / 2) * W, (cy - h / 2) * H),
                   ((cx + w / 2) * W, (cy + h / 2) * H), ((cx - w / 2) * W, (cy + h / 2) * H)]
            box_only = True
        else:
            pts = [(n[i] * W, n[i + 1] * H) for i in range(0, len(n) - 1, 2)]
            box_only = False
        notes.append({"polygon": pts, "ink_color_gt": "unknown", "note_color": None, "box_only": box_only,
                      "column": None})
    return notes


def load_template(path=None):
    """อ่าน board_template.json (LabelMe ของบอร์ดเปล่า) -> (ขนาดภาพ, {column_id: polygon})"""
    path = path or BOARD_TEMPLATE
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    polys = {}
    for s in d.get("shapes", []):
        idx = column_index(s.get("label"))
        pts = [(float(x), float(y)) for x, y in s.get("points", [])]
        if s.get("shape_type") == "rectangle" and len(pts) == 2:
            (x1, y1), (x2, y2) = pts
            pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if idx is not None and len(pts) >= 3:
            polys[idx] = pts
    if not polys:
        return None
    missing = [COLUMNS[i] for i in range(len(COLUMNS)) if i not in polys]
    if missing and path == BOARD_TEMPLATE:
        print(f"!! {path.name} ไม่มีช่อง {missing}")
    return (d.get("imageWidth"), d.get("imageHeight")), polys


_TPL_CACHE = {}


def template_for(image_id, default):
    """ภาพซ้อนบนรูปบอร์ดเปล่า: ชื่อภาพมี bg<N> -> ใช้ data/boards/*_<N>.json (polygon ช่องของบอร์ดเปล่าภาพที่ N)
    ไม่เจอ -> board_template.json คืน (template, ชื่อไฟล์)"""
    m = BOARD_NUM_RE.search(image_id)
    if m and BOARD_DIR.exists():
        n = int(m.group(1))
        if n not in _TPL_CACHE:
            c = [p for p in BOARD_DIR.glob("*.json") if re.search(rf"_0*{n}$", p.stem)]
            _TPL_CACHE[n] = (load_template(c[0]), c[0].name) if len(c) == 1 else (None, None)
        if _TPL_CACHE[n][0]:
            return _TPL_CACHE[n]
    return default, (BOARD_TEMPLATE.name if default else None)


_CA = None


def auto_columns(rgb, note_polys):
    """EasyOCR หัวข้อ + เส้นแบ่ง -> (template แบบเดียวกับ load_template, สถานะ) | ใช้ไม่ได้ -> (None, เหตุผล)"""
    global _CA
    if _CA is None:
        for d in CA_DIRS:
            if (d / "column_assign.py").exists():
                sys.path.insert(0, str(d))
                break
        try:
            import column_assign
            column_assign.get_ocr()
            _CA = column_assign
        except Exception as e:                       # ไม่มี easyocr/shapely หรือหาไฟล์ไม่เจอ -> ปิดการหาช่องอัตโนมัติ
            _CA = False
            print(f"!! หาช่องอัตโนมัติไม่ได้ ({type(e).__name__}: {e})\n"
                  "   ติดตั้งก่อน: pip install easyocr shapely  แล้วรันใหม่ (หรือตั้ง AUTO_COLUMNS = False)")
    if not _CA:
        return None, "unavailable"
    det = _CA.detect_columns(rgb, [np.asarray(p, float) for p in note_polys])
    if not det.get("polygons"):
        return None, det.get("status", "failed")
    H, W = rgb.shape[:2]
    polys = {COLUMNS.index(k): [tuple(map(float, xy)) for xy in np.asarray(v).reshape(-1, 2)]
             for k, v in det["polygons"].items() if k in COLUMNS}
    return ((W, H), polys), det.get("status", "ok")


def assign_column(poly, W, H, template):
    """หาช่องของโน้ตจากสัดส่วนพื้นที่ mask ในแต่ละช่อง -> (column_id หรือ None, status)"""
    if not template:
        return None, "unassigned"
    (tw, th), polys = template
    sx, sy = W / (tw or W), H / (th or H)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.asarray(poly, np.int32)], 1)
    area = max(1, int(m.sum()))
    frac, union = {}, np.zeros((H, W), np.uint8)
    for cid, cp in polys.items():
        cm = np.zeros((H, W), np.uint8)
        cv2.fillPoly(cm, [np.asarray([(x * sx, y * sy) for x, y in cp], np.int32)], 1)
        frac[cid] = float((m & cm).sum())
        union |= cm
    inside = float((m & union).sum())
    if not frac or inside < 0.3 * area:              # อยู่นอกพื้นที่ช่องเกือบทั้งใบ
        return None, "unassigned"
    # คิดสัดส่วนเฉพาะส่วนที่อยู่ในพื้นที่ช่อง (ส่วนที่ยื่นขึ้นไปทับแถบหัวข้อไม่นับ)
    frac = {k: v / inside for k, v in frac.items()}
    best = max(frac, key=frac.get)
    return (best, "assigned") if frac[best] >= AMBIGUOUS_FRAC else (None, "ambiguous")


RF_SUFFIX = re.compile(r"_(jpe?g|png|bmp|webp)\.rf\.[0-9a-zA-Z]+$", re.I)
COND_ALIASES = [("uneven_shadow", ["uneven_shadow", "unevenshadow", "uneven", "shadow"]),
                ("low_light", ["low_light", "lowlight", "low", "dark"]),
                ("combined", ["combined", "combine", "combo"]),
                ("bright", ["bright", "glare"]),
                ("tilted", ["tilted", "tilt"]),
                ("normal", ["normal"])]


def clean_id(stem):
    """ตัดส่วนที่ Roboflow เติมท้ายชื่อ เช่น board01_normal_003_jpg.rf.ab12cd -> board01_normal_003"""
    return RF_SUFFIX.sub("", stem)


def cond_from_name(image_id):
    """เดาสภาพถ่ายจากชื่อไฟล์ คืน (condition, blur)"""
    toks = [t for t in re.split(r"[^a-z]+", image_id.lower()) if t]
    j = "_".join(toks)
    for cond, keys in COND_ALIASES:
        if any(k in toks or ("_" in k and k in j) for k in keys):
            return cond, "blur" in toks
    return "", "blur" in toks


def column_index(name):
    """ชื่อ label ของพื้นที่ช่อง: col_backlog / Backlog / col_todo ... -> column_id (ไม่ใช่ = None)"""
    n = (name or "").strip().lower().replace("-", "_").replace(" ", "_")
    n = n[4:] if n.startswith("col_") else n
    n = {"to_do": "todo"}.get(n, n)
    return next((i for i, c in enumerate(COLUMNS) if c.lower() == n), None)


def load_coco(src):
    """อ่าน COCO Segmentation (เช่น export จาก Roboflow) ทุกไฟล์ใต้ src
    -> {path ภาพ: (notes, (w, h), {column_id: polygon ช่องที่ตีในภาพนั้น})}"""
    out = {}
    for js in sorted(src.rglob("*.json")):
        try:
            d = json.loads(js.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not (isinstance(d, dict) and "images" in d and "annotations" in d and "categories" in d):
            continue
        cats = {c["id"]: (c.get("name") or "").strip().lower() for c in d["categories"]}
        by_img = {}
        for a in d["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            notes, cols = [], {}
            for a in by_img.get(im["id"], []):
                name = cats.get(a.get("category_id"), "")
                ci = column_index(name)
                if ci is not None:                        # พื้นที่ช่องบนบอร์ด (ไม่ใช่โน้ต)
                    seg = a.get("segmentation")
                    q = max(seg, key=len) if isinstance(seg, list) and seg else None
                    if q and len(q) >= 6:
                        cols[ci] = [(float(q[i]), float(q[i + 1])) for i in range(0, len(q) - 1, 2)]
                    else:
                        x, y, w, h = a["bbox"]
                        cols[ci] = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                    continue
                if name in BOARD_LABELS:                  # มุมบอร์ดทั้งแผ่น (ใช้ใน final/seg/board_rectify.py) ไม่ใช่โน้ต
                    continue
                ink = name[4:] if name.startswith("ink_") else name
                ink = "none" if ink in ("none", "blank") else (ink if ink in INK_COLORS + ["mixed"] else "unknown")
                seg = a.get("segmentation")
                polys = [q for q in seg if len(q) >= 6] if isinstance(seg, list) else []
                if polys:
                    q = max(polys, key=lambda q: cv2.contourArea(np.asarray(q, np.float32).reshape(-1, 2)))
                    pts = [(float(q[i]), float(q[i + 1])) for i in range(0, len(q) - 1, 2)]
                    box_only = False
                else:                                     # ไม่มี polygon มีแต่กรอบ
                    x, y, w, h = a["bbox"]
                    pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                    box_only = True
                notes.append({"polygon": pts, "ink_color_gt": ink, "note_color": None, "box_only": box_only,
                              "column": None})
            out[(js.parent / im["file_name"]).resolve()] = (notes, (im.get("width"), im.get("height")), cols)
    return out


def find_yolo(img):
    for cand in [img.with_suffix(".txt"), img.parent.parent / "labels" / f"{img.stem}.txt"]:
        if cand.exists():
            return cand
    return None


def run_job(src, out, need_cond=True):
    if not src.exists():
        print(f"ข้าม: ไม่พบ {src}")
        return
    print(f"\n=== {src} -> {out} ===")
    if CLEAN_OUT and out.exists():
        shutil.rmtree(out)
    for d in ["images", "labels", "gt"] + (["preview"] if PREVIEW else []):
        (out / d).mkdir(parents=True, exist_ok=True)
    cond_csv = {}
    if (src / "conditions.csv").exists():
        for r in csv.DictReader((src / "conditions.csv").open(encoding="utf-8-sig")):
            cond_csv[clean_id(Path(r.get("image", "")).stem)] = (r.get("condition") or "").strip()

    meta_rows, note_rows, problems = [], [], []
    per_cond, per_ink, per_src, per_col, per_auto = Counter(), Counter(), Counter(), Counter(), Counter()
    template = load_template()
    coco = load_coco(src)
    if coco:
        print(f"พบ label แบบ COCO (Roboflow) {len(coco)} ภาพ")
    nb = len(list(BOARD_DIR.glob("*.json"))) if BOARD_DIR.exists() else 0
    print("ขอบเขตคอลัมน์: " + (f"{BOARD_TEMPLATE.name} ({len(template[1])} ช่อง)" if template
                                else "ไม่มี board_template.json")
          + (f" + ภาพชื่อ bg<N> ใช้ช่อง จาก boards\\ {nb} ไฟล์" if nb else ""))
    imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
    for img_path in imgs:
        image_id = clean_id(img_path.stem)
        im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        W, H = im.size
        js = img_path.with_suffix(".json")
        blur = False
        img_tpl = None                                        # ช่องบนบอร์ดที่ตีไว้ในภาพนี้เอง (ดีที่สุด)
        if js.exists():
            notes, cond, blur = read_labelme(js, W, H)        # LabelMe หมุนภาพตาม EXIF ก่อนตี label เหมือนกัน
            lm = load_template(js)
            if lm and lm[1]:
                img_tpl = ((lm[0][0] or W, lm[0][1] or H), lm[1])
        elif img_path.resolve() in coco:
            notes, (cw, ch), img_cols = coco[img_path.resolve()]
            if img_cols:
                img_tpl = ((cw or W, ch or H), img_cols)
            if cw and ch and (cw, ch) != (W, H):              # ขนาดใน json ไม่ตรงภาพ -> ย่อ/ขยายพิกัดตาม
                for n in notes:
                    n["polygon"] = [(x * W / cw, y * H / ch) for x, y in n["polygon"]]
            cond, blur = cond_csv.get(image_id) or cond_from_name(image_id)[0], cond_from_name(image_id)[1]
        else:
            y = find_yolo(img_path)
            if not y:
                problems.append(f"{img_path.name}: ไม่มี label (ข้าม)")
                continue
            notes, cond = read_yolo(y, W, H), cond_csv.get(image_id) or cond_from_name(image_id)[0]
        # ภาพสังเคราะห์จาก synthetic_overlap_seeds.py (มี meta/<ชื่อภาพ>.json): สภาพถ่าย / เบลอ / ช่อง / หมึก / สีกระดาษ
        # มาจากตัวสร้างโดยตรง (ไม่ต้องใส่ conditions.csv หรือหาช่องด้วย OCR)
        meta_board = None
        mf = next((c for c in [img_path.parent.parent / "meta" / f"{img_path.stem}.json",
                               img_path.parent / "meta" / f"{img_path.stem}.json"] if c.exists()), None)
        if mf:
            meta = json.loads(mf.read_text(encoding="utf-8"))
            cond = meta.get("condition") or cond
            blur = "blur" in (meta.get("factors") or [])
            meta_board = meta.get("board")
            mn = meta.get("notes") or []
            if len(mn) == len(notes):                         # label กับ meta เรียงคู่กันทีละใบ
                for n, m in zip(notes, mn):
                    cid = m.get("column_id")
                    if cid is not None:
                        n["column"] = "ambiguous" if cid == -1 else int(cid)
                        n["column_src"] = "meta"
                    if n["ink_color_gt"] == "unknown" and m.get("ink_color"):
                        n["ink_color_gt"] = m["ink_color"]
                    n["note_color"] = n["note_color"] or m.get("note_color")
                per_auto["meta"] += 1
            else:
                problems.append(f"{img_path.name}: meta มีโน้ต {len(mn)} ใบ แต่ label มี {len(notes)} ใบ (ใช้แค่สภาพถ่าย)")
        if need_cond and cond not in CONDITIONS:
            problems.append(f"{img_path.name}: สภาพถ่าย '{cond or '-'}' ไม่ถูกต้อง (ต้องเลือก 1 อย่างจาก {CONDITIONS})")
        if not notes:
            problems.append(f"{img_path.name}: ไม่มีโน้ตใน label")
        rgb = np.array(im)
        bm = BOARD_RE.search(image_id)
        if img_tpl:
            tpl, tpl_name = img_tpl, "image"
            if len(img_tpl[1]) < len(COLUMNS):
                problems.append(f"{img_path.name}: ตีช่องบนบอร์ดไว้ {len(img_tpl[1])}/{len(COLUMNS)} ช่อง")
        else:
            tpl, tpl_name = template_for(image_id, template)
        if tpl is None and meta_board and (BOARD_DIR / f"{meta_board}.json").exists():   # บอร์ดเปล่าที่ใช้สร้างภาพนี้
            tpl, tpl_name = load_template(BOARD_DIR / f"{meta_board}.json"), f"{meta_board}.json"
        if tpl is None and AUTO_COLUMNS and notes:
            tpl, st = auto_columns(rgb, [n["polygon"] for n in notes])
            if tpl:
                tpl_name = "auto_ocr"
                per_auto[st] += 1
                if st != "ok" or len(tpl[1]) < len(COLUMNS):
                    problems.append(f"{img_path.name}: หาช่องอัตโนมัติได้ {len(tpl[1])}/{len(COLUMNS)} ช่อง ({st}) ตรวจใน preview")
            elif st != "unavailable":
                per_auto["failed"] += 1
                problems.append(f"{img_path.name}: หาช่องอัตโนมัติไม่ได้ (อ่านหัวข้อได้ < 2 คำ) -> ตีกรอบ col_* เอง")
        out_notes = []
        # เรียงโน้ตจากซ้ายไปขวา บนลงล่าง เพื่อให้ instance_id คงที่
        notes.sort(key=lambda n: (round(min(p[0] for p in n["polygon"]) / (W / 12)), min(p[1] for p in n["polygon"])))
        for j, n in enumerate(notes, 1):
            poly = np.asarray(n["polygon"], np.float64)
            if "corners" not in n:
                n["corners"], n["corners_source"] = corners_from_polygon(poly)
            if n["box_only"]:
                problems.append(f"{img_path.name} NOTE_{j:03d}: เป็นกรอบสี่เหลี่ยม ไม่ใช่ polygon (Mask IoU จะไม่ถูกต้อง)")
            color = n["note_color"] or guess_note_color(rgb, poly)
            if n["column"] == "ambiguous":
                col_id, col_status, col_src = None, "ambiguous", n.get("column_src", "manual")
            elif n["column"] is not None:
                col_id, col_status, col_src = n["column"], "assigned", n.get("column_src", "manual")
            else:
                col_id, col_status = assign_column(poly, W, H, tpl)
                col_src = (tpl_name if tpl_name in ("image", "auto_ocr") else "template") if tpl else "none"
            x1, y1 = poly.min(0)
            x2, y2 = poly.max(0)
            rec = {"instance_id": f"NOTE_{j:03d}",
                   "bbox_xyxy": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                   "corners": [[round(float(a), 1), round(float(b), 1)] for a, b in n["corners"]],
                   "corners_source": n["corners_source"],
                   "rotation_deg": round(rotation_deg(n["corners"]), 2),
                   "note_color": color, "ink_color_gt": n["ink_color_gt"],
                   "gt_column_id": col_id, "gt_column": COLUMNS[col_id] if col_id is not None else None,
                   "gt_column_status": col_status, "gt_column_source": col_src,
                   "polygon": [[round(float(a), 1), round(float(b), 1)] for a, b in poly],
                   "mask_type": "box" if n["box_only"] else "polygon"}
            out_notes.append(rec)
            per_ink[rec["ink_color_gt"]] += 1
            per_src[rec["corners_source"]] += 1
            per_col[rec["gt_column"] or col_status] += 1
            note_rows.append({"image_id": image_id, "condition": cond, "instance_id": rec["instance_id"],
                              "bbox_xyxy": json.dumps(rec["bbox_xyxy"]), "corners": json.dumps(rec["corners"]),
                              "corners_source": rec["corners_source"], "rotation_deg": rec["rotation_deg"],
                              "note_color": color, "ink_color_gt": rec["ink_color_gt"],
                              "gt_column_id": "" if col_id is None else col_id, "gt_column": rec["gt_column"] or "",
                              "gt_column_status": col_status, "gt_column_source": col_src, "mask_type": rec["mask_type"]})

        dst_img = out / "images" / f"{image_id}{img_path.suffix.lower()}"
        if Image.open(img_path).size == (W, H):
            shutil.copy2(img_path, dst_img)               # ไม่บีบอัดซ้ำ
        else:
            im.save(dst_img, quality=95)                  # ภาพที่ EXIF หมุน: บันทึกแบบหมุนแล้ว ให้ตรงกับพิกัด
        with open(out / "labels" / f"{image_id}.txt", "w", encoding="utf-8") as f:
            for rec in out_notes:
                f.write("0 " + " ".join(f"{min(max(a / W, 0), 1):.6f} {min(max(b / H, 0), 1):.6f}"
                                        for a, b in rec["polygon"]) + "\n")
        gt = {"image_id": image_id, "file": dst_img.name, "width": W, "height": H, "condition": cond, "blur": blur,
              "board": bm.group(1) if bm else "", "pen_brand": "Horse", "allowed_ink_colors": INK_COLORS,
              "columns": COLUMNS, "board_template": tpl_name,
              # ขอบเขตช่องของบอร์ด (พิกัดภาพนี้) ให้ evaluator ใช้จัดช่องให้ผลทำนายแบบเดียวกับ GT (pipeline ขั้น 05)
              "column_polygons": ({COLUMNS[k]: [[round(x * W / (tpl[0][0] or W), 1), round(y * H / (tpl[0][1] or H), 1)]
                                                for x, y in v] for k, v in sorted(tpl[1].items())} if tpl else None),
              "notes": out_notes}
        (out / "gt" / f"{image_id}.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1), encoding="utf-8")
        meta_rows.append({"image_id": image_id, "condition": cond, "blur": int(blur), "board": gt["board"],
                          "width": W, "height": H, "n_notes": len(out_notes)})
        per_cond[cond or "-"] += 1

        if PREVIEW:
            pv = im.copy()
            d = ImageDraw.Draw(pv)
            lw = max(2, W // 500)
            if gt["column_polygons"]:                   # ขอบเขตช่อง (ฟ้า) + ชื่อช่อง ตรวจว่าตรงกับเส้นบนบอร์ด
                for cname, cp in gt["column_polygons"].items():
                    pts = [tuple(p) for p in cp]
                    d.line(pts + [pts[0]], fill=(0, 120, 255), width=lw)
                    d.text((pts[0][0] + 2 * lw, pts[0][1] + 2 * lw), cname + (" (auto_ocr)" if tpl_name == "auto_ocr" else ""), fill=(0, 120, 255),
                           font_size=max(14, W // 60))
            for rec in out_notes:
                pts = [tuple(p) for p in rec["polygon"]]
                d.line(pts + [pts[0]], fill=(0, 220, 0), width=lw)
                cs = [tuple(p) for p in rec["corners"]]
                d.line(cs + [cs[0]], fill=(255, 0, 0), width=max(1, lw // 2))
                r = lw * 3
                d.ellipse([cs[0][0] - r, cs[0][1] - r, cs[0][0] + r, cs[0][1] + r], fill=(255, 0, 0))
                d.text((cs[0][0] + r, cs[0][1] + r),
                       f"{rec['instance_id'][-3:]} {rec['ink_color_gt']} {rec['gt_column'] or rec['gt_column_status']}",
                       fill=(255, 0, 0), font_size=max(12, W // 80))
            d.text((10, 10), f"{image_id} | {cond} | {len(out_notes)} notes", fill=(255, 0, 0), font_size=max(14, W // 50))
            pv.thumbnail((1600, 1600))
            pv.save(out / "preview" / f"{image_id}.jpg", quality=85)

    def write_csv(path, rows):
        if rows:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    write_csv(out / "test_meta.csv", meta_rows)
    write_csv(out / "notes_gt.csv", note_rows)

    print(f"ภาพ {len(meta_rows)} ภาพ, โน้ต {len(note_rows)} ใบ "
          f"(เฉลี่ย {len(note_rows) / max(1, len(meta_rows)):.1f} ใบ/ภาพ)")
    if need_cond:
        print("สภาพถ่าย: " + ", ".join(f"{c} {per_cond.get(c, 0)}" for c in CONDITIONS + ["-"] if per_cond.get(c) or c in CONDITIONS))
    print("สีหมึก: " + ", ".join(f"{k} {v}" for k, v in per_ink.most_common()))
    print("ที่มาของ 4 มุม: " + ", ".join(f"{k} {v}" for k, v in per_src.most_common()))
    if per_auto:
        print("ที่มาของช่อง/สภาพถ่าย (meta = จากตัวสร้างภาพสังเคราะห์, ok/partial/failed = EasyOCR): " + ", ".join(f"{k} {v}" for k, v in per_auto.most_common()) + " ภาพ")
    print("คอลัมน์ (GT): " + ", ".join(f"{k} {per_col[k]}" for k in COLUMNS + ["ambiguous", "unassigned"] if per_col.get(k)))
    if problems:
        print(f"\n!! ต้องตรวจ {len(problems)} รายการ:")
        for p in problems[:50]:
            print("   -", p)
    print(f"\nเปิดดู {out / 'preview'} ทุกภาพ: เส้นเขียว = mask, กรอบแดง = 4 มุม (จุดแดง = TL)")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="สร้าง GT จาก label (Roboflow COCO / LabelMe / YOLO) ใน scripts\\ground_truth\\data\\<ชุด>",
        epilog="ตัวอย่าง: python make_gt.py val   |   python make_gt.py test synth   |   python make_gt.py test2 --need-condition")
    ap.add_argument("splits", nargs="+", metavar="ชุด",
                    help="val / test / synth หรือชื่ออื่น = ชื่อโฟลเดอร์ใน scripts\\ground_truth\\data (ใส่หลายชุดได้)")
    ap.add_argument("--src", help="โฟลเดอร์ label เอง (ใช้ได้เมื่อใส่ชุดเดียว)")
    ap.add_argument("--out", help="โฟลเดอร์ผลลัพธ์เอง (ใช้ได้เมื่อใส่ชุดเดียว)")
    ap.add_argument("--need-condition", action="store_true", help="บังคับสภาพถ่าย (ชุด test/synth บังคับอยู่แล้ว)")
    ap.add_argument("--no-condition", action="store_true", help="ไม่ตรวจสภาพถ่าย")
    ap.add_argument("--no-auto-columns", action="store_true", help="ไม่หาช่องด้วย EasyOCR")
    a = ap.parse_args(argv)
    if (a.src or a.out) and len(a.splits) > 1:
        ap.error("--src / --out ใช้ได้เมื่อใส่ชุดเดียว")
    global AUTO_COLUMNS
    if a.no_auto_columns:
        AUTO_COLUMNS = False
    for sp in a.splits:
        out_name, need = SPLITS.get(sp, (sp, False))
        need = (need or a.need_condition) and not a.no_condition
        if a.src:
            src = Path(a.src)
        else:
            cands = [LABEL_DIR / sp, LABEL_DIR / f"label_{sp}", DATA_DIR / f"label_{sp}",   # ที่ใหม่ก่อน แล้วที่เดิม
                     DATA_DIR / sp]                                                          # ผลจากตัวสร้างภาพสังเคราะห์
            src = next((c for c in cands if c.exists()), cands[0])
            if src.parent == DATA_DIR and src.name.startswith("label_"):
                print(f"(ใช้โฟลเดอร์เดิม {src} ย้ายไป {LABEL_DIR / sp} ได้)")
        out = Path(a.out) if a.out else DATA_DIR / out_name
        if not src.exists():
            print(f"!! ไม่พบ {src}  -> แตก zip จาก Roboflow ไว้ที่ {LABEL_DIR / sp}")
            continue
        run_job(src, out, need)


if __name__ == "__main__":
    main()
