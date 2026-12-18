import matplotlib; matplotlib.use('Agg')
display = print


print('===== # 2) ตั้งค่า', flush=True)
# 2) ตั้งค่า ======================================================================
from pathlib import Path

# --- ชุดทดสอบ (ต้องมี images/ + gt/*.json จาก make_gt.py) เลือก 1 อย่าง ---
TEST_ZIP = Path(r"/content/drive/MyDrive/AUCC/test_zip.zip")
TEST_DIR = None
                           # ชุดที่ตั้งไว้ยังไม่มี GT (ยังไม่ได้ตี label) -> ช่อง 3 ใช้ test_synth.zip แทนให้เอง
DATASET_NAME = "test_synth"

# --- ที่เก็บผล ---
TRAIN_DIR = Path(r"/tmp/aucc_eval_nqi0ptqv/train_runs")
EVAL_DIR  = Path(r"paper/results/eval_runs")

# --- โมเดลที่เทียบ (ปิดตัวไหนให้ใส่ # หน้าบรรทัด) ---
def find_weights(stem, prefer=("best.pt", "best.onnx")):
    """หา weights ของโมเดลที่เทรนไว้ใน TRAIN_DIR/weights/<stem>*/ (ชื่อโฟลเดอร์ต่อท้ายด้วย _exp_xxx)
    เจอหลายโฟลเดอร์ (เช่น รอบเก่า + รอบข้อมูลใหม่ _newdata) -> ใช้ไฟล์ที่ใหม่ที่สุด"""
    for f in prefer:
        hits = list((TRAIN_DIR / "weights").glob(f"{stem}*/{f}"))
        if hits:
            return max(hits, key=lambda p: p.stat().st_mtime)
    return TRAIN_DIR / "weights" / f"{stem}_exp_FINAL" / prefer[0]

# --- โมเดลที่เทียบ (ปิดตัวไหนให้ใส่ # หน้าบรรทัด) ---
# คู่มือวิจัย E1: อย่างน้อย 3 ตระกูล = YOLO-seg (one-stage) | Mask R-CNN (two-stage) | SAM-based (foundation, zero-shot)
#                  + Gemini (VLM บน cloud) + OpenCV (baseline ดั้งเดิม ไม่ใช้ deep learning)
MODELS = {"Mask R-CNN": ("maskrcnn", None), "YOLO11m-seg": ("yolo", Path(r"/content/drive/MyDrive/AUCC/weight/best.pt")), "GDINO+SAM2": ("gdino_sam2", None), "OpenCV": ("opencv", None)}
import torch as _t
HAS_GPU = _t.cuda.is_available()
YOLO_DEVICE = 0 if HAS_GPU else "cpu"   # E1: ทุกโมเดล deep learning วัดบนอุปกรณ์เดียวกัน (GPU T4) จึงเทียบ latency กันได้
                                        # อยากได้ตัวเลข server ไม่มี GPU: ตั้ง "cpu" + ใช้ best.onnx (ทุกโมเดลต้อง CPU ด้วย)
IMGSZ = 640                # ต้องตรงกับตอนเทรน

# --- Mask R-CNN (two-stage, torchvision) : fine-tune บนข้อมูลเทรนชุดเดียวกับ YOLO เพื่อความยุติธรรม (ช่อง 4b) ---
MRCNN_TRAIN_ZIP = Path("/content/drive/MyDrive/AUCC/final.zip")   # ต้องเป็น zip เดียวกับที่ใช้เทรน YOLO (ZIP_PATH ในโน้ตบุ๊กเทรน)
MRCNN_EXP = "exp_FINAL"    # yaml ใน zip (เหมือน EXP ตอนเทรน YOLO)
MRCNN_VAL_FRAC, MRCNN_VAL_SEED = 0.2, 0   # แยก val แบบเดียวกับโน้ตบุ๊กเทรน YOLO (VAL_FRAC / VAL_SEED) -> ได้ภาพ val ชุดเดียวกัน
MRCNN_EPOCHS = 30          # เพดาน epoch (เลือก epoch ที่ mask mAP50-95 บน val ดีที่สุด)
MRCNN_PATIENCE = 8         # early stopping (epoch)
MRCNN_BATCH = 4
MRCNN_LR = 0.01            # SGD momentum 0.9, warm-up 300 iter, ลด LR x0.1 ที่ 70% และ 90% ของ epoch
MRCNN_MIN_SIZE, MRCNN_MAX_SIZE = 640, 1024   # ขนาดภาพเข้าโมเดล (ด้านสั้น 640 ใกล้กับ IMGSZ ของ YOLO)
MRCNN_RETRAIN = False      # True = เทรนใหม่ในช่อง 4b แม้มี weights แล้ว (ปกติไม่ต้อง)
# weights ของ Mask R-CNN: ใช้ตัวจาก train_maskrcnn_colab.ipynb ก่อน (final.pth = ตัวที่ช่อง 10 เลือก, ไม่มีใช้ best.pth)
#   ไม่มีทั้งคู่ -> ช่อง 4b เทรนแบบเดิม (aug เก่า) ลงโฟลเดอร์ maskrcnn_r50fpnv2 ไว้ใช้สำรองเท่านั้น
#   หลายรอบ (maskrcnn_r50fpnv2_aug_<EXP><RUN_TAG>) -> ใช้ไฟล์ที่ใหม่ที่สุด หรือใส่ path เองแทน
_mr_new = [p for pat in ["maskrcnn_r50fpnv2_aug*/final.pth", "maskrcnn_r50fpnv2_aug*/best.pth"]
           for p in (TRAIN_DIR / "weights").glob(pat)]
_mr_final = [p for p in _mr_new if p.name == "final.pth"]
MRCNN_WEIGHTS = Path(r"/content/drive/MyDrive/AUCC/weight/best.pth") if True else (max(_mr_final or _mr_new, key=lambda p: p.stat().st_mtime) if _mr_new
                 else TRAIN_DIR / "weights" / "maskrcnn_r50fpnv2" / "best.pth")
for _k, (_kind, _v) in list(MODELS.items()):
    if _kind == "maskrcnn":
        MODELS[_k] = (_kind, MRCNN_WEIGHTS)

# --- threshold (ตั้งจาก validation ก่อน แล้วล็อกไว้ ห้ามปรับดูผล test) ---
CONF_OP = {"yolo": 0.25, "maskrcnn": 0.50, "opencv": 0.0, "gdino_sam2": 0.30, "gemini": 0.0, "gemini_seg": 0.0}   # ใช้คิด P/R/F1, จำนวน, crop, ช่อง
CONF_MAP = 0.001           # mAP ใช้ทุกผลที่ score >= ค่านี้ (แบบ COCO)
IOU_MATCH = 0.5            # จับคู่ผลทาย-GT (mask IoU สำหรับโมเดล mask, box IoU สำหรับโมเดลกรอบ)
AMBIGUOUS_FRAC = 0.70      # สัดส่วนพื้นที่ในช่องที่มากที่สุด < ค่านี้ = คาบเส้น -> ambiguous (เท่ากับตอนทำ GT)

# --- จัดช่อง (สเปก 05) ---
COLUMN_SOURCE = "detected" # "detected" = หาช่องเองจากภาพ (OCR หัวข้อ + เส้นแบ่ง) = ระบบจริง ใช้ทำตัวเลขใน paper
                           # "gt"       = ใช้ขอบช่องจาก GT (oracle) ไว้เทียบว่าความผิดพลาดมาจากขั้นหาช่องเท่าไร

# --- OpenCV baseline ---
CV_SAT_MIN, CV_VAL_MIN = 60, 60      # กระดาษโน้ตสีสด (S สูง) บนไวท์บอร์ด (S ต่ำ)
CV_AREA = (0.001, 0.05)              # พื้นที่ต่อใบเทียบพื้นที่ภาพ

# --- Grounding DINO + SAM 2 ---
GDINO_ID = "IDEA-Research/grounding-dino-tiny"
GDINO_PROMPT = "a sticky note."
GDINO_BOX_THR, GDINO_TEXT_THR = 0.15, 0.15   # ต่ำไว้สำหรับ mAP แล้วกรองด้วย CONF_OP
SAM2_WEIGHTS = "sam2.1_b.pt"                 # ultralytics ดาวน์โหลดให้เอง

# --- Gemini (กรอบอย่างเดียว ประเมินแค่ box ตามสเปก) ---
GEMINI_PROMPT = (
    "Detect every sticky note (paper post-it note) in this image, including notes that are partially covered "
    "by other notes and notes with handwriting on them. Do not return the board, magnets, pens or other objects. "
    'Return a JSON list; each item is {"box_2d": [ymin, xmin, ymax, xmax], "label": "sticky note", "confidence": <0-1>} '
    "with box_2d normalized to 0-1000. Return [] if there are no sticky notes.")
# Gemini (seg): ขอ mask เป็น polygon ด้วย (รองรับทั้งแบบ polygon 0–1000 ของรุ่นใหม่ และ PNG base64 ของรุ่น 2.5)
GEMINI_SEG_PROMPT = (
    "Give the segmentation masks for every sticky note (paper post-it note) in this image, including notes that are "
    "partially covered by other notes and notes with handwriting on them. Do not return the board, magnets, pens or "
    'other objects. Output a JSON list where each entry contains the 2D bounding box in "box_2d" as '
    '[ymin, xmin, ymax, xmax] normalized to 0-1000, the segmentation mask in "mask", a "label" ("sticky note") and '
    '"confidence" (0-1). Return [] if there are no sticky notes.')
GEMINI_THINKING = "minimal"   # คู่มือ Gemini แนะนำปิด thinking ตอนทำ detection/segmentation (รุ่นที่ไม่รองรับจะข้ามเอง)
GEMINI_SLEEP = 6.0         # พักระหว่างคำขอ (กัน 429)
GEMINI_MAX_SIDE = 2048

# --- latency (สเปก: batch=1, warm-up, รันซ้ำ >= 3 รอบ) ---
WARMUP = 3
N_REPEAT = 3               # รอบวัดเวลาต่อภาพ (Gemini วัดรอบเดียวเพื่อประหยัดโควตา)

# --- E3 preprocessing ---
E3_VARIANTS = ["original", "clahe", "gamma"]
CLAHE_CLIP, CLAHE_TILE = 2.0, 8
GAMMA_TARGET = 0.5         # gamma อัตโนมัติ: ปรับให้ความสว่างเฉลี่ย (0–1) เข้าใกล้ค่านี้

# --- quality check (สเปก 06) ---
Q_MIN_AREA = 0.0008        # พื้นที่ crop เทียบภาพ ต่ำกว่านี้ = failed
Q_MIN_SIDE = 32            # ด้านสั้นของ crop (px) ต่ำกว่านี้ = warning
Q_MAX_ASPECT = 2.0         # อัตราส่วนด้านยาว/สั้น เกินนี้ = warning
Q_ANGLE_RANGE = (60, 120)  # มุมภายในของ 4 มุม นอกช่วงนี้ = warning
Q_BLUR_MIN = 30.0          # variance of Laplacian ของ crop ต่ำกว่านี้ = warning (เบลอ)
Q_DUP_IOU = 0.8            # ทับกับใบที่ score สูงกว่า >= ค่านี้ = failed (ซ้ำ)

SAVE_CROPS = True          # บันทึก crop PNG (RGB) ทุกใบ ทุกโมเดล (variant original)
N_BOOT, SEED = 2000, 0
PEN = {"pen_brand": "Horse", "pen_type": "water-based marker", "allowed_ink_colors": ["blue", "red", "black"]}
# ================================================================================
import datetime
RUN_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M") + f"_{DATASET_NAME}"
RUN_DIR = EVAL_DIR / RUN_ID
for d in ["tables", "figures", "predictions", "crops"]:
    (RUN_DIR / d).mkdir(parents=True, exist_ok=True)
print("ผลจะอยู่ที่", RUN_DIR)
for k, (kind, v) in MODELS.items():
    if kind == "yolo":
        print(f"  {k}: {'พบ' if Path(v).exists() else '!! ไม่พบ'} {v}")
    if kind == "maskrcnn":
        print(f"  {k}: {'พบ ' + str(v) if Path(v).exists() else 'ยังไม่มี weights -> ช่อง 4b จะเทรนให้ (~40–60 นาทีบน T4)'}")
print("GPU:", _t.cuda.get_device_name(0) if HAS_GPU else "ไม่มี (Runtime -> Change runtime type -> T4 GPU)")

print('===== # 3) โหลดชุดทดสอบ', flush=True)
# 3) โหลดชุดทดสอบ + GT
import json, shutil, zipfile, math, time, re, io, os, platform
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FALLBACK_TEST = TEST_ZIP

def open_test(src):
    """zip หรือโฟลเดอร์ (มีโฟลเดอร์ครอบกี่ชั้นก็ได้) -> โฟลเดอร์ที่มี images/ + gt/*.json จาก make_gt.py | ไม่ได้ = (None, เหตุผล)"""
    src = Path(src)
    if not src.exists():
        return None, f"ไม่พบ {src}"
    root = src
    if src.is_file():
        if src.suffix.lower() != ".zip":
            return None, f"{src.name} ไม่ใช่ zip หรือโฟลเดอร์"
        root = Path(r"/tmp/aucc_eval_nqi0ptqv/_test") / src.stem; shutil.rmtree(root, ignore_errors=True)
        with zipfile.ZipFile(src) as z:
            z.extractall(root)
    for g in sorted(root.rglob("gt")):
        if g.is_dir() and any(g.glob("*.json")) and (g.parent / "images").is_dir():
            return g.parent, ""
    return None, f"{src.name}: ไม่มี gt/*.json (ยังไม่ได้ตี label แล้วรัน make_gt.py)"

TDIR, TEST_SOURCE = None, None
for cand in dict.fromkeys(Path(c) for c in [TEST_DIR, TEST_ZIP, FALLBACK_TEST] if c is not None):   # ไม่ซ้ำ เรียงตามลำดับ
    TDIR, why = open_test(cand)
    if TDIR is not None:
        TEST_SOURCE = Path(cand); break
    print("!! ข้าม:", why)
assert TDIR is not None, "ไม่มีชุดทดสอบที่มี GT เลย (ต้องเป็นผลจาก make_gt.py: images/ + gt/*.json)"
_name = re.sub(r"\.zip$", "", TEST_SOURCE.name)
if _name != DATASET_NAME:                               # ใช้ชุดสำรอง / ชื่อไม่ตรง -> ใช้ชื่อชุดจริงใน log และโฟลเดอร์ผล
    print(f"!! ใช้ชุด {_name} (DATASET_NAME เดิม = {DATASET_NAME})")
    DATASET_NAME = _name
    _new = EVAL_DIR / (RUN_ID[:13] + f"_{DATASET_NAME}")            # RUN_ID = YYYYmmdd_HHMM_<ชุด>
    if _new != RUN_DIR and not _new.exists():
        shutil.move(str(RUN_DIR), str(_new))
    RUN_ID, RUN_DIR = _new.name, _new
    print("ผลจะอยู่ที่", RUN_DIR)
imgs = {p.stem: p for p in (TDIR / "images").iterdir() if p.suffix.lower() in IMG_EXTS}
GT = {}
for f in sorted((TDIR / "gt").glob("*.json")):
    g = json.loads(f.read_text(encoding="utf-8"))
    if g["image_id"] in imgs:
        g["path"] = imgs[g["image_id"]]
        GT[g["image_id"]] = g
IDS = sorted(GT)
COLUMNS = next(iter(GT.values()))["columns"]
assert IDS, f"ไม่พบภาพที่มี GT ใน {TDIR}"

def load_rgb(path):
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))

# ตารางชุดข้อมูล (Dataset) สำหรับ paper
rows = []
for i in IDS:
    g = GT[i]
    for n in g["notes"]:
        rows.append({"image_id": i, "condition": g["condition"] or "-", "blur": g.get("blur", False),
                     "ink": n["ink_color_gt"], "note_color": n["note_color"], "column": n["gt_column"] or n["gt_column_status"]})
DS = pd.DataFrame(rows)
ds_cond = (DS.groupby("condition").agg(images=("image_id", "nunique"), notes=("image_id", "size"))
             .assign(notes_per_image=lambda d: (d.notes / d.images).round(1)))
ds_cond.loc["ทั้งหมด"] = [DS.image_id.nunique(), len(DS), round(len(DS) / DS.image_id.nunique(), 1)]
print(f"ชุดทดสอบ {DATASET_NAME}: {len(IDS)} ภาพ, {len(DS)} โน้ต  ({TDIR})")
print(ds_cond.to_string())
print("\nสีหมึก:", DS.ink.value_counts().to_dict())
print("ช่อง:", DS.column.value_counts().to_dict())
print("มีขอบเขตช่อง (column_polygons) ใน GT:", sum(GT[i].get("column_polygons") is not None for i in IDS), "/", len(IDS),
      "ภาพ  (ไม่มี = ข้ามการจัดช่อง ให้รัน make_gt.py เวอร์ชันล่าสุด)")

print('===== # 4) Model Adapter', flush=True)
# 4) Model Adapter: ทุกโมเดลคืนรูปแบบเดียวกัน
#    predict(rgb) -> (instances, timing_ms)   instances = [{"bbox": [x1,y1,x2,y2], "polygon": Nx2 | None, "score": float}]
#    พิกัดเป็นพิกเซลของภาพต้นฉบับ, polygon = None สำหรับโมเดลที่ได้แค่กรอบ (ประเมินแค่ box ห้ามนับกรอบเป็น mask)
class Adapter:
    kind = "base"; output = "mask"; version = ""
    def predict(self, rgb):
        raise NotImplementedError
    def info(self):
        return {"adapter": self.kind, "output": self.output, "version": self.version}

class YOLOAdapter(Adapter):
    kind = "yolo"
    def __init__(self, weights):
        from ultralytics import YOLO
        import ultralytics
        self.w = Path(weights)
        self.m = YOLO(str(self.w), task="segment")
        self.version = f"ultralytics {ultralytics.__version__}, {self.w.name}"
        self.output = "mask"
    def predict(self, rgb):
        r = self.m.predict(rgb[..., ::-1], imgsz=IMGSZ, conf=CONF_MAP, device=YOLO_DEVICE, retina_masks=True,
                           max_det=100, verbose=False)[0]
        inst = []
        polys = r.masks.xy if r.masks is not None else [None] * len(r.boxes)
        for b, s, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), polys):
            inst.append({"bbox": b.tolist(), "score": float(s),
                         "polygon": np.asarray(p, float) if p is not None and len(p) >= 3 else None})
        sp = r.speed
        return inst, {"preprocess": sp["preprocess"], "inference": sp["inference"], "postprocess": sp["postprocess"]}

class OpenCVAdapter(Adapter):
    """baseline ดั้งเดิม: กระดาษโน้ตสีสด (saturation สูง) บนไวท์บอร์ดขาว -> threshold HSV + contour"""
    kind = "opencv"; output = "mask"; version = f"opencv {cv2.__version__}"
    def predict(self, rgb):
        t0 = time.perf_counter()
        H, W = rgb.shape[:2]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        m = ((hsv[..., 1] >= CV_SAT_MIN) & (hsv[..., 2] >= CV_VAL_MIN)).astype(np.uint8) * 255
        k = max(3, int(min(H, W) * 0.006)) | 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))   # อุดรูลายมือ
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        t1 = time.perf_counter()
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        inst = []
        for c in cs:
            a = cv2.contourArea(c)
            if not (CV_AREA[0] * H * W <= a <= CV_AREA[1] * H * W):
                continue
            hull = cv2.convexHull(c)
            solidity = a / max(cv2.contourArea(hull), 1)
            x, y, w, h = cv2.boundingRect(c)
            inst.append({"bbox": [x, y, x + w, y + h], "score": float(solidity), "polygon": c.reshape(-1, 2).astype(float)})
        t2 = time.perf_counter()
        return inst, {"preprocess": 0.0, "inference": (t1 - t0) * 1e3, "postprocess": (t2 - t1) * 1e3}

class GDinoSam2Adapter(Adapter):
    """zero-shot: Grounding DINO หา กรอบจากข้อความ -> SAM 2 ทำ mask จากกรอบ"""
    kind = "gdino_sam2"; output = "mask"
    def __init__(self):
        import torch, transformers
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from ultralytics import SAM
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = AutoProcessor.from_pretrained(GDINO_ID)
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).to(self.dev).eval()
        self.sam = SAM(SAM2_WEIGHTS)
        self.version = f"{GDINO_ID} (transformers {transformers.__version__}) + {SAM2_WEIGHTS}"
    def _sync(self):
        if self.dev == "cuda":
            self.torch.cuda.synchronize()
    def predict(self, rgb):
        H, W = rgb.shape[:2]
        t0 = time.perf_counter()
        inputs = self.proc(images=Image.fromarray(rgb), text=GDINO_PROMPT, return_tensors="pt").to(self.dev)
        self._sync(); t1 = time.perf_counter()
        with self.torch.no_grad():
            out = self.det(**inputs)
        res = self.proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=GDINO_BOX_THR, text_threshold=GDINO_TEXT_THR, target_sizes=[(H, W)])[0]
        boxes = res["boxes"].cpu().numpy(); scores = res["scores"].cpu().numpy()
        keep = [i for i, b in enumerate(boxes) if (b[2] - b[0]) * (b[3] - b[1]) < 0.25 * H * W]   # ตัดกรอบทั้งบอร์ด
        boxes, scores = boxes[keep], scores[keep]
        polys = []
        if len(boxes):
            r = self.sam(rgb[..., ::-1], bboxes=boxes.tolist(), device=self.dev, verbose=False)[0]
            polys = r.masks.xy if r.masks is not None else [None] * len(boxes)
        self._sync(); t2 = time.perf_counter()
        inst = []
        for b, s, p in zip(boxes, scores, polys):
            pp = None
            if p is not None and len(p) >= 3:
                pp = np.asarray(p, float)
            inst.append({"bbox": b.tolist(), "score": float(s), "polygon": pp})
        t3 = time.perf_counter()
        return inst, {"preprocess": (t1 - t0) * 1e3, "inference": (t2 - t1) * 1e3, "postprocess": (t3 - t2) * 1e3}


class GeminiFatal(RuntimeError):
    pass

def gemini_why(e, model):
    m = str(e).lower()
    if "api key not valid" in m or "api_key_invalid" in m or "401" in m or "unauthenticated" in m:
        return "คีย์ไม่ถูกต้อง: เช็ก Colab Secrets ชื่อ GEMINI_API_KEY ค่าตรงกับคีย์จาก aistudio.google.com/apikey และเปิดสวิตช์ Notebook access"
    if "permission" in m or "403" in m:
        return "คีย์ไม่มีสิทธิ์ใช้รุ่นนี้/โปรเจกต์ยังไม่เปิด Gemini API"
    if "not found" in m or "404" in m:
        return f"ไม่พบรุ่น '{model}': ใส่ชื่อรุ่นเองใน MODELS เช่น gemini-2.5-flash"
    if "per day" in m or "perday" in m:
        return "โควตารายวันหมด (free tier): รอพรุ่งนี้หรือผูกบัตร/เปลี่ยนรุ่น"
    if "limit: 0" in m:
        return f"รุ่น '{model}' ไม่มีโควตาใน free tier: เปลี่ยนเป็น gemini-2.5-flash"
    if "429" in m or "resource_exhausted" in m or "quota" in m:
        return "เกินโควตา/ส่งถี่เกิน (429): จะรอแล้วลองใหม่"
    if "safety" in m or "blocked" in m:
        return "ถูกบล็อกโดย safety filter"
    if "400" in m or "invalid_argument" in m:
        return "คำขอไม่ถูกต้อง (400): รุ่นนี้อาจไม่รองรับรูป/JSON mode"
    if "500" in m or "503" in m or "unavailable" in m or "overloaded" in m or "timeout" in m or "deadline" in m:
        return "เซิร์ฟเวอร์ Gemini ไม่ว่าง/timeout: จะลองใหม่"
    return type(e).__name__

def gemini_retryable(e):
    m = str(e).lower()
    if "per day" in m or "limit: 0" in m:
        return False
    if any(k in m for k in ("429", "resource_exhausted", "500", "503", "unavailable", "overloaded", "timeout", "deadline", "connection")):
        return True
    return False

class GeminiAdapter(Adapter):
    """cloud VLM: ได้แค่กรอบ (box_2d 0–1000) -> ประเมินแค่ box; latency = ส่งคำขอจนได้ผลที่แปลงแล้ว
    คำตอบดิบเก็บใน cache (EVAL_DIR/gemini_cache/<รุ่น>/) รันซ้ำไม่เสียโควตา"""
    kind = "gemini"; output = "box"
    def __init__(self, model="auto", seg=False):
        self.seg = seg
        if seg:   # ขอ mask ด้วย -> ประเมินแบบ mask (ใบที่ Gemini ไม่ส่ง mask มาใช้กรอบแทน และนับไว้ใน n_no_mask)
            self.kind, self.output, self.prompt = "gemini_seg", "mask", GEMINI_SEG_PROMPT
        else:
            self.prompt = GEMINI_PROMPT
        self.n_no_mask = 0; self.n_inst = 0
        self.thinking = GEMINI_THINKING
        from google import genai
        from google.genai import types
        from google.colab import userdata
        self.types = types
        self.client = genai.Client(api_key=userdata.get("GEMINI_API_KEY"))
        self.model = self._pick(model)
        self.version = self.model + (" (segmentation prompt)" if seg else " (box prompt)")
        self.cache = EVAL_DIR / "gemini_cache" / (self.model + ("_seg" if seg else ""))
        self.cache.mkdir(parents=True, exist_ok=True)
        self.tokens = {"prompt": 0, "output": 0}
        print(f"  Gemini ใช้รุ่น: {self.model}")
        try:   # ทดสอบคีย์/รุ่นก่อน 1 ครั้ง จะได้รู้สาเหตุจริงทันที
            self.client.models.generate_content(model=self.model, contents="ping")
        except Exception as e:
            if gemini_retryable(e) and "per day" not in str(e).lower():
                print(f"  ⚠️ ทดสอบแล้วติด {gemini_why(e, self.model)} (จะลองต่อตอนรันจริง)")
            else:
                raise GeminiFatal(gemini_why(e, self.model) + "\n" + str(e)[:800]) from e
    def _text(self, resp):
        try:
            t = resp.text
        except Exception as e:
            t = None
        if t:
            return t
        fb = getattr(resp, "prompt_feedback", None)
        if fb and getattr(fb, "block_reason", None):
            raise GeminiFatal(f"Gemini บล็อกรูปนี้ (safety): {fb.block_reason}")
        c = (getattr(resp, "candidates", None) or [None])[0]
        fr = getattr(c, "finish_reason", None) if c else None
        if fr and "STOP" not in str(fr):
            print(f"  ⚠️ Gemini จบด้วย {fr} ไม่มีข้อความ ถือว่าไม่เจอโน้ต")
        return "[]"
    def _pick(self, want):
        if want != "auto":
            return want
        names = [m.name.replace("models/", "") for m in self.client.models.list()]
        ver = lambda n: float(re.search(r"gemini-(\d+(?:\.\d+)?)", n).group(1)) if re.search(r"gemini-(\d+(?:\.\d+)?)", n) else 0
        bad = ("image", "tts", "live", "audio", "embed", "native", "robotics", "computer-use", "exp")
        c = sorted([n for n in names if "gemini" in n and "flash" in n and not any(b in n for b in bad)],
                   key=lambda n: (-ver(n), "lite" in n, "preview" in n, len(n)))
        assert c, "ไม่พบรุ่น gemini flash ที่ใช้ได้"
        return c[0]
    def predict(self, rgb, image_id=None):
        H, W = rgb.shape[:2]
        cf = self.cache / f"{image_id}.json" if image_id else None
        t0 = time.perf_counter()
        im = Image.fromarray(rgb); s = GEMINI_MAX_SIDE / max(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=92)
        t1 = time.perf_counter()
        if cf and cf.exists():
            c = json.loads(cf.read_text()); text, api_ms = c["text"], c["api_ms"]
        else:
            last = None
            for k in range(6):
                kw = dict(temperature=0.0, response_mime_type="application/json")
                if self.thinking:
                    try:
                        kw["thinking_config"] = self.types.ThinkingConfig(thinking_level=self.thinking)
                    except Exception:
                        self.thinking = None
                cfg = self.types.GenerateContentConfig(**kw)
                try:
                    ta = time.perf_counter()
                    resp = self.client.models.generate_content(model=self.model, config=cfg, contents=[
                        self.types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), self.prompt])
                    api_ms = (time.perf_counter() - ta) * 1e3
                    text = self._text(resp)
                    u = getattr(resp, "usage_metadata", None)
                    if u:
                        self.tokens["prompt"] += u.prompt_token_count or 0
                        self.tokens["output"] += u.candidates_token_count or 0
                    break
                except GeminiFatal:
                    raise
                except Exception as e:
                    last = e
                    if self.thinking and "think" in str(e).lower():   # รุ่นนี้ไม่รองรับ thinking_level -> ส่งใหม่โดยไม่ตั้ง
                        print(f"  (รุ่น {self.model} ไม่รองรับ thinking_level ข้ามการตั้งค่านี้)"); self.thinking = None
                        continue
                    why = gemini_why(e, self.model)
                    print(f"  ⚠️ Gemini ({image_id}) ครั้งที่ {k+1}/6: {why}\n     ข้อความจริง: {str(e)[:400]}")
                    if not gemini_retryable(e):
                        raise GeminiFatal(why + "\n" + str(e)[:800]) from e
                    time.sleep(60 if "429" in str(e) else 10 * (k + 1))
            else:
                raise GeminiFatal(f"Gemini ไม่ตอบหลังลองซ้ำ 6 ครั้ง: {gemini_why(last, self.model)}\n{str(last)[:800]}")
            if cf:
                cf.write_text(json.dumps({"text": text, "api_ms": api_ms}))
            time.sleep(GEMINI_SLEEP)
        t2 = time.perf_counter()
        inst = []
        if self.seg:
            for b, sc, pg in zip(*parse_gemini_seg(text, W, H)):
                inst.append({"bbox": b, "score": sc, "polygon": pg})
                self.n_inst += 1; self.n_no_mask += pg is None
        else:
            for b, sc in zip(*parse_box2d(text, W, H)):
                inst.append({"bbox": b, "score": sc, "polygon": None})
        t3 = time.perf_counter()
        return inst, {"preprocess": (t1 - t0) * 1e3, "inference": api_ms, "postprocess": (t3 - t2) * 1e3}

def parse_box2d(text, W, H):
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        items = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", t, flags=re.S)
        items = json.loads(m.group(0)) if m else []
    if isinstance(items, dict):
        items = next((v for v in items.values() if isinstance(v, list)), [])
    boxes, scores = [], []
    for it in items:
        b = it.get("box_2d") if isinstance(it, dict) else None
        if not b or len(b) != 4:
            continue
        y1, x1, y2, x2 = [float(v) for v in b]
        x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
        boxes.append([x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H])
        c = it.get("confidence", 1.0)
        scores.append(float(c) if isinstance(c, (int, float)) else 1.0)
    return boxes, scores

def _gemini_items(text):
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        items = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", t, flags=re.S)
        try:
            items = json.loads(m.group(0)) if m else []
        except json.JSONDecodeError:
            items = []
    if isinstance(items, dict):
        items = next((v for v in items.values() if isinstance(v, list)), [])
    return [it for it in items if isinstance(it, dict)]

def _poly_from_binary(m, ox=0, oy=0):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 4 or len(c) < 3:
        return None
    return c.reshape(-1, 2).astype(float) + [ox, oy]

def parse_gemini_seg(text, W, H):
    """คำตอบ segmentation ของ Gemini -> (boxes, scores, polygons) เป็นพิกเซลของภาพเต็ม
    mask รองรับ 2 แบบ: (1) PNG base64 ของพื้นที่ในกรอบ (Gemini 2.5: ค่า 0–255 ย่อ/ขยายให้เท่ากรอบ, >127 = โน้ต)
                       (2) polygon [[x, y], ...] 0–1000 (รุ่นใหม่) เอกสารไม่ระบุว่าเทียบภาพเต็มหรือเทียบกรอบ
                           -> ลองทั้ง 2 แบบ (และสลับ x/y) แล้วเลือกแบบที่กรอบของ polygon ตรงกับ box_2d มากที่สุด"""
    import base64
    boxes, scores, polys = [], [], []
    for it in _gemini_items(text):
        b = it.get("box_2d")
        if not b or len(b) != 4:
            continue
        y1, x1, y2, x2 = [float(v) for v in b]
        x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
        bx = [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]
        c = it.get("confidence", 1.0)
        sc = float(c) if isinstance(c, (int, float)) else 1.0
        poly, mk = None, it.get("mask")
        try:
            if isinstance(mk, str) and len(mk) > 32:
                raw = base64.b64decode(mk.split(",", 1)[1] if mk.startswith("data:") else mk)
                pm = np.array(Image.open(io.BytesIO(raw)).convert("L"))
                bw, bh = max(int(round(bx[2])) - int(round(bx[0])), 1), max(int(round(bx[3])) - int(round(bx[1])), 1)
                pm = cv2.resize(pm, (bw, bh), interpolation=cv2.INTER_LINEAR) > 127
                poly = _poly_from_binary(pm, int(round(bx[0])), int(round(bx[1])))
            elif isinstance(mk, list) and len(mk) >= 3:
                pts = np.asarray([q[:2] for q in mk if isinstance(q, (list, tuple)) and len(q) >= 2], float)
                if isinstance(mk[0], (list, tuple)) and mk[0] and isinstance(mk[0][0], (list, tuple)):
                    pts = np.asarray(max(mk, key=len), float)[:, :2]      # หลายท่อน -> ใช้ท่อนใหญ่สุด
                if len(pts) >= 3:
                    cands = []
                    for xy in (pts, pts[:, ::-1]):
                        cands.append(np.c_[xy[:, 0] / 1000 * W, xy[:, 1] / 1000 * H])                     # เทียบภาพเต็ม
                        cands.append(np.c_[bx[0] + xy[:, 0] / 1000 * (bx[2] - bx[0]),
                                           bx[1] + xy[:, 1] / 1000 * (bx[3] - bx[1])])                    # เทียบกรอบ
                    bi = lambda q: float(box_iou_1([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()], bx))
                    poly = max(cands, key=bi)
                    if bi(poly) < 0.3:
                        poly = None
        except Exception:
            poly = None
        boxes.append(bx); scores.append(sc); polys.append(poly)
    return boxes, scores, polys

def box_iou_1(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


# ---------------- Mask R-CNN (two-stage, torchvision) ----------------
def build_maskrcnn(pretrained=True):
    """Mask R-CNN ResNet-50-FPN v2 (torchvision) pretrained COCO -> เปลี่ยนหัวเป็น 2 คลาส (พื้นหลัง + sticky note)"""
    import torchvision
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    m = maskrcnn_resnet50_fpn_v2(weights="DEFAULT" if pretrained else None, weights_backbone=None,
                                 min_size=MRCNN_MIN_SIZE, max_size=MRCNN_MAX_SIZE,
                                 box_score_thresh=CONF_MAP, box_detections_per_img=100)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return m

class MaskRCNNAdapter(Adapter):
    kind = "maskrcnn"; output = "mask"
    def __init__(self, weights):
        import torch, torchvision
        self.torch = torch
        self.w = Path(weights)
        assert self.w.exists(), f"ไม่พบ {self.w} (รันช่อง 4b เทรน Mask R-CNN ก่อน)"
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = build_maskrcnn(pretrained=False)
        self.m.load_state_dict(torch.load(self.w, map_location="cpu")); self.m.to(self.dev).eval()
        self.version = f"torchvision {torchvision.__version__} maskrcnn_resnet50_fpn_v2 fine-tuned, {self.w.name}"
    def _sync(self):
        if self.dev == "cuda":
            self.torch.cuda.synchronize()
    def predict(self, rgb):
        t0 = time.perf_counter()
        x = self.torch.from_numpy(np.ascontiguousarray(rgb)).to(self.dev).permute(2, 0, 1).float() / 255
        self._sync(); t1 = time.perf_counter()
        with self.torch.no_grad():
            o = self.m([x])[0]
        self._sync(); t2 = time.perf_counter()
        boxes = o["boxes"].cpu().numpy(); scores = o["scores"].cpu().numpy()
        masks = (o["masks"][:, 0] > 0.5).cpu().numpy()
        inst = [{"bbox": b.tolist(), "score": float(s), "polygon": _poly_from_binary(mk)}
                for b, s, mk in zip(boxes, scores, masks)]
        t3 = time.perf_counter()
        return inst, {"preprocess": (t1 - t0) * 1e3, "inference": (t2 - t1) * 1e3, "postprocess": (t3 - t2) * 1e3}

def make_adapter(kind, val):
    return {"yolo": lambda: YOLOAdapter(val), "opencv": OpenCVAdapter, "gdino_sam2": GDinoSam2Adapter,
            "maskrcnn": lambda: MaskRCNNAdapter(val),
            "gemini": lambda: GeminiAdapter(val), "gemini_seg": lambda: GeminiAdapter(val, seg=True)}[kind]()
print("adapters:", ", ".join(MODELS))

print('===== # 4b) Mask R-CNN', flush=True)
# 4b) Mask R-CNN: fine-tune บนข้อมูลเทรนชุดเดียวกับ YOLO (ข้ามเองถ้ามี best.pth บน Drive แล้ว)
#   ความยุติธรรม: ภาพเทรนเดียวกัน (zip + yaml เดียวกับ YOLO), แยก val แบบเดียวกัน (VAL_FRAC/VAL_SEED เดียวกัน -> ภาพ val ชุดเดียวกัน),
#   pretrained COCO เหมือนกัน, เลือก epoch ที่ mask mAP50-95 บน val ดีสุด (YOLO: fitness = box + mask mAP50-95)
#   ต่างกัน: augmentation ของ Mask R-CNN มีแค่ flip ซ้าย-ขวา + ปรับแสง/สี (YOLO มี mosaic ฯลฯ ของ ultralytics) -> เขียนไว้ใน paper
#   หลุดกลางทาง: เปิดใหม่แล้ว Run all จะเทรนต่อจาก last.pth
import random, yaml, torch, torchvision
MR_DIR = (TRAIN_DIR / "weights" / "maskrcnn_r50fpnv2") if any(v[0] == "maskrcnn" for v in MODELS.values()) else None   # ที่เก็บของการเทรนสำรองในช่องนี้ (ไม่ทับตัวใหม่)

def _mr_list(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS) if folder.exists() else []

def _mr_lbl(img):
    return img.parent.parent / "labels" / f"{img.stem}.txt"

def _mr_load(img_path, train):
    """ภาพ + label YOLO polygon (cls x1 y1 x2 y2 ... normalized) -> tensor + target ของ torchvision"""
    im = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h0, w0 = im.shape[:2]
    s = min(1.0, MRCNN_MAX_SIZE / max(h0, w0))           # ย่อก่อนสร้าง mask (โมเดลย่อเหลือขนาดนี้อยู่แล้ว) ประหยัด RAM
    if s < 1:
        im = cv2.resize(im, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
    H, W = im.shape[:2]
    polys = []
    lf = _mr_lbl(img_path)
    for line in (lf.read_text().splitlines() if lf.exists() else []):
        v = line.split()
        if len(v) < 7:                                    # ต้องเป็น polygon (>= 3 จุด) ไม่ใช่กรอบ
            continue
        p = np.asarray(v[1:], float).reshape(-1, 2) * [W, H]
        polys.append(p)
    if train:
        if random.random() < 0.5:
            im = im[:, ::-1].copy(); polys = [np.c_[W - 1 - p[:, 0], p[:, 1]] for p in polys]
        a = random.uniform(0.75, 1.25); b = random.uniform(-25, 25)          # ความสว่าง/คอนทราสต์
        hsv = cv2.cvtColor(np.clip(im.astype(np.float32) * a + b, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + random.randint(-6, 6)) % 180; hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.8, 1.2), 0, 255)
        im = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    masks, boxes = [], []
    for p in polys:
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        ys, xs = np.where(m)
        if len(xs) < 16:
            continue
        masks.append(m); boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255
    t = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
         "labels": torch.ones(len(boxes), dtype=torch.int64),
         "masks": torch.from_numpy(np.stack(masks)) if masks else torch.zeros((0, H, W), dtype=torch.uint8)}
    return x, t, polys

class _MRSet(torch.utils.data.Dataset):
    def __init__(self, files, train): self.f, self.train = files, train
    def __len__(self): return len(self.f)
    def __getitem__(self, k):
        x, t, _ = _mr_load(self.f[k], self.train); return x, t

def _mr_val_map(model, files, dev):
    """mask mAP50-95 / mAP50 บน val ด้วย pycocotools (ใช้เลือก epoch ที่ดีที่สุด)"""
    model.eval(); images, anns, dets = [], [], []
    with torch.no_grad():
        for k, f in enumerate(files, 1):
            x, _, polys = _mr_load(f, False); H, W = x.shape[1:]
            images.append({"id": k, "width": W, "height": H})
            for p in polys:
                r = mu.merge(mu.frPyObjects([p.reshape(-1).tolist()], H, W))
                bb = mu.toBbox(r).tolist()
                anns.append({"id": len(anns) + 1, "image_id": k, "category_id": 1, "bbox": bb, "area": float(mu.area(r)),
                             "segmentation": [p.reshape(-1).tolist()], "iscrowd": 0})
            with torch.autocast("cuda", enabled=dev == "cuda"):
                o = model([x.to(dev)])[0]
            for b, s_, m in zip(o["boxes"].float().cpu().numpy(), o["scores"].float().cpu().numpy(), o["masks"][:, 0].float().cpu().numpy()):
                r = mu.encode(np.asfortranarray((m > 0.5).astype(np.uint8))); r["counts"] = r["counts"].decode()
                dets.append({"image_id": k, "category_id": 1, "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                             "score": float(s_), "segmentation": r})
    if not dets:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(); gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "note"}]}; gt.createIndex()
        E = COCOeval(gt, gt.loadRes(dets), "segm"); E.params.maxDets = [1, 10, 100]
        E.evaluate(); E.accumulate(); E.summarize()
    return float(E.stats[0]), float(E.stats[1])

def train_maskrcnn():
    MR_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    work = Path("/content/mr_data"); shutil.rmtree(work, ignore_errors=True)
    tmp = Path("/content/_mr_unzip"); shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(MRCNN_TRAIN_ZIP) as z:
        z.extractall(tmp)
    hits = sorted(tmp.rglob(f"{MRCNN_EXP}.yaml")); assert hits, f"ไม่พบ {MRCNN_EXP}.yaml ใน {MRCNN_TRAIN_ZIP}"
    shutil.move(str(hits[0].parent), work); shutil.rmtree(tmp, ignore_errors=True)
    cfg = yaml.safe_load((work / f"{MRCNN_EXP}.yaml").read_text(encoding="utf-8"))
    tdirs = cfg["train"] if isinstance(cfg["train"], list) else [cfg["train"]]
    train_files = [p for t in tdirs for p in _mr_list(work / t)]
    val_files = []
    if cfg.get("val") in tdirs and MRCNN_VAL_FRAC > 0:   # แยก val จากภาพจริงใน train/ แบบเดียวกับโน้ตบุ๊กเทรน YOLO
        real = _mr_list(work / "train" / "images")
        val_files = random.Random(MRCNN_VAL_SEED).sample(real, max(1, round(len(real) * MRCNN_VAL_FRAC)))
        vs = {p.stem for p in val_files}
        train_files = [p for p in train_files if p not in val_files and not any(p.stem.startswith(f"{v}_col-") for v in vs)]
    elif cfg.get("val") and cfg.get("val") not in tdirs:
        val_files = _mr_list(work / cfg["val"])
    train_files = [p for p in train_files if _mr_lbl(p).exists()]
    print(f"Mask R-CNN: train {len(train_files)} ภาพ | val {len(val_files)} ภาพ | {MRCNN_EXP}")
    random.seed(SEED)
    dl = torch.utils.data.DataLoader(_MRSet(train_files, True), batch_size=MRCNN_BATCH, shuffle=True, num_workers=2,
                                     collate_fn=lambda b: tuple(zip(*b)), drop_last=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_maskrcnn(pretrained=True).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=MRCNN_LR, momentum=0.9, weight_decay=1e-4)
    it_per_ep = len(dl); total = it_per_ep * MRCNN_EPOCHS
    steps = [int(0.7 * total), int(0.9 * total)]
    lr_at = lambda it: min(1.0, (it + 1) / 300) * (0.1 ** sum(it >= s_ for s_ in steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    start, best, best_ep, hist, wait = 0, -1.0, -1, [], 0
    last = MR_DIR / "last.pth"
    if last.exists() and not MRCNN_RETRAIN:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_ep, hist, wait = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["hist"], ck["wait"]
        print(f"  เทรนต่อจาก epoch {start}")
    t_start = time.time()
    for ep in range(start, MRCNN_EPOCHS):
        model.train(); tl, n = 0.0, 0; te = time.time()
        for xs, ts in dl:
            xs = [x.to(dev) for x in xs]; ts = [{k: v.to(dev) for k, v in t.items()} for t in ts]
            with torch.autocast("cuda", enabled=dev == "cuda"):
                loss = sum(model(xs, ts).values())
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.detach().item(); n += 1
        if val_files:
            m5095, m50 = _mr_val_map(model, val_files, dev)
        else:
            m5095, m50 = float(ep), float("nan")          # ไม่มี val -> ใช้ epoch สุดท้าย
        hist.append({"epoch": ep + 1, "loss": tl / max(n, 1), "val_mask_mAP50-95": m5095 if val_files else None,
                     "val_mask_mAP50": m50 if val_files else None, "lr": opt.param_groups[0]["lr"], "sec": time.time() - te})
        print(f"  epoch {ep + 1}/{MRCNN_EPOCHS} loss {tl / max(n, 1):.3f}" +
              (f" | val mask mAP50-95 {m5095:.3f} mAP50 {m50:.3f}" if val_files else "") + f" | {time.time() - te:.0f}s")
        if m5095 > best:
            best, best_ep, wait = m5095, ep + 1, 0
            torch.save(model.state_dict(), MR_DIR / "best.pth")
        else:
            wait += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                    "best": best, "best_ep": best_ep, "hist": hist, "wait": wait}, last)
        if val_files and wait >= MRCNN_PATIENCE:
            print(f"  early stopping (val ไม่ดีขึ้น {MRCNN_PATIENCE} epoch)"); break
    info = {"arch": "maskrcnn_resnet50_fpn_v2 (torchvision, COCO pretrained)", "train_zip": str(MRCNN_TRAIN_ZIP),
            "exp": MRCNN_EXP, "n_train": len(train_files), "n_val": len(val_files), "val_frac": MRCNN_VAL_FRAC,
            "val_seed": MRCNN_VAL_SEED, "epochs_max": MRCNN_EPOCHS, "best_epoch": best_ep,
            "best_val_mask_mAP50-95": best if val_files else None, "batch": MRCNN_BATCH, "lr": MRCNN_LR,
            "optimizer": "SGD m0.9 wd1e-4, warmup 300 it, x0.1 @70%/90%", "amp": dev == "cuda",
            "input": [MRCNN_MIN_SIZE, MRCNN_MAX_SIZE], "augment": "hflip 0.5, brightness/contrast, hue/sat jitter",
            "train_minutes_this_session": round((time.time() - t_start) / 60, 1), "history": hist}
    (MR_DIR / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    (MR_DIR / "DONE").write_text("ok")
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    ax[0].plot(h.epoch, h.loss); ax[0].set_title("Mask R-CNN train loss"); ax[0].set_xlabel("epoch")
    if val_files:
        ax[1].plot(h.epoch, h["val_mask_mAP50-95"], label="mask mAP50-95"); ax[1].plot(h.epoch, h["val_mask_mAP50"], label="mask mAP50")
        ax[1].legend(); ax[1].set_title(f"val (best epoch {best_ep})")
    fig.tight_layout(); fig.savefig(MR_DIR / "training_curves.png", dpi=200); plt.show()
    del model; gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None
    print("บันทึก", MR_DIR / "best.pth")

import gc, matplotlib.pyplot as plt
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import contextlib
if MR_DIR is None:
    print("ไม่ได้เลือก Mask R-CNN ใน MODELS -> ข้าม")
elif Path(MRCNN_WEIGHTS).exists() and not MRCNN_RETRAIN:
    print("ใช้ Mask R-CNN ที่เทรนแล้ว:", MRCNN_WEIGHTS, "(ไม่เทรนในช่องนี้)")
else:
    assert torch.cuda.is_available(), "เทรน Mask R-CNN ต้องใช้ GPU: Runtime -> Change runtime type -> T4 GPU"
    assert MRCNN_TRAIN_ZIP.exists(), f"ไม่พบ {MRCNN_TRAIN_ZIP} (zip เดียวกับที่ใช้เทรน YOLO)"
    train_maskrcnn()

print('===== # 5) Pipeline', flush=True)
# 5) Pipeline หลังโมเดล (สเปก 04–08): 4 มุม -> แก้เอียง/ตัดภาพ -> ตรวจคุณภาพ -> จัดช่อง -> JSON
from shapely.geometry import Polygon, box as sbox
from shapely.validation import make_valid
import importlib, sys

# โค้ดขั้นจัดช่อง = AUCC\scripts\pipeline\column_assign.py (ฝังมาทั้งไฟล์ตอน build โน้ตบุ๊ก ใช้ตัวเดียวกัน)
CA_SRC = r'''# -*- coding: utf-8 -*-
"""
column_assign.py  —  สเปก REV 3 ขั้น 05 Column Assignment (ไม่ต้องเทรนเพิ่ม)

ภาพบอร์ด + mask โน้ตจากโมเดล (YOLO11m-seg) -> ขอบเขต 5 ช่อง (polygon) -> โน้ตแต่ละใบอยู่ช่องไหน

  1) OCR หาคำหัวคอลัมน์ (Backlog / Todo / Doing / Review / Done) จับคู่แบบ fuzzy -> ตำแหน่ง x ของแต่ละช่อง
     (ทาสีขาวทับโน้ตก่อน OCR จะได้ไม่อ่านข้อความบนโน้ต; หัวข้อต้องอยู่แถวเดียวกันและเรียงซ้าย -> ขวา)
  2) หาเส้นแบ่งแนวตั้งด้วย OpenCV: black-hat (เส้นหมึกบาง) -> morphology แนวตั้ง -> HoughLinesP
     -> รวมท่อนเส้นเป็นเส้น x = a*y + b (รองรับบอร์ดเอียง/มุมมองเฉียงเล็กน้อยโดยไม่ต้องแก้ perspective)
     เส้นแบ่งระหว่างหัวข้อ i กับ i+1 = เส้นที่อยู่ระหว่างสองหัวข้อและใกล้จุดกึ่งกลางที่สุด
     หาเส้นไม่เจอ -> fallback = จุดกึ่งกลางระหว่างหัวข้อ (บันทึกว่าใช้ fallback)
  3) โน้ตแต่ละใบ: สัดส่วนพื้นที่ mask ในแต่ละช่อง (เฉพาะส่วนที่อยู่ในพื้นที่ช่อง)
     ช่องที่มากสุด >= AMBIGUOUS_FRAC (0.70) -> assigned, น้อยกว่า -> ambiguous (คาบเส้น),
     อยู่ในพื้นที่ช่องรวมกัน < 30% -> unassigned   (ห้ามแบ่งช่องเท่ากัน ตามสเปก)

ใช้เป็นโมดูล:   cols = detect_columns(rgb, note_polygons);  col, status = assign_column(note_poly, cols["polygons"])
ใช้เป็นสคริปต์: python column_assign.py --images <โฟลเดอร์ภาพ> [--weights best.pt] [--out <โฟลเดอร์ผล>]
               -> <out>/<ภาพ>.json + <out>/<ภาพ>_columns.jpg (ภาพตรวจด้วยตา)
ต้องมี: pip install easyocr opencv-python shapely   (YOLO: pip install ultralytics)
"""
import difflib
import math
import re

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.validation import make_valid

COLUMNS = ["Backlog", "Todo", "Doing", "Review", "Done"]        # column_id 0–4 ซ้ายไปขวา
ALIASES = {"Todo": ["todo", "to do"], "Doing": ["doing", "in progress", "inprogress"]}
OCR_MIN_SCORE = 0.55       # ความคล้ายขั้นต่ำของคำที่ OCR อ่านได้กับชื่อหัวข้อ (difflib ratio 0–1)
HEADER_ROW_TOL = 0.08      # หัวข้อต้องอยู่สูงใกล้กัน: |y - median| <= ค่านี้ x ความสูงภาพ
LINE_MAX_TILT_DEG = 15     # เส้นแบ่งเอียงจากแนวตั้งได้ไม่เกินนี้
LINE_MIN_LEN = 0.12        # ความยาวรวมของเส้นขั้นต่ำ (x ความสูงภาพ)
NOTE_PAD = 0.012           # ขยาย mask โน้ตก่อนลบออก (x ด้านยาวภาพ) กันขอบ/เงาโน้ตกลายเป็นเส้น
AMBIGUOUS_FRAC = 0.70      # เท่ากับตอนทำ GT (make_gt.py)
MIN_INSIDE_FRAC = 0.30

_OCR = None


def get_ocr(gpu=None):
    """EasyOCR (ภาษาอังกฤษ) โหลดครั้งเดียว"""
    global _OCR
    if _OCR is None:
        import easyocr
        if gpu is None:
            try:
                import torch
                gpu = torch.cuda.is_available()
            except Exception:
                gpu = False
        _OCR = easyocr.Reader(["en"], gpu=gpu, verbose=False)
    return _OCR


def _norm(s):
    return re.sub(r"[^a-z ]", "", s.lower()).strip()


def match_header(text, names=COLUMNS):
    """คำที่ OCR อ่านได้ -> (ชื่อช่อง, คะแนน) ที่คล้ายที่สุด (fuzzy)"""
    t = _norm(text)
    if len(t.replace(" ", "")) < 3:
        return None, 0.0
    best, sc = None, 0.0
    for n in names:
        for a in [n.lower()] + ALIASES.get(n, []):
            r = max(difflib.SequenceMatcher(None, t, a).ratio(),
                    difflib.SequenceMatcher(None, t.replace(" ", ""), a.replace(" ", "")).ratio())
            if r > sc:
                best, sc = n, r
    return best, sc


def note_mask(shape, note_polygons, pad=NOTE_PAD):
    H, W = shape[:2]
    m = np.zeros((H, W), np.uint8)
    for p in note_polygons or []:
        if p is not None and len(p) >= 3:
            cv2.fillPoly(m, [np.asarray(p, np.int32).reshape(-1, 1, 2)], 255)
    k = max(3, int(pad * max(H, W))) | 1
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def find_headers(rgb, notes_m, names=COLUMNS, ocr=None):
    """OCR -> {ชื่อช่อง: {"x", "y_top", "y_bot", "text", "score", "box"}}"""
    H = rgb.shape[0]
    img = rgb.copy()
    img[notes_m > 0] = 255                                   # ไม่ให้อ่านข้อความบนโน้ต
    res = (ocr or get_ocr()).readtext(img, paragraph=False)
    cands = []
    for box, text, conf in res:
        b = np.asarray(box, float)
        # OCR อาจอ่านหลายหัวข้อติดกันเป็นข้อความเดียว ("Backloc ( Todof") -> ลองทั้งข้อความ, ทีละคำ และคู่คำติดกัน
        toks = [(m.start(), m.end()) for m in re.finditer(r"[A-Za-z]+", text)]
        spans = [(0, len(text))] + toks + [(toks[k][0], toks[k + 1][1]) for k in range(len(toks) - 1)]
        for s0, s1 in dict.fromkeys(spans):
            name, sc = match_header(text[s0:s1], names)
            if name is None or sc < OCR_MIN_SCORE:
                continue
            f0, f1 = s0 / max(len(text), 1), s1 / max(len(text), 1)      # ตำแหน่งตัวอักษร -> ตำแหน่ง x ในกรอบ
            xl, xr = b[:, 0].min(), b[:, 0].max()
            x0, x1 = xl + f0 * (xr - xl), xl + f1 * (xr - xl)
            cands.append({"name": name, "x": float((x0 + x1) / 2), "y": float(b[:, 1].mean()),
                          "y_top": float(b[:, 1].min()), "y_bot": float(b[:, 1].max()),
                          "text": text[s0:s1], "score": round(sc, 3), "ocr_conf": round(float(conf), 3),
                          "box": [[x0, b[:, 1].min()], [x1, b[:, 1].min()], [x1, b[:, 1].max()], [x0, b[:, 1].max()]]})
    if not cands:
        return {}
    # หัวข้อทั้งหมดอยู่แถวเดียวกัน: ใช้ค่ากลาง y ของคำที่คะแนนสูง แล้วตัดคำที่อยู่ไกลแถว
    ys = np.array([c["y"] for c in cands]); w = np.array([c["score"] for c in cands])
    y_med = float(np.median(ys[w >= np.quantile(w, 0.5)]))
    cands = [c for c in cands if abs(c["y"] - y_med) <= HEADER_ROW_TOL * H]
    best = {}
    for c in sorted(cands, key=lambda c: -c["score"]):
        best.setdefault(c["name"], c)
    # ต้องเรียงซ้าย -> ขวาตามลำดับช่อง: ตัดตัวที่ขัดลำดับ (เก็บชุดใหญ่สุดที่เรียงถูก)
    found = [n for n in names if n in best]
    keep = _longest_increasing(found, [best[n]["x"] for n in found])
    return {n: best[n] for n in keep}


def _longest_increasing(keys, xs):
    n = len(keys)
    if n == 0:
        return []
    L, prev = [1] * n, [-1] * n
    for i in range(n):
        for j in range(i):
            if xs[j] < xs[i] and L[j] + 1 > L[i]:
                L[i], prev[i] = L[j] + 1, j
    i = int(np.argmax(L)); out = []
    while i >= 0:
        out.append(keys[i]); i = prev[i]
    return out[::-1]


def find_vertical_lines(rgb, notes_m, y0=0):
    """เส้นหมึกแนวตั้ง (เส้นแบ่งช่อง) -> list ของ {"a", "b", "y1", "y2", "len"} โดย x = a*y + b"""
    H, W = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # เส้นสี (แดง/น้ำเงิน) บนไวท์บอร์ดอาจไม่เข้มใน gray: ใช้ช่องสีที่มืดที่สุดด้วย
    dark = np.minimum(gray, rgb.min(axis=2))
    k = max(9, int(0.012 * max(H, W))) | 1
    bh = cv2.morphologyEx(dark, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bh[notes_m > 0] = 0
    bh[: max(int(y0), 0)] = 0
    thr = max(12.0, float(np.percentile(bh, 99)) * 0.35)
    m = (bh > thr).astype(np.uint8) * 255
    vk = max(15, int(H / 40))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk)))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)))
    segs = cv2.HoughLinesP(m, 1, np.pi / 180, threshold=max(20, vk), minLineLength=vk, maxLineGap=int(H * 0.04))
    if segs is None:
        return []
    S = []
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(float):
        if y2 < y1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        L = math.hypot(x2 - x1, y2 - y1)
        if L == 0 or math.degrees(math.atan2(abs(x2 - x1), (y2 - y1))) > LINE_MAX_TILT_DEG:
            continue
        S.append((x1, y1, x2, y2, L))
    if not S:
        return []
    # รวมท่อนที่อยู่บนเส้นเดียวกัน (x ที่ความสูงกลางภาพใกล้กัน)
    ym = H * 0.5
    def x_at(s, y):
        x1, y1, x2, y2, _ = s
        return x1 if y2 == y1 else x1 + (x2 - x1) * (y - y1) / (y2 - y1)
    S.sort(key=lambda s: x_at(s, ym))
    groups, tol = [], max(6, 0.012 * W)
    for s in S:
        if groups and abs(x_at(s, ym) - np.average([x_at(t, ym) for t in groups[-1]],
                                                   weights=[t[4] for t in groups[-1]])) <= tol:
            groups[-1].append(s)
        else:
            groups.append([s])
    lines = []
    for g in groups:
        tot = sum(s[4] for s in g)
        if tot < LINE_MIN_LEN * H:
            continue
        ys = np.array([v for s in g for v in (s[1], s[3])]); xs = np.array([v for s in g for v in (s[0], s[2])])
        wts = np.repeat([s[4] for s in g], 2)
        a, b = np.polyfit(ys, xs, 1, w=wts) if np.ptp(ys) > 1 else (0.0, float(xs.mean()))
        lines.append({"a": float(a), "b": float(b), "y1": float(ys.min()), "y2": float(ys.max()), "len": float(tot)})
    return lines


def _xline(l, y):
    return l["a"] * y + l["b"]


def detect_columns(rgb, note_polygons=None, names=COLUMNS, ocr=None):
    """ภาพ + polygon โน้ต (จากโมเดล) -> {"polygons": {ชื่อช่อง: Nx2}, "headers", "lines", "dividers", "status"}
    status: ok / partial (บางเส้นใช้ fallback) / failed (หาหัวข้อได้ < 2 คำ -> ไม่จัดช่อง)"""
    H, W = rgb.shape[:2]
    nm = note_mask(rgb.shape, note_polygons)
    hd = find_headers(rgb, nm, names, ocr)
    out = {"headers": hd, "lines": [], "dividers": [], "polygons": None, "status": "failed",
           "n_headers": len(hd), "n_lines": 0, "n_fallback": 0}
    if len(hd) < 2:
        return out
    y_head = float(np.median([h["y"] for h in hd.values()]))
    y_top = float(max(h["y_bot"] for h in hd.values()))          # พื้นที่วางโน้ต = ใต้หัวข้อ
    lines = find_vertical_lines(rgb, nm, y0=min(h["y_top"] for h in hd.values()) - 0.03 * H)
    # เส้นต้องยาวลงมาใต้แถวหัวข้อ (กันขอบทีวี/กรอบรูปด้านบน)
    lines = [l for l in lines if l["y2"] > y_top + 0.05 * H]
    out["lines"], out["n_lines"] = lines, len(lines)

    # ตำแหน่ง x ของหัวข้อทุกช่อง: ที่หาไม่เจอ ประมาณจากเพื่อนบ้าน (เชิงเส้นตามลำดับ)
    idx = [names.index(n) for n in hd]; xs = [hd[n]["x"] for n in hd]
    hx = {n: hd[n]["x"] if n in hd else float(np.interp(names.index(n), idx, xs, left=np.nan, right=np.nan))
          for n in names}
    if any(np.isnan(v) for v in hx.values()):
        a, b = np.polyfit(idx, xs, 1)
        hx = {n: (v if not np.isnan(v) else a * names.index(n) + b) for n, v in hx.items()}
    hxs = [hx[n] for n in names]

    def pick(lo, hi, target):
        c = [l for l in lines if lo < _xline(l, y_head) < hi]
        return min(c, key=lambda l: abs(_xline(l, y_head) - target)) if c else None

    def const(x):
        return {"a": 0.0, "b": float(x), "y1": y_top, "y2": float(H), "len": 0.0}

    bounds, src = [], []
    # ขอบซ้าย
    w0 = (hxs[1] - hxs[0]) if len(hxs) > 1 else W * 0.2
    l = pick(hxs[0] - 0.9 * w0, hxs[0], hxs[0] - 0.5 * w0)
    bounds.append(l or const(0.0)); src.append("line" if l else "edge")
    for i in range(len(names) - 1):                               # เส้นแบ่งระหว่างหัวข้อ i กับ i+1
        mid = (hxs[i] + hxs[i + 1]) / 2
        l = pick(hxs[i], hxs[i + 1], mid)
        bounds.append(l or const(mid)); src.append("line" if l else "fallback")
    wn = hxs[-1] - hxs[-2]
    l = pick(hxs[-1], hxs[-1] + 0.9 * wn, hxs[-1] + 0.5 * wn)
    bounds.append(l or const(W - 1.0)); src.append("line" if l else "edge")
    # ขอบนอก (ซ้ายสุด/ขวาสุด) ไม่มีเส้น = ใช้ขอบภาพ (ปกติ ไม่นับเป็น fallback) -> นับ fallback เฉพาะเส้นแบ่งใน
    out["n_fallback"] = sum(s == "fallback" for s in src[1:-1])

    y_bot = float(H - 1)
    polys = {}
    for i, n in enumerate(names):
        L_, R_ = bounds[i], bounds[i + 1]
        polys[n] = [[_xline(L_, y_top), y_top], [_xline(R_, y_top), y_top],
                    [_xline(R_, y_bot), y_bot], [_xline(L_, y_bot), y_bot]]
        polys[n] = [[round(float(np.clip(x, 0, W - 1)), 1), round(y, 1)] for x, y in polys[n]]
    out["dividers"] = [{"x_at_header": round(_xline(b, y_head), 1), "a": round(b["a"], 5), "source": s}
                       for b, s in zip(bounds, src)]
    out["polygons"] = polys
    out["status"] = "ok" if out["n_fallback"] == 0 and len(hd) == len(names) else "partial"
    out["y_top"] = y_top
    return out


def spoly(pts):
    p = Polygon(np.asarray(pts, float))
    return p if p.is_valid else make_valid(p).buffer(0)


def assign_column(region, col_polys, ambiguous_frac=AMBIGUOUS_FRAC):
    """region = shapely polygon ของ mask โน้ต, col_polys = {ชื่อ: shapely polygon} -> (ชื่อช่อง | None, status)"""
    if not col_polys:
        return None, "unassigned"
    inter = {k: region.intersection(p).area for k, p in col_polys.items()}
    inside = sum(inter.values())
    if inside < MIN_INSIDE_FRAC * max(region.area, 1e-9):
        return None, "unassigned"
    best = max(inter, key=inter.get)
    return (best, "assigned") if inter[best] / inside >= ambiguous_frac else (None, "ambiguous")


def draw_columns(rgb, det, note_polygons=None, labels=None):
    """ภาพตรวจด้วยตา: ขอบเขตช่อง (สีต่อช่อง), เส้นที่ Hough เจอ (เขียว), หัวข้อที่ OCR เจอ, ชื่อช่องของโน้ต"""
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    H = im.shape[0]
    pal = [(60, 60, 230), (0, 160, 255), (0, 200, 200), (200, 120, 0), (160, 0, 160)]
    for l in det.get("lines", []):
        cv2.line(im, (int(_xline(l, l["y1"])), int(l["y1"])), (int(_xline(l, l["y2"])), int(l["y2"])), (0, 200, 0), 3)
    if det.get("polygons"):
        for i, (n, p) in enumerate(det["polygons"].items()):
            cv2.polylines(im, [np.asarray(p, np.int32)], True, pal[i % 5], 2)
    for n, h in det.get("headers", {}).items():
        cv2.polylines(im, [np.asarray(h["box"], np.int32)], True, (255, 0, 0), 2)
        cv2.putText(im, f"{n} {h['score']:.2f}", (int(h["box"][0][0]), int(h["box"][0][1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, H / 1400, (255, 0, 0), 2)
    for k, p in enumerate(note_polygons or []):
        if p is None:
            continue
        pts = np.asarray(p, np.int32)
        lab = labels[k] if labels else ""
        col = pal[COLUMNS.index(lab)] if lab in COLUMNS else (128, 128, 128)
        cv2.polylines(im, [pts], True, col, 2)
        c = pts.mean(0).astype(int)
        cv2.putText(im, lab[:4], (int(c[0]) - 20, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, H / 1600, col, 2)
    return im


def main():
    import argparse, json
    from pathlib import Path
    ap = argparse.ArgumentParser(description="หาช่อง kanban ของโน้ต (OCR หัวข้อ + เส้นแบ่ง)")
    ap.add_argument("--images", required=True, help="โฟลเดอร์ภาพ หรือไฟล์ภาพเดียว")
    ap.add_argument("--weights", default=None, help="best.pt / best.onnx ของ YOLO-seg (ไม่ใส่ = หาช่องอย่างเดียว)")
    ap.add_argument("--out", default="column_out")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    src = Path(a.images)
    paths = [src] if src.is_file() else sorted(p for p in src.iterdir()
                                               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = None
    if a.weights:
        from ultralytics import YOLO
        model = YOLO(a.weights, task="segment")
    for p in paths:
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        polys = []
        if model is not None:
            r = model.predict(rgb[..., ::-1], imgsz=a.imgsz, conf=a.conf, retina_masks=True, verbose=False)[0]
            polys = [np.asarray(m, float) for m in (r.masks.xy if r.masks is not None else []) if len(m) >= 3]
        det = detect_columns(rgb, polys)
        cp = {k: spoly(v) for k, v in det["polygons"].items()} if det["polygons"] else None
        notes = []
        for k, q in enumerate(polys, 1):
            col, st = assign_column(spoly(q), cp)
            notes.append({"instance_id": f"NOTE_{k:03d}", "column": col,
                          "column_id": None if col is None else COLUMNS.index(col), "column_assignment_status": st})
        cv2.imwrite(str(out / f"{p.stem}_columns.jpg"),
                    draw_columns(rgb, det, polys, [n["column"] or n["column_assignment_status"] for n in notes]))
        (out / f"{p.stem}.json").write_text(json.dumps(
            {"image": p.name, "status": det["status"], "column_polygons": det["polygons"], "dividers": det["dividers"],
             "headers": {n: {k: h[k] for k in ("text", "score", "x")} for n, h in det["headers"].items()},
             "notes": notes}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{p.name}: {det['status']}  หัวข้อ {det['n_headers']}/5  เส้น {det['n_lines']}  "
              f"fallback {det['n_fallback']}  โน้ต {len(notes)}")


if __name__ == "__main__":
    main()
'''
Path(r"/tmp/aucc_eval_nqi0ptqv/ca/column_assign.py").write_text(CA_SRC, encoding="utf-8")
sys.path.insert(0, r"/tmp/aucc_eval_nqi0ptqv/ca"); import column_assign as CA; importlib.reload(CA)
CA.AMBIGUOUS_FRAC = AMBIGUOUS_FRAC
assert CA.COLUMNS == COLUMNS, f"ชื่อช่องใน GT {COLUMNS} ไม่ตรงกับ column_assign.py {CA.COLUMNS}"
COL_CACHE = {}             # ผลหาช่องต่อ (โมเดล, variant, ภาพ): รอบวัดเวลาซ้ำใช้ผลเดิม แต่บวกเวลาเดิมเข้า latency

def order_corners(pts):
    """เรียง 4 จุดเป็น TL, TR, BR, BL (เหมือน make_gt.py)"""
    pts = np.asarray(pts, np.float64).reshape(4, 2)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)

def corners_from_polygon(poly):
    """approxPolyDP บน convex hull ให้ได้ 4 จุด, ไม่ได้ -> minAreaRect (บันทึกวิธีที่ใช้)"""
    c = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.1, 19):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            return order_corners(a.reshape(4, 2)), "approxPolyDP"
        if len(a) < 4:
            break
    return order_corners(cv2.boxPoints(cv2.minAreaRect(c))), "minAreaRect"

def rotation_deg(c):
    (x0, y0), (x1, y1) = c[0], c[1]
    return math.degrees(math.atan2(y1 - y0, x1 - x0))

def spoly(pts):
    p = Polygon(np.asarray(pts, float))
    return p if p.is_valid else make_valid(p).buffer(0)

def rectify(rgb, corners):
    """warpPerspective จากภาพต้นฉบับ -> crop RGB ตั้งตรง"""
    tl, tr, br, bl = corners
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    w, h = max(w, 1), max(h, 1)
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def interior_angles(c):
    out = []
    for i in range(4):
        a, b, d = c[i - 1], c[i], c[(i + 1) % 4]
        v1, v2 = a - b, d - b
        out.append(math.degrees(math.acos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1))))
    return out

def quality(crop, corners, W, H):
    """สเปก 06: passed / warning / failed + เหตุผล (ห้ามทิ้งเงียบ)"""
    fail, warn = [], []
    area = cv2.contourArea(corners.astype(np.float32))
    if area < Q_MIN_AREA * W * H:
        fail.append("too_small")
    h, w = crop.shape[:2]
    if min(h, w) < Q_MIN_SIDE:
        warn.append("low_resolution")
    if max(h, w) / max(min(h, w), 1) > Q_MAX_ASPECT:
        warn.append("unusual_aspect")
    ang = interior_angles(corners)
    if min(ang) < Q_ANGLE_RANGE[0] or max(ang) > Q_ANGLE_RANGE[1]:
        warn.append("skewed_corners")
    if min(h, w) >= 8 and cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() < Q_BLUR_MIN:
        warn.append("blurry")
    return fail, warn

def assign_column(region, col_polys):
    """สเปก 05 (REV 3): สัดส่วนพื้นที่ mask/กรอบ ในแต่ละช่อง -> (ชื่อช่อง, assigned/ambiguous/unassigned) ใช้โค้ดเดียวกับ column_assign.py"""
    return CA.assign_column(region, col_polys, AMBIGUOUS_FRAC)

def detect_col_polys(rgb, keep, col_key):
    """สเปก 05: OCR หัวข้อ + เส้นแบ่ง -> {ชื่อช่อง: shapely polygon}, ผลละเอียด, เวลา (ms)
    ใช้ mask (หรือกรอบ) ของโน้ตที่โมเดลทายเพื่อลบโน้ตออกก่อน OCR/หาเส้น"""
    if col_key in COL_CACHE:
        return COL_CACHE[col_key]
    t = time.perf_counter()
    polys = [d["polygon"] if d["polygon"] is not None else
             np.array([[d["bbox"][0], d["bbox"][1]], [d["bbox"][2], d["bbox"][1]],
                       [d["bbox"][2], d["bbox"][3]], [d["bbox"][0], d["bbox"][3]]]) for d in keep]
    det = CA.detect_columns(rgb, polys)
    cp = {k: spoly(v) for k, v in det["polygons"].items()} if det["polygons"] else None
    res = (cp, det, (time.perf_counter() - t) * 1e3)
    if col_key is not None:
        COL_CACHE[col_key] = res
    return res

def run_pipeline(rgb, inst, kind, output, image_id, col_polys, crop_dir=None, col_key=None):
    """ใช้ผลของ adapter (เฉพาะ score >= CONF_OP) สร้าง instance ตาม schema สเปก 08 + เวลาแต่ละขั้น
    col_polys = ขอบช่องจาก GT (COLUMN_SOURCE="gt") หรือ "detect" = หาช่องเองจากภาพ (สเปก 05)"""
    H, W = rgb.shape[:2]
    t0 = time.perf_counter()
    keep = sorted([d for d in inst if d["score"] >= CONF_OP[kind]], key=lambda d: -d["score"])
    out, kept_regions = [], []
    t_col, col_det, extra_ms = 0.0, None, 0.0
    if isinstance(col_polys, str) and col_polys == "detect":
        hit = col_key in COL_CACHE
        tc = time.perf_counter()
        col_polys, col_det, t_det = detect_col_polys(rgb, keep, col_key)
        t_col += time.perf_counter() - tc
        extra_ms = t_det if hit else 0.0          # ใช้ผลใน cache = บวกเวลาตอนคำนวณจริงเข้า latency
    for j, d in enumerate(keep, 1):
        x1, y1, x2, y2 = d["bbox"]
        if output == "mask" and d["polygon"] is not None:
            corners, method = corners_from_polygon(d["polygon"])
            region = spoly(d["polygon"])
        else:
            corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float); method = "bbox"
            region = sbox(x1, y1, x2, y2)
        corners[:, 0] = corners[:, 0].clip(0, W - 1); corners[:, 1] = corners[:, 1].clip(0, H - 1)
        crop = rectify(rgb, corners) if method != "bbox" else rgb[int(max(y1, 0)):int(min(y2, H)), int(max(x1, 0)):int(min(x2, W))]
        if crop.size == 0:
            crop = np.zeros((1, 1, 3), np.uint8)
        fail, warn = quality(crop, corners, W, H)
        for r_ in kept_regions:                                  # ซ้ำกับใบที่ score สูงกว่า
            u = region.union(r_).area
            if u > 0 and region.intersection(r_).area / u >= Q_DUP_IOU:
                fail.append("duplicate"); break
        if not fail:
            kept_regions.append(region)
        status = "failed" if fail else ("warning" if warn else "passed")
        tc = time.perf_counter()
        col_id, col_status = assign_column(region, col_polys)
        t_col += time.perf_counter() - tc
        iid = f"NOTE_{j:03d}"
        cp = crop_dir / f"{iid}.png" if (crop_dir is not None and SAVE_CROPS) else None   # บันทึกหลังจับเวลาเสร็จ
        out.append({"instance_id": iid, "bbox_xyxy": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                    "corners": corners.round(1).tolist(), "corners_method": method,
                    "rotation_deg": round(rotation_deg(corners), 2), "confidence": round(d["score"], 4),
                    "column_id": None if col_id is None else COLUMNS.index(col_id), "column": col_id,
                    "column_assignment_status": col_status,
                    "rectified_crop": str(cp.relative_to(RUN_DIR)) if cp else None,
                    "quality_status": status, "quality_reasons": fail + warn,
                    "_polygon": d["polygon"], "_region": region, "_crop": crop, "_crop_path": cp})
    total = (time.perf_counter() - t0) * 1e3
    return out, {"crop_quality": total - t_col * 1e3, "column_assignment": t_col * 1e3 + extra_ms,
                 "column_det": col_det, "extra_ms": extra_ms}

def col_polys_of(g):
    cp = g.get("column_polygons")
    return {k: spoly(v) for k, v in cp.items()} if cp else None
print("pipeline พร้อม  (จัดช่องจาก:", "OCR+เส้นแบ่ง" if COLUMN_SOURCE == "detected" else "GT oracle", ")")
if COLUMN_SOURCE == "detected":
    _t = time.time(); CA.get_ocr(); print(f"โหลด EasyOCR แล้ว ({time.time() - _t:.0f} วินาที)")

print('===== # 6) Evaluator', flush=True)
# 6) Evaluator กลาง (ใช้กับทุกโมเดลเหมือนกัน)
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import contextlib

def poly_rle(poly, H, W):
    p = np.asarray(poly, float).reshape(-1).tolist()
    return mu.merge(mu.frPyObjects([p], H, W))

def box_iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)

def iou_pred_gt(preds, g, use_mask):
    H, W = g["height"], g["width"]
    gts = g["notes"]
    if not preds or not gts:
        return np.zeros((len(preds), len(gts)))
    if use_mask:
        dr = [poly_rle(p["_polygon"], H, W) if p["_polygon"] is not None else
              mu.frPyObjects([[p["bbox_xyxy"][0], p["bbox_xyxy"][1], p["bbox_xyxy"][2] - p["bbox_xyxy"][0],
                               p["bbox_xyxy"][3] - p["bbox_xyxy"][1]]], H, W)[0] for p in preds]
        gr = [poly_rle(n["polygon"], H, W) for n in gts]
        return np.asarray(mu.iou(dr, gr, [0] * len(gr))).reshape(len(dr), len(gr))
    return box_iou([p["bbox_xyxy"] for p in preds], [n["bbox_xyxy"] for n in gts])

def greedy_match(iou, thr=IOU_MATCH):
    """preds เรียงตาม score มาก->น้อยแล้ว: แต่ละใบจับ GT ที่ว่างและ IoU สูงสุด (>= thr) -> list (pi, gi, iou)"""
    used, pairs = set(), []
    for i in range(iou.shape[0]):
        cand = [(iou[i, j], j) for j in range(iou.shape[1]) if j not in used and iou[i, j] >= thr]
        if cand:
            v, j = max(cand); used.add(j); pairs.append((i, j, float(v)))
    return pairs

def coco_eval(raw_by_img, ids, use_mask):
    """COCO mAP@50 และ mAP@50:95 (box หรือ segm) จากผลทายทุก score >= CONF_MAP"""
    images, anns, dets = [], [], []
    for k, i in enumerate(ids, 1):
        g = GT[i]; H, W = g["height"], g["width"]
        images.append({"id": k, "width": W, "height": H})
        for n in g["notes"]:
            x1, y1, x2, y2 = n["bbox_xyxy"]
            seg = [np.asarray(n["polygon"], float).reshape(-1).tolist()]
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": float(mu.area(poly_rle(n["polygon"], H, W))) if use_mask else (x2 - x1) * (y2 - y1),
                         "segmentation": seg, "iscrowd": 0})
        for d in raw_by_img.get(i, []):
            x1, y1, x2, y2 = d["bbox"]
            e = {"image_id": k, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d["score"]}
            if use_mask:
                if d["polygon"] is None:
                    continue
                r = poly_rle(d["polygon"], H, W); r["counts"] = r["counts"].decode() if isinstance(r["counts"], bytes) else r["counts"]
                e["segmentation"] = r
            dets.append(e)
    if not anns:
        return np.nan, np.nan
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(); gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "note"}]}
        gt.createIndex()
        if not dets:
            return 0.0, 0.0
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "segm" if use_mask else "bbox")
        E.params.maxDets = [1, 10, 100]
        E.evaluate(); E.accumulate(); E.summarize()
    return float(E.stats[1]), float(E.stats[0])

def corner_err(pc, gc):
    pc, gc = np.asarray(pc, float), np.asarray(gc, float)
    e = np.linalg.norm(pc - gc, axis=1).mean()
    diag = np.linalg.norm(gc.max(0) - gc.min(0))
    return float(e), float(e / max(diag, 1e-9))

def angle_err(a, b):
    return abs(((a - b + 45) % 90) - 45)

def crop_regions(p):
    """E4: พื้นที่ที่ crop แต่ละวิธีครอบ (พิกัดภาพ) -> perspective (4 มุม), bbox, affine (minAreaRect)"""
    x1, y1, x2, y2 = p["bbox_xyxy"]
    out = {"bbox": sbox(x1, y1, x2, y2)}
    if p["corners_method"] != "bbox":
        out["perspective"] = spoly(p["corners"])
        out["affine"] = spoly(cv2.boxPoints(cv2.minAreaRect(np.asarray(p["_polygon"], np.float32))))
    return out
print("evaluator พร้อม")

print('===== # 7) รัน E1', flush=True)
# 7) รัน E1: ทุกโมเดล ทุกภาพ -> log ตามสเปก (image_results.csv, note_results.csv, predictions/, crops/)
import gc, platform, psutil, traceback, sys
try:
    import torch
except ImportError:
    torch = None

def preprocess(rgb, variant):
    """E3: original / clahe (ช่อง L ของ LAB) / gamma อัตโนมัติ (ความสว่างเฉลี่ย -> GAMMA_TARGET)"""
    if variant == "original":
        return rgb
    if variant == "clahe":
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(CLAHE_CLIP, (CLAHE_TILE, CLAHE_TILE)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if variant == "gamma":
        mean = float(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).mean()) / 255
        g = math.log(GAMMA_TARGET) / math.log(min(max(mean, 1e-3), 0.999))
        lut = np.clip(((np.arange(256) / 255) ** g) * 255, 0, 255).astype(np.uint8)
        return cv2.LUT(rgb, lut)
    raise ValueError(variant)

def divider_err(det_polys, gt_polys, W, H):
    """ความคลาดของเส้นแบ่งช่องด้านใน (4 เส้น) เทียบ GT: |x| ที่กลางพื้นที่ช่อง หารความกว้างภาพ"""
    if not det_polys or not gt_polys:
        return np.nan
    e = []
    for k in COLUMNS[:-1]:
        g_, d_ = np.asarray(gt_polys[k], float), np.asarray(det_polys[k], float)
        yg = (g_[1, 1] + g_[2, 1]) / 2
        def x_at(p, y):   # ขอบขวาของช่อง (จุด TR -> BR)
            (x1, y1), (x2, y2) = p[1], p[2]
            return x1 if y2 == y1 else x1 + (x2 - x1) * (y - y1) / (y2 - y1)
        e.append(abs(x_at(d_, yg) - x_at(g_, yg)) / W)
    return float(np.mean(e))

def col_det_row(det, g):
    if det is None:
        return {"column_det_status": "gt" if COLUMN_SOURCE == "gt" else "", "n_headers": np.nan, "n_lines": np.nan,
                "n_fallback": np.nan, "divider_err_norm": np.nan}
    return {"column_det_status": det["status"], "n_headers": det["n_headers"], "n_lines": det["n_lines"],
            "n_fallback": det["n_fallback"],
            "divider_err_norm": divider_err(det["polygons"], g.get("column_polygons"), g["width"], g["height"])}

def evaluate_model(name, ad, variant="original", save_logs=True):
    """คืน (image_rows, note_rows, raw_by_img, summary)"""
    kind, output = ad.kind, ad.output
    use_mask = output == "mask"
    proc = psutil.Process()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    peak_rss = proc.memory_info().rss
    rgb0 = load_rgb(GT[IDS[0]]["path"])
    is_gem = kind.startswith("gemini")
    if not is_gem:
        for _ in range(WARMUP):
            ad.predict(preprocess(rgb0, variant))
    img_rows, note_rows, raw = [], [], {}
    for i in IDS:
        g = GT[i]
        rgb = load_rgb(g["path"])
        row = {"model": name, "variant": variant, "image_id": i, "condition": g["condition"], "blur": g.get("blur", False),
               "n_gt": len(g["notes"])}
        try:
            times = []
            reps = 1 if is_gem else N_REPEAT
            for r_ in range(reps):
                t0 = time.perf_counter()
                tp0 = time.perf_counter(); x = preprocess(rgb, variant); pre_ms = (time.perf_counter() - tp0) * 1e3
                inst, tm = ad.predict(x, image_id=i) if is_gem else ad.predict(x)
                cdir = None
                if save_logs and r_ == 0 and SAVE_CROPS:
                    cdir = RUN_DIR / "crops" / name / i; cdir.mkdir(parents=True, exist_ok=True)
                cpol = "detect" if COLUMN_SOURCE == "detected" else col_polys_of(g)
                preds, tp = run_pipeline(rgb, inst, kind, output, i, cpol, cdir, col_key=(name, variant, i))
                total = (time.perf_counter() - t0) * 1e3 + tp["extra_ms"]
                times.append(total)
                for p in preds:                                   # เขียนไฟล์ crop ไม่นับรวมใน latency
                    if p["_crop_path"] is not None:
                        Image.fromarray(np.ascontiguousarray(p["_crop"])).save(p["_crop_path"])
                if r_ == 0:
                    first = (inst, preds, tm, tp, pre_ms)
            peak_rss = max(peak_rss, proc.memory_info().rss)
            inst, preds, tm, tp, pre_ms = first
            raw[i] = inst
            iou = iou_pred_gt(preds, g, use_mask)
            pairs = greedy_match(iou)
            n_tp = len(pairs); n_fp = len(preds) - n_tp; n_fn = len(g["notes"]) - n_tp
            P = n_tp / max(len(preds), 1); R = n_tp / max(len(g["notes"]), 1)
            row.update({"n_pred": len(preds), "tp": n_tp, "fp": n_fp, "fn": n_fn, "precision": P, "recall": R,
                        "f1": 2 * P * R / max(P + R, 1e-9) if (P + R) else 0.0, "count_error": len(preds) - len(g["notes"]),
                        "mean_iou_matched": np.mean([v for *_, v in pairs]) if pairs else np.nan,
                        "e3_preprocess_ms": pre_ms, "preprocess_ms": tm["preprocess"], "inference_ms": tm["inference"],
                        "postprocess_ms": tm["postprocess"], "crop_quality_ms": tp["crop_quality"],
                        "column_assignment_ms": tp["column_assignment"],
                        **col_det_row(tp["column_det"], g),
                        "total_ms": float(np.mean(times)), "total_ms_runs": json.dumps([round(t, 2) for t in times]),
                        "status": "ok", "error": ""})
            # รายโน้ต: ผลทายที่จับคู่ได้ (TP), ผลทายเกิน (FP), GT ที่หาไม่เจอ (FN)
            matched_g = {gi: (pi, v) for pi, gi, v in pairs}
            matched_p = {pi: gi for pi, gi, _ in pairs}
            for pi, p in enumerate(preds):
                gi = matched_p.get(pi)
                n = g["notes"][gi] if gi is not None else None
                rec = {"model": name, "variant": variant, "image_id": i, "condition": g["condition"],
                       "instance_id": p["instance_id"], "match": "TP" if n else "FP",
                       "gt_instance_id": n["instance_id"] if n else None, "confidence": p["confidence"],
                       "iou": float(iou[pi, gi]) if n else np.nan,
                       "box_iou": float(box_iou([p["bbox_xyxy"]], [n["bbox_xyxy"]])[0, 0]) if n else np.nan,
                       "bbox_xyxy": json.dumps(p["bbox_xyxy"]), "corners": json.dumps(p["corners"]),
                       "corners_method": p["corners_method"], "rotation_deg": p["rotation_deg"],
                       "quality_status": p["quality_status"], "quality_reasons": "|".join(p["quality_reasons"]),
                       "predicted_column": p["column"], "column_assignment_status": p["column_assignment_status"],
                       "gt_column": n["gt_column"] if n else None, "gt_column_status": n["gt_column_status"] if n else None,
                       "ink_color_gt": n["ink_color_gt"] if n else None, "note_color": n["note_color"] if n else None,
                       "rectified_crop": p["rectified_crop"]}
                if n:
                    ce, cen = corner_err(p["corners"], n["corners"])
                    rec.update({"corner_err_px": ce, "corner_err_norm": cen,
                                "angle_err_deg": angle_err(p["rotation_deg"], n["rotation_deg"])})
                    gp = spoly(n["polygon"])
                    for meth, reg in crop_regions(p).items():
                        rec[f"{meth}_coverage"] = reg.intersection(gp).area / max(gp.area, 1e-9)
                        rec[f"{meth}_leakage"] = reg.difference(gp).area / max(reg.area, 1e-9)
                        if meth != "perspective":
                            cc = order_corners(np.asarray(reg.exterior.coords)[:4]) if meth == "affine" else \
                                 np.array([[reg.bounds[0], reg.bounds[1]], [reg.bounds[2], reg.bounds[1]],
                                           [reg.bounds[2], reg.bounds[3]], [reg.bounds[0], reg.bounds[3]]])
                            rec[f"{meth}_corner_err_px"] = corner_err(cc, n["corners"])[0]
                note_rows.append(rec)
            for gi, n in enumerate(g["notes"]):
                if gi not in matched_g:
                    note_rows.append({"model": name, "variant": variant, "image_id": i, "condition": g["condition"],
                                      "instance_id": None, "match": "FN", "gt_instance_id": n["instance_id"],
                                      "gt_column": n["gt_column"], "gt_column_status": n["gt_column_status"],
                                      "ink_color_gt": n["ink_color_gt"], "note_color": n["note_color"]})
            if save_logs:
                pd_ = RUN_DIR / "predictions" / name; pd_.mkdir(parents=True, exist_ok=True)
                (pd_ / f"{i}.json").write_text(json.dumps({
                    "image_id": i, "model": name, "width": g["width"], "height": g["height"],
                    "column_source": COLUMN_SOURCE,
                    "column_polygons": (tp["column_det"] or {}).get("polygons") if COLUMN_SOURCE == "detected" else g.get("column_polygons"),
                    "column_dividers": (tp["column_det"] or {}).get("dividers"),
                    "instances": [{k: v for k, v in p.items() if not k.startswith("_")} for p in preds]},
                    ensure_ascii=False, indent=1), encoding="utf-8")
        except GeminiFatal as e:
            print(f"!! {name} หยุด: {e}")
            row.update({"status": "failed", "error": str(e)[:200]})
            img_rows.append(row)
            break
        except Exception as e:
            traceback.print_exc()
            row.update({"status": "failed", "error": str(e)[:200]})
        img_rows.append(row)
    vram = torch.cuda.max_memory_allocated() / 2**20 if torch is not None and torch.cuda.is_available() else np.nan
    return img_rows, note_rows, raw, {"peak_rss_mb": peak_rss / 2**20, "peak_vram_mb": vram}

ADAPTERS, IMG_ROWS, NOTE_ROWS, RAW, RES = {}, [], [], {}, {}
for name, (kind, val) in MODELS.items():
    print(f"\n=== {name} ===")
    try:
        ad = make_adapter(kind, val)
    except Exception as e:
        print(f"!! โหลด {name} ไม่ได้: {e} -> ข้าม"); continue
    ADAPTERS[name] = ad
    t0 = time.time()
    ir, nr, raw, res = evaluate_model(name, ad)
    IMG_ROWS += ir; NOTE_ROWS += nr; RAW[name] = raw; RES[name] = res
    ok = sum(r["status"] == "ok" for r in ir)
    print(f"  {ok}/{len(ir)} ภาพสำเร็จ, {time.time() - t0:.0f} วินาที, peak RAM {res['peak_rss_mb']:.0f} MB")
    gc.collect()

IMG = pd.DataFrame(IMG_ROWS); NOTES = pd.DataFrame(NOTE_ROWS)
IMG.to_csv(RUN_DIR / "image_results.csv", index=False)
NOTES.to_csv(RUN_DIR / "note_results.csv", index=False)

# experiment_config.json (สเปก: model/version/weights, dataset, input size, thresholds, hardware, batch, precision, seed, prompt ...)
gpu = torch.cuda.get_device_name(0) if torch is not None and torch.cuda.is_available() else None
cfg_out = {
    "run_id": RUN_ID, "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    "dataset": {"name": DATASET_NAME, "source": str(TEST_SOURCE), "n_images": len(IDS),
                "n_notes": int(len(DS)), "conditions": DS.groupby("condition").image_id.nunique().to_dict(),
                "board_template_version": sorted({str(GT[i].get("board_template")) for i in IDS})},
    "models": {n: {**ADAPTERS[n].info(), "weights": str(MODELS[n][1]) if MODELS[n][0] in ("yolo", "maskrcnn") else None,
                   "conf_operational": CONF_OP[ADAPTERS[n].kind]} for n in ADAPTERS},
    "input_size": IMGSZ, "maskrcnn_input": [MRCNN_MIN_SIZE, MRCNN_MAX_SIZE], "batch": 1, "precision": "fp32", "yolo_device": str(YOLO_DEVICE),
    "column_assignment": {"source": COLUMN_SOURCE, "method": "EasyOCR header fuzzy match + black-hat/HoughLinesP dividers, fallback midpoint",
                          "ocr_min_score": CA.OCR_MIN_SCORE, "header_row_tol": CA.HEADER_ROW_TOL,
                          "line_max_tilt_deg": CA.LINE_MAX_TILT_DEG, "line_min_len": CA.LINE_MIN_LEN,
                          "ambiguous_frac": AMBIGUOUS_FRAC, "min_inside_frac": CA.MIN_INSIDE_FRAC},
    "thresholds": {"conf_map": CONF_MAP, "iou_match": IOU_MATCH, "ambiguous_frac": AMBIGUOUS_FRAC,
                   "gdino_box": GDINO_BOX_THR, "gdino_text": GDINO_TEXT_THR, "opencv_sat_min": CV_SAT_MIN,
                   "opencv_val_min": CV_VAL_MIN, "opencv_area": CV_AREA},
    "quality": {"min_area": Q_MIN_AREA, "min_side": Q_MIN_SIDE, "max_aspect": Q_MAX_ASPECT, "angle_range": Q_ANGLE_RANGE,
                "blur_min": Q_BLUR_MIN, "dup_iou": Q_DUP_IOU},
    "latency": {"warmup": WARMUP, "repeats": N_REPEAT, "gemini_repeats": 1},
    "preprocessing_default": "none", "e3_variants": E3_VARIANTS, "clahe": [CLAHE_CLIP, CLAHE_TILE], "gamma_target": GAMMA_TARGET,
    "prompts": {"gdino": GDINO_PROMPT, "gemini": GEMINI_PROMPT, "gemini_seg": GEMINI_SEG_PROMPT,
                "gemini_thinking": GEMINI_THINKING}, "seed": SEED,
    "maskrcnn_train": json.loads((Path(MODELS[[k for k in MODELS if MODELS[k][0] == "maskrcnn"][0]][1]).parent / "train_info.json").read_text())
                      if any(v[0] == "maskrcnn" for v in MODELS.values()) and
                         (Path(MODELS[[k for k in MODELS if MODELS[k][0] == "maskrcnn"][0]][1]).parent / "train_info.json").exists() else None,
    "hardware": {"cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
                 "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "gpu": gpu, "python": sys.version.split()[0]},
    "resources": RES,
    "gemini_tokens": {n: ADAPTERS[n].tokens for n in ADAPTERS if ADAPTERS[n].kind.startswith("gemini")},
    "gemini_seg_no_mask": {n: f"{ADAPTERS[n].n_no_mask}/{ADAPTERS[n].n_inst}" for n in ADAPTERS if ADAPTERS[n].kind == "gemini_seg"},
    **PEN,
}
(RUN_DIR / "experiment_config.json").write_text(json.dumps(cfg_out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print("\nบันทึก log:", RUN_DIR)

print('===== # 8) ตาราง E1', flush=True)
# 8) ตาราง E1 (เทียบโมเดล) + 95% CI (bootstrap ต่อภาพ) + Wilcoxon + กราฟ F1 vs latency
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10})
rng = np.random.default_rng(SEED)

def boot_ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    m = rng.choice(x, (N_BOOT, len(x))).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))

def save_table(df, name, caption=""):
    df.to_csv(RUN_DIR / "tables" / f"{name}.csv")
    try:
        (RUN_DIR / "tables" / f"{name}.tex").write_text(
            df.to_latex(float_format="%.3f", caption=caption, label=f"tab:{name}"), encoding="utf-8")
    except Exception as e:
        print("  (ข้าม .tex:", e, ")")
    try:
        (RUN_DIR / "tables" / f"{name}.md").write_text(df.to_markdown(floatfmt=".3f"), encoding="utf-8")
    except Exception:
        pass

def summarize(img, notes, raw_map, names, variant="original", ids=None):
    ids = ids or IDS
    rows = {}
    for n in names:
        d = img[(img.model == n) & (img.variant == variant) & (img.status == "ok") & (img.image_id.isin(ids))]
        if d.empty:
            continue
        nt = notes[(notes.model == n) & (notes.variant == variant) & (notes.image_id.isin(ids))]
        out = ADAPTERS[n].output
        tp, fp, fn = d.tp.sum(), d.fp.sum(), d.fn.sum()
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        raw = {i: raw_map[n].get(i, []) for i in ids}
        b50, b5095 = coco_eval(raw, ids, use_mask=False)
        m50, m5095 = coco_eval(raw, ids, use_mask=True) if out == "mask" else (np.nan, np.nan)
        lo, hi = boot_ci(d.f1)
        tpn = nt[nt.match == "TP"]
        colv = tpn[tpn.gt_column.notna()]
        gtn = nt[nt.match.isin(["TP", "FN"]) & nt.gt_column.notna()]
        rows[n] = {"output": out, "box mAP50": b50, "box mAP50-95": b5095, "mask mAP50": m50, "mask mAP50-95": m5095,
                   "P": P, "R": R, "F1 (micro)": 2 * P * R / max(P + R, 1e-9), "F1/img mean": d.f1.mean(),
                   "F1 95% CI": f"[{lo:.3f}, {hi:.3f}]",
                   "mask IoU (TP)": tpn.iou.mean() if out == "mask" else np.nan,
                   "Count MAE": d.count_error.abs().mean(), "count exact %": (d.count_error == 0).mean() * 100,
                   "column acc (TP)": (colv.predicted_column == colv.gt_column).mean() if len(colv) else np.nan,
                   "column E2E recall": (tpn.predicted_column == tpn.gt_column).sum() / max(len(gtn), 1) if len(gtn) else np.nan,
                   "ambiguous %": (tpn.column_assignment_status == "ambiguous").mean() * 100 if len(tpn) else np.nan,
                   "latency mean ms": d.total_ms.mean(), "latency median ms": d.total_ms.median(),
                   "latency P95 ms": d.total_ms.quantile(0.95),
                   "failure %": (img[(img.model == n) & (img.variant == variant)].status != "ok").mean() * 100}
    return pd.DataFrame(rows).T

names = list(ADAPTERS)
E1 = summarize(IMG, NOTES, RAW, names)
for n in names:
    E1.loc[n, "peak RAM MB"] = RES[n]["peak_rss_mb"]; E1.loc[n, "peak VRAM MB"] = RES[n]["peak_vram_mb"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(E1.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(E1, "E1_model_comparison", "E1: model comparison on the test set")

# ตารางหลักสำหรับ paper (คู่มือวิจัย E1: mAP@50, mAP@50:95, mask IoU) + ตระกูลโมเดล / วิธีเทรน
FAMILY = {"yolo": ("YOLO-seg (one-stage)", "fine-tuned (ours)"), "maskrcnn": ("Mask R-CNN (two-stage)", "fine-tuned, same data"),
          "gdino_sam2": ("SAM-based (open-vocab det + SAM 2)", "zero-shot"), "gemini": ("VLM (cloud)", "zero-shot, box only"),
          "gemini_seg": ("VLM (cloud)", "zero-shot, mask prompt"), "opencv": ("Classical (HSV + contour)", "no training")}
E1_main = pd.DataFrame({
    "family": [FAMILY[ADAPTERS[n].kind][0] for n in E1.index], "training": [FAMILY[ADAPTERS[n].kind][1] for n in E1.index],
    "box mAP@50": E1["box mAP50"], "box mAP@50:95": E1["box mAP50-95"],
    "mask mAP@50": E1["mask mAP50"], "mask mAP@50:95": E1["mask mAP50-95"], "mask IoU": E1["mask IoU (TP)"],
    "P": E1["P"], "R": E1["R"], "F1": E1["F1 (micro)"], "Count MAE": E1["Count MAE"],
    "latency ms": E1["latency mean ms"]}, index=E1.index)
for c in E1_main.columns[2:]:
    E1_main[c] = pd.to_numeric(E1_main[c], errors="coerce")
print("\nตารางหลัก E1 (paper):\n" + E1_main.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(E1_main, "E1_main", "E1: instance segmentation models from different families on the same test set "
           "(box-only models have no mask metrics)")
for n in ADAPTERS:
    if ADAPTERS[n].kind == "gemini_seg":
        print(f"  {n}: ใบที่ Gemini ไม่ส่ง mask มา {ADAPTERS[n].n_no_mask}/{ADAPTERS[n].n_inst} (ไม่นับใน mask mAP, จับคู่ด้วยกรอบแทน)")

# กราฟแท่ง: mAP@50 / mAP@50:95 (mask; โมเดลกรอบอย่างเดียวใช้ box) ทุกโมเดล
fig, ax = plt.subplots(figsize=(7.5, 3.6))
xx = np.arange(len(E1_main)); wb = 0.2
for k, (col, lab) in enumerate([("box mAP@50", "box mAP@50"), ("box mAP@50:95", "box mAP@50:95"),
                                 ("mask mAP@50", "mask mAP@50"), ("mask mAP@50:95", "mask mAP@50:95")]):
    ax.bar(xx + (k - 1.5) * wb, E1_main[col].fillna(0), wb, label=lab)
ax.set_xticks(xx); ax.set_xticklabels(E1_main.index, rotation=15, ha="right"); ax.set_ylim(0, 1.02)
ax.set_ylabel("AP"); ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.28)); ax.grid(axis="y", alpha=0.3)
ax.set_title("E1: COCO AP by model (box-only models have no mask AP)")
fig.tight_layout(); fig.savefig(RUN_DIR / "figures" / "E1_map_by_model.png"); plt.show()

# Wilcoxon signed-rank ต่อภาพ (F1) เทียบกับโมเดลที่ F1 สูงสุด
ref = E1["F1/img mean"].astype(float).idxmax()
piv = IMG[(IMG.variant == "original") & (IMG.status == "ok")].pivot(index="image_id", columns="model", values="f1")
st = []
for n in names:
    if n == ref or n not in piv:
        continue
    a, b = piv[ref].dropna(), piv[n].dropna(); c = a.index.intersection(b.index)
    try:
        p = wilcoxon(a[c], b[c], zero_method="zsplit").pvalue
    except ValueError:
        p = np.nan
    st.append({"reference": ref, "model": n, "n_images": len(c), "mean diff F1": (a[c] - b[c]).mean(), "wilcoxon p": p})
ST = pd.DataFrame(st).set_index("model") if st else pd.DataFrame()
if len(ST):
    print("\n" + ST.to_string(float_format=lambda v: f"{v:.4f}")); save_table(ST, "E1_wilcoxon", f"Wilcoxon signed-rank test of per-image F1 vs {ref}")

# กราฟ: F1 vs latency (log)
fig, ax = plt.subplots(figsize=(5.5, 4))
for n in E1.index:
    ax.scatter(E1.loc[n, "latency mean ms"], E1.loc[n, "F1 (micro)"], s=60)
    ax.annotate(n, (E1.loc[n, "latency mean ms"], E1.loc[n, "F1 (micro)"]), textcoords="offset points", xytext=(5, 5), fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("latency per image (ms, log)"); ax.set_ylabel("F1 @ IoU 0.5"); ax.grid(alpha=0.3)
ax.set_title("E1: accuracy vs speed"); fig.tight_layout(); fig.savefig(RUN_DIR / "figures" / "E1_f1_vs_latency.png"); plt.show()

# กราฟ: ส่วนประกอบของ latency
lat = IMG[(IMG.variant == "original") & (IMG.status == "ok")].groupby("model")[
    ["preprocess_ms", "inference_ms", "postprocess_ms", "crop_quality_ms", "column_assignment_ms"]].mean().reindex(names)
ax = lat.plot.barh(stacked=True, figsize=(7, 3.5)); ax.set_xlabel("ms per image (mean)"); ax.set_title("Latency breakdown")
plt.tight_layout(); plt.savefig(RUN_DIR / "figures" / "E1_latency_breakdown.png"); plt.show()
save_table(lat, "E1_latency_breakdown", "Mean latency per stage (ms)")

print('===== # 9) E2 robustness', flush=True)
# 9) E2 robustness: แยกตามสภาพถ่าย (และสีหมึกของโน้ต)
conds = [c for c in ["normal", "low_light", "bright", "uneven_shadow", "tilted", "combined"] if c in set(IMG.condition)] \
        + sorted(set(IMG.condition) - {"normal", "low_light", "bright", "uneven_shadow", "tilted", "combined"})
rows = []
for c in conds:
    ids_c = [i for i in IDS if GT[i]["condition"] == c]
    s = summarize(IMG, NOTES, RAW, names, ids=ids_c)
    for n in s.index:
        rows.append({"condition": c, "model": n, "images": len(ids_c), "F1": s.loc[n, "F1 (micro)"],
                     "box mAP50-95": s.loc[n, "box mAP50-95"], "mask mAP50-95": s.loc[n, "mask mAP50-95"],
                     "Count MAE": s.loc[n, "Count MAE"], "column E2E recall": s.loc[n, "column E2E recall"]})
E2 = pd.DataFrame(rows)
E2w = E2.pivot(index="model", columns="condition", values="F1").reindex(index=names, columns=conds)
print("F1 แยกสภาพถ่าย\n" + E2w.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(E2.set_index(["condition", "model"]), "E2_by_condition", "E2: robustness by capture condition")
if min(E2.groupby("condition").images.first()) < 20:
    print("* บางสภาพมีภาพน้อยกว่า 20 ภาพ (สเปกกำหนด 20/สภาพ) ตัวเลขยังแกว่ง")

ax = E2w.T.plot.bar(figsize=(8, 3.8), rot=0); ax.set_ylabel("F1 @ IoU 0.5"); ax.set_ylim(0, 1.02); ax.grid(axis="y", alpha=0.3)
ax.set_title("E2: F1 by capture condition"); plt.tight_layout(); plt.savefig(RUN_DIR / "figures" / "E2_f1_by_condition.png"); plt.show()

# สีหมึก (ตัวแปรย่อย): recall ของโน้ตแต่ละสีหมึก (TP / GT) พร้อม n
g_ = NOTES[(NOTES.variant == "original") & NOTES.match.isin(["TP", "FN"])]
E2ink = g_.groupby(["model", "ink_color_gt"]).match.agg(n="size", recall=lambda m: (m == "TP").mean()).reset_index()
E2ink_w = E2ink.pivot(index="model", columns="ink_color_gt", values="recall").reindex(names)
E2ink_w.columns = [f"{c} (n={int(E2ink[E2ink.ink_color_gt == c].n.iloc[0])})" for c in E2ink_w.columns]
print("\nrecall แยกสีหมึก\n" + E2ink_w.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(E2ink_w, "E2_recall_by_ink", "Recall by ink colour (n = GT notes)")

print('===== # 10) E3', flush=True)
# 10) E3: Original vs CLAHE vs Gamma (สเปก: ค่าเริ่มต้นไม่ปรับแสง) ใช้โมเดล YOLO ทุกตัว
e3_models = [n for n in names if ADAPTERS[n].kind == "yolo"]
for n in e3_models:
    for v in E3_VARIANTS:
        if v == "original":
            continue
        print(f"E3 {n} / {v}")
        ir, nr, raw, _ = evaluate_model(n, ADAPTERS[n], variant=v, save_logs=False)
        IMG_ROWS += ir; NOTE_ROWS += nr; RAW[f"{n}|{v}"] = raw
IMG = pd.DataFrame(IMG_ROWS); NOTES = pd.DataFrame(NOTE_ROWS)
IMG.to_csv(RUN_DIR / "image_results.csv", index=False); NOTES.to_csv(RUN_DIR / "note_results.csv", index=False)

rows = []
for n in e3_models:
    for v in E3_VARIANTS:
        rm = {n: RAW[n] if v == "original" else RAW[f"{n}|{v}"]}
        s = summarize(IMG, NOTES, rm, [n], variant=v)
        d = IMG[(IMG.model == n) & (IMG.variant == v)]
        for c in ["ทั้งหมด"] + conds:
            dc = d if c == "ทั้งหมด" else d[d.condition == c]
            tp, fp, fn = dc.tp.sum(), dc.fp.sum(), dc.fn.sum()
            P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
            rows.append({"model": n, "variant": v, "condition": c, "F1": 2 * P * R / max(P + R, 1e-9),
                         "mask mAP50-95": s.loc[n, "mask mAP50-95"] if c == "ทั้งหมด" else np.nan,
                         "added preprocess ms": dc.e3_preprocess_ms.mean()})
E3 = pd.DataFrame(rows)
E3w = E3.pivot_table(index=["model", "variant"], columns="condition", values="F1").reindex(columns=["ทั้งหมด"] + conds)
E3w["mask mAP50-95"] = E3[E3.condition == "ทั้งหมด"].set_index(["model", "variant"])["mask mAP50-95"]
E3w["added ms"] = E3[E3.condition == "ทั้งหมด"].set_index(["model", "variant"])["added preprocess ms"]
print(E3w.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(E3w, "E3_preprocessing", "E3: preprocessing ablation (F1 by condition)")

print('===== # 11) E4 geometry', flush=True)
# 11) E4 geometry: ความแม่นของ 4 มุม / มุมเอียง และ crop 3 วิธี (warpPerspective vs bbox crop vs warpAffine)
tp = NOTES[(NOTES.variant == "original") & (NOTES.match == "TP")]
rows, crows = {}, []
for n in names:
    t = tp[tp.model == n]
    if t.empty:
        continue
    allp = NOTES[(NOTES.variant == "original") & (NOTES.model == n) & NOTES.match.isin(["TP", "FP"])]
    rows[n] = {"TP notes": len(t), "corner err mean px": t.corner_err_px.mean(), "corner err median px": t.corner_err_px.median(),
               "corner err P95 px": t.corner_err_px.quantile(0.95), "corner err % diag": t.corner_err_norm.mean() * 100,
               "angle MAE deg": t.angle_err_deg.mean(),
               "approxPolyDP %": (t.corners_method == "approxPolyDP").mean() * 100,
               "minAreaRect %": (t.corners_method == "minAreaRect").mean() * 100,
               "passed %": (allp.quality_status == "passed").mean() * 100,
               "warning %": (allp.quality_status == "warning").mean() * 100,
               "failed %": (allp.quality_status == "failed").mean() * 100}
    for meth in ["perspective", "bbox", "affine"]:
        if f"{meth}_coverage" in t and t[f"{meth}_coverage"].notna().any():
            crows.append({"model": n, "crop method": {"perspective": "warpPerspective (4 corners)", "bbox": "bbox crop",
                                                       "affine": "warpAffine (minAreaRect)"}[meth],
                          "coverage": t[f"{meth}_coverage"].mean(), "background leakage": t[f"{meth}_leakage"].mean(),
                          "corner err px": t["corner_err_px"].mean() if meth == "perspective" else t.get(f"{meth}_corner_err_px", pd.Series(dtype=float)).mean()})
E4 = pd.DataFrame(rows).T
E4c = pd.DataFrame(crows).set_index(["model", "crop method"])
print(E4.to_string(float_format=lambda v: f"{v:.2f}")); print("\n" + E4c.to_string(float_format=lambda v: f"{v:.3f}"))
save_table(E4, "E4_corners_quality", "E4: corner localisation and crop quality status")
save_table(E4c, "E4_crop_methods", "E4: rectification methods (coverage of the GT note / background leakage)")
reasons = tp.assign(r=tp.quality_reasons.fillna("")).r.str.split("|").explode()
print("\nเหตุผล quality ที่พบ:", reasons[reasons != ""].value_counts().to_dict())

print('===== # 13) Column Assignment', flush=True)
# 13) Column Assignment (สเปก 05): Column Accuracy + confusion matrix
#  A) ขั้นหาช่องล้วน: ใช้ mask GT ของโน้ต + ช่องที่ระบบหาเอง (OCR หัวข้อ + เส้นแบ่ง) -> วัดเฉพาะความผิดของขั้น 05
#  B) end-to-end: โน้ตที่โมเดลทาย (จาก E1) จัดช่องตาม COLUMN_SOURCE เทียบ GT (โน้ตที่หาไม่เจอ = ผิด)
#  GT ช่อง = จาก make_gt.py (col_backlog..col_done ที่ตีใน Roboflow ต่อภาพ หรือ board template); GT unassigned ไม่นับ
import matplotlib.pyplot as plt
COL_LABELS = COLUMNS + ["ambiguous", "unassigned"]
GT_LABELS = COLUMNS + ["ambiguous"]

def gt_label(col, status):
    return col if status == "assigned" else status

def col_metrics(df, gt="gt", pred="pred"):
    d = df[df[gt].isin(GT_LABELS)]
    r = {"notes": len(d), "Column Accuracy": (d[gt] == d[pred]).mean() if len(d) else np.nan,
         "ambiguous %": (d[pred] == "ambiguous").mean() * 100, "unassigned %": (d[pred] == "unassigned").mean() * 100}
    for c in COLUMNS:                                    # ความแม่นรายช่อง (recall ของแต่ละช่อง)
        dc = d[d[gt] == c]
        r[f"acc {c}"] = (dc[pred] == c).mean() if len(dc) else np.nan
    return r

def plot_cm(df, title, fname, gt="gt", pred="pred"):
    d = df[df[gt].isin(GT_LABELS)]
    cm = pd.crosstab(pd.Categorical(d[gt], GT_LABELS), pd.Categorical(d[pred], COL_LABELS), dropna=False)
    cm.index.name, cm.columns.name = "GT", "predicted"
    fig, ax = plt.subplots(figsize=(6.4, 4.4)); ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(COL_LABELS))); ax.set_xticklabels(COL_LABELS, rotation=30, ha="right")
    ax.set_yticks(range(len(GT_LABELS))); ax.set_yticklabels(GT_LABELS)
    for (a, b), v in np.ndenumerate(cm.values):
        ax.text(b, a, int(v), ha="center", va="center", fontsize=8, color="white" if v > cm.values.max() / 2 else "black")
    acc = (d[gt] == d[pred]).mean() if len(d) else float("nan")
    ax.set_xlabel("predicted column"); ax.set_ylabel("GT column"); ax.set_title(f"{title}\nColumn Accuracy = {acc:.3f} (n={len(d)})", fontsize=10)
    fig.tight_layout(); fig.savefig(RUN_DIR / "figures" / fname); plt.show()
    cm.to_csv(RUN_DIR / "tables" / fname.replace(".png", ".csv"))
    return cm

# ---------- A) ขั้นหาช่องล้วน (mask GT) ----------
(RUN_DIR / "figures" / "columns").mkdir(exist_ok=True)
A_rows, A_img = [], []
for k, i in enumerate(IDS):
    g = GT[i]; rgb = load_rgb(g["path"])
    t0 = time.perf_counter()
    det = CA.detect_columns(rgb, [n["polygon"] for n in g["notes"]])
    ms = (time.perf_counter() - t0) * 1e3
    cp = {c: spoly(v) for c, v in det["polygons"].items()} if det["polygons"] else None
    labs = []
    for n in g["notes"]:
        col, st = assign_column(spoly(n["polygon"]), cp)
        labs.append(col or st)
        A_rows.append({"image_id": i, "condition": g["condition"] or "-", "instance_id": n["instance_id"],
                       "gt": gt_label(n["gt_column"], n["gt_column_status"]), "pred": col or st})
    A_img.append({"image_id": i, "condition": g["condition"] or "-", **col_det_row(det, g), "ms": ms,
                  "headers": "|".join(f"{h}:{v['text']}" for h, v in det["headers"].items())})
    if k < 12:                                            # ภาพตรวจด้วยตา 12 ภาพแรก
        cv2.imwrite(str(RUN_DIR / "figures" / "columns" / f"{i}.jpg"),
                    CA.draw_columns(rgb, det, [n["polygon"] for n in g["notes"]], labs))
A = pd.DataFrame(A_rows); AI = pd.DataFrame(A_img)
if len(A) and not A["gt"].isin(GT_LABELS).any():
    print("!! GT ไม่มีช่องของโน้ตเลย (gt_column_status = unassigned ทุกใบ) ตาราง Column Accuracy จะว่าง (NaN)\n"
          "   -> รัน make_gt.py เวอร์ชันล่าสุด (หาช่องด้วย EasyOCR ให้เอง) แล้ว zip ชุดทดสอบใหม่")
A.to_csv(RUN_DIR / "column_step05_notes.csv", index=False); AI.to_csv(RUN_DIR / "column_step05_images.csv", index=False)

det_tab = pd.DataFrame([{
    "images": len(AI), "status ok %": (AI.column_det_status == "ok").mean() * 100,
    "status failed %": (AI.column_det_status == "failed").mean() * 100,
    "headers found (of 5)": AI.n_headers.mean(), "divider fallback / image": AI.n_fallback.mean(),
    "divider error (% width)": AI.divider_err_norm.mean() * 100, "time ms": AI.ms.mean(),
    **col_metrics(A)}], index=["step 05 (GT masks)"])
print("A) ขั้นหาช่องล้วน (mask GT):"); print(det_tab.T.round(3).to_string())
save_table(det_tab.T, "column_step05", "Column assignment step only (ground-truth note masks, detected columns)")
plot_cm(A, "Step 05 only (GT masks + detected columns)", "column_confusion_step05.png")
byc = pd.DataFrame({c: col_metrics(A[A.condition == c]) for c in sorted(A.condition.unique())}).T[["notes", "Column Accuracy", "ambiguous %", "unassigned %"]]
print("\nแยกสภาพถ่าย:"); print(byc.round(3).to_string()); save_table(byc, "column_step05_by_condition")

# ---------- B) end-to-end (mask จากโมเดลใน E1) ----------
N0 = NOTES[(NOTES.variant == "original")].copy()
N0 = N0[N0.match.isin(["TP", "FN"]) & N0.gt_column_status.notna()]
N0["gt"] = [gt_label(c, s) for c, s in zip(N0.gt_column, N0.gt_column_status)]
N0["pred"] = np.where(N0.match == "TP", N0.predicted_column.fillna(N0.column_assignment_status), "missed")
rows = {}
for n in names:
    d = N0[N0.model == n]
    tpd = d[d.match == "TP"]
    m = col_metrics(tpd)
    dd = d[d["gt"].isin(GT_LABELS)]
    rows[n] = {"source": COLUMN_SOURCE, "GT notes": len(dd), "matched (TP)": m["notes"],
               "Column Accuracy (TP)": m["Column Accuracy"],
               "Column Accuracy E2E": (dd["gt"] == dd["pred"]).mean() if len(dd) else np.nan,
               "ambiguous %": m["ambiguous %"], "unassigned %": m["unassigned %"],
               **{k: v for k, v in m.items() if k.startswith("acc ")}}
    im = IMG[(IMG.model == n) & (IMG.variant == "original") & (IMG.status == "ok")]
    if COLUMN_SOURCE == "detected" and len(im):
        rows[n].update({"divider error (% width)": im.divider_err_norm.mean() * 100,
                        "column ms": im.column_assignment_ms.mean()})
COLB = pd.DataFrame(rows).T
print("\nB) end-to-end:"); print(COLB.to_string())
save_table(COLB, "column_end_to_end", f"Column assignment end-to-end (columns: {COLUMN_SOURCE})")
best_mask = E1[E1.output == "mask"]["F1 (micro)"].astype(float).idxmax()
plot_cm(N0[(N0.model == best_mask) & (N0.match == "TP")], f"End-to-end: {best_mask} masks + {COLUMN_SOURCE} columns",
        "column_confusion_e2e.png")
print("\nภาพตรวจด้วยตา:", RUN_DIR / "figures" / "columns")