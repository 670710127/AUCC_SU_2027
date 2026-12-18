# -*- coding: utf-8 -*-
"""
aucc_seg.py  —  ขั้น "Segmentation" ของ AUCC (สเปก Track 1: ขั้น 03–07)  สำหรับส่งต่อให้ OCR

ภาพบอร์ด kanban -> YOLO11m-seg (best.pt) หรือ Mask R-CNN (best.pth) หาโน้ต -> หาช่อง Backlog/Todo/Doing/Review/Done (column_assign.py)
-> ตีกรอบ -> ตัดโน้ตแต่ละใบให้ตั้งตรง (rectified crop) -> JSON ตำแหน่งโน้ต ให้สคริปต์ OCR อ่านต่อ

ใช้จากสคริปต์ OCR (import):
    from aucc_seg import NoteSegmenter
    seg = NoteSegmenter()                       # หา best.pt เอง (ดู find_weights) หรือ NoteSegmenter("path/best.pt")
                                                # Mask R-CNN: NoteSegmenter("path/best.pth") (เลือกชนิดโมเดลจากนามสกุลไฟล์)
    res = seg.detect("board.jpg")               # dict (ไม่เขียนไฟล์) ; res["notes"][i]["crop"] = ภาพ RGB numpy
    for n in res["notes"]:
        text = my_ocr(n["crop"])                # ส่ง crop ให้ OCR
        print(n["instance_id"], n["column"], n["bbox_xyxy"], text)

    res = seg.run("board.jpg", out_dir="seg_out")   # detect + บันทึก JSON / crops / ภาพตีกรอบ

ใช้จาก command line:
    python aucc_seg.py --images ภาพ.jpg|โฟลเดอร์ [--weights best.pt|best.pth] [--out seg_out] [--no-columns]

ผลลัพธ์ต่อภาพ (โฟลเดอร์ <out>/<ชื่อภาพ>/):
    result.json        ตำแหน่งโน้ตทุกใบ + ช่อง + path ของ crop  (โครงสร้างดู README.md)
    annotated.jpg      ภาพตีกรอบ ไว้ตรวจด้วยตา
    crops/NOTE_001.png โน้ตแต่ละใบ ตัดตั้งตรงแล้ว (RGB PNG) ให้ OCR อ่าน
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import column_assign as CA                                   # noqa: E402  (อยู่โฟลเดอร์เดียวกัน)
import board_rectify as BR                                   # noqa: E402  (rectify ทั้งบอร์ด ใช้เมื่อ rectify_board=True)

# ============================== ค่าตั้งต้น (แก้ได้) ==============================
# ที่ค้นหา best.pt ตามลำดับ ถ้าไม่ได้ระบุ --weights หรือ env AUCC_WEIGHTS
WEIGHT_CANDIDATES = [
    str(HERE / "weights" / "best.pt"),                                       # วางไฟล์ไว้ข้างสคริปต์ (แนะนำ)
    str(HERE / "best.pt"),
    str(HERE / "weights" / "best.pth"),                                      # Mask R-CNN (จาก train_maskrcnn_colab.ipynb)
    "G:/My Drive/AUCC/train_runs/weights/yolo11m-seg*/best.pt",              # Google Drive for desktop (Windows)
    "G:/ไดรฟ์ของฉัน/AUCC/train_runs/weights/yolo11m-seg*/best.pt",           # Google Drive ตั้งภาษาไทย
    "/content/drive/MyDrive/AUCC/train_runs/weights/yolo11m-seg*/best.pt",   # Google Colab
    "G:/My Drive/AUCC/train_runs/weights/*/best.pt",
    "/content/drive/MyDrive/AUCC/train_runs/weights/*/best.pt",
]
CONF = 0.25          # ความมั่นใจขั้นต่ำของโน้ต YOLO (ต่ำ = เจอมากขึ้นแต่อาจหลอก, สูง = แม่นขึ้นแต่อาจหลุด)
CONF_MASKRCNN = 0.9268  # ความมั่นใจขั้นต่ำของ Mask R-CNN (ถ้ามี model_config.json ข้าง best.pth จะใช้ค่า "conf" ในไฟล์)
                        # 18 ธ.ค. 2026: เลือกจาก validation ภาพจริง 11 ภาพ (paper/results/val_threshold/threshold.json)
                        # การ์ดผีสูงสุด 0.873, โน้ตจริงต่ำสุด 0.981 -> จุดกึ่งกลาง 0.9268 (เดิม 0.50)
IMGSZ = 640          # YOLO: ต้องเท่ากับตอนเทรน (Mask R-CNN ใช้ min_size/max_size จาก model_config.json)
MAX_DET = 100
DEVICE = None        # None = เลือกเอง (GPU ถ้ามี), "cpu", 0
CROP_PAD = 0.0       # ขยายกรอบ crop ออกนอกขอบโน้ต (สัดส่วนของด้าน) เผื่อตัวอักษรชิดขอบ เช่น 0.03

# quality check (เหมือนใน evaluate_E1_E4_colab.ipynb)
Q_MIN_AREA = 0.0008
Q_MIN_SIDE = 32
Q_MAX_ASPECT = 2.0
Q_ANGLE_RANGE = (60, 120)
Q_BLUR_MIN = 30.0
Q_DUP_IOU = 0.8

COLUMNS = CA.COLUMNS
PALETTE = [(60, 60, 230), (0, 160, 255), (0, 190, 190), (200, 120, 0), (170, 0, 170)]   # BGR ต่อช่อง
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ==================================================================================


def find_weights(weights=None):
    """หา path ของ best.pt: อาร์กิวเมนต์ -> env AUCC_WEIGHTS -> WEIGHT_CANDIDATES (ใช้ไฟล์ใหม่สุดที่เจอ)"""
    for w in (weights, os.environ.get("AUCC_WEIGHTS")):
        if w:
            if Path(w).is_file():
                return str(Path(w))
            raise FileNotFoundError(f"ไม่พบไฟล์ weight: {w}")
    for pat in WEIGHT_CANDIDATES:
        hits = [h for h in glob.glob(pat) if Path(h).is_file()]
        if hits:
            return max(hits, key=os.path.getmtime)
    raise FileNotFoundError(
        "ไม่พบ best.pt — คัดลอกไฟล์มาไว้ที่ " + str(HERE / "weights" / "best.pt") +
        " หรือระบุ --weights <path> หรือตั้ง env AUCC_WEIGHTS")


class MaskRCNNModel:
    """Mask R-CNN (torchvision maskrcnn_resnet50_fpn_v2, 2 คลาส) จาก best.pth ของ train_maskrcnn_colab.ipynb
    ขนาดภาพเข้าโมเดลอ่านจาก model_config.json ข้างไฟล์ weights (ไม่มี = 640/1024 เท่ากับตอนเทรน E1)"""

    def __init__(self, weights, device=None):
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
        self.torch = torch
        cfg_path = Path(weights).with_name("model_config.json")
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        m = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                     min_size=self.cfg.get("min_size", 640), max_size=self.cfg.get("max_size", 1024),
                                     box_score_thresh=0.05, box_detections_per_img=MAX_DET)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
        m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 2)
        sd = torch.load(str(weights), map_location="cpu")
        if isinstance(sd, dict) and "model" in sd and "state" in sd:      # ส่ง last.pth มา: ใช้ส่วน model
            sd = sd["model"]
        m.load_state_dict(sd)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(device).isdigit():
            device = f"cuda:{device}"
        self.device = device
        self.m = m.to(device).eval()

    def predict(self, rgb, conf):
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255).to(self.device)
        with torch.no_grad():
            o = self.m([x])[0]
        keep = o["scores"] >= conf
        boxes = o["boxes"][keep].cpu().numpy()
        scores = o["scores"][keep].cpu().numpy()
        masks = (o["masks"][keep][:, 0] > 0.5).cpu().numpy()
        inst = []
        for b, s, mk in zip(boxes, scores, masks):
            cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cs, key=cv2.contourArea) if cs else None
            poly = c.reshape(-1, 2).astype(float) if c is not None and len(c) >= 3 and cv2.contourArea(c) >= 4 else None
            inst.append({"bbox": [float(v) for v in b], "score": float(s), "polygon": poly})
        return inst


def load_rgb(img):
    """path / numpy RGB -> numpy RGB (รองรับชื่อไฟล์ภาษาไทยบน Windows)"""
    if isinstance(img, np.ndarray):
        return img
    data = np.fromfile(str(img), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"เปิดภาพไม่ได้: {img}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def imwrite(path, bgr):
    """cv2.imwrite ที่รองรับ path ภาษาไทย"""
    ok, buf = cv2.imencode(Path(path).suffix or ".png", bgr)
    if ok:
        buf.tofile(str(path))
    return ok


# ------------------------------ เรขาคณิต (ขั้น 04–06) ------------------------------
def order_corners(pts):
    pts = np.asarray(pts, np.float64).reshape(4, 2)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)


def corners_from_polygon(poly):
    """approxPolyDP บน convex hull -> 4 มุม (TL, TR, BR, BL); ไม่ได้ -> minAreaRect"""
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


def rectify(rgb, corners, pad=CROP_PAD):
    """warpPerspective -> โน้ตตั้งตรง (RGB)"""
    corners = np.asarray(corners, np.float64)
    if pad:
        c = corners.mean(0)
        corners = c + (corners - c) * (1 + 2 * pad)
    tl, tr, br, bl = corners
    w = max(int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))), 1)
    h = max(int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))), 1)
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
    fail, warn = [], []
    if cv2.contourArea(corners.astype(np.float32)) < Q_MIN_AREA * W * H:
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


# ------------------------------------ ตัวหลัก ------------------------------------
class NoteSegmenter:
    """โหลด weight ครั้งเดียว แล้วเรียก detect()/run() กี่ภาพก็ได้"""

    def __init__(self, weights=None, conf=None, imgsz=IMGSZ, device=DEVICE, columns=True, crop_pad=CROP_PAD,
                 rectify_board=False):
        """weights: .pt/.onnx = YOLO-seg, .pth = Mask R-CNN | conf=None = ค่าเริ่มต้นของชนิดโมเดล
        rectify_board=True: แก้ภาพทั้งบอร์ดให้หน้าตรงด้วย homography ก่อน (board_rectify.py)
                            พิกัดทุกอย่างใน result จะเป็นพิกัดของภาพที่แก้แล้ว (แปลงกลับด้วย board_rectify.H_inv)"""
        self.weights = find_weights(weights)
        if Path(self.weights).suffix.lower() == ".pth":
            self.backend = "maskrcnn"
            self.model = MaskRCNNModel(self.weights, device)
            conf = conf if conf is not None else self.model.cfg.get("conf", CONF_MASKRCNN)
        else:
            from ultralytics import YOLO
            self.backend = "yolo"
            self.model = YOLO(self.weights, task="segment")
            conf = conf if conf is not None else CONF
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.columns, self.crop_pad = columns, crop_pad
        self.rectify_board = rectify_board

    # ---- ขั้น 03: segmentation ----
    def predict(self, rgb):
        if self.backend == "maskrcnn":
            return sorted(self.model.predict(rgb, self.conf), key=lambda d: -d["score"])
        r = self.model.predict(rgb[..., ::-1].copy(), imgsz=self.imgsz, conf=self.conf, device=self.device,
                               retina_masks=True, max_det=MAX_DET, verbose=False)[0]
        polys = r.masks.xy if r.masks is not None else [None] * len(r.boxes)
        inst = []
        for b, s, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), polys):
            inst.append({"bbox": [float(v) for v in b], "score": float(s),
                         "polygon": np.asarray(p, float) if p is not None and len(p) >= 3 else None})
        return sorted(inst, key=lambda d: -d["score"])

    # ---- ขั้น 03–07 ทั้งหมด (ไม่เขียนไฟล์) ----
    def detect(self, image, with_crops=True, board_corners=None):
        """image = path หรือ numpy RGB -> dict ผล (notes[i]["crop"] เป็น numpy RGB ถ้า with_crops)
        board_corners = 4 มุมบอร์ดที่ label เอง (เช่นจาก COCO ของ Roboflow) ใช้เมื่อ rectify_board=True"""
        t0 = time.perf_counter()
        rgb = load_rgb(image)
        board_info = None
        if self.rectify_board:                       # ขั้น 02: rectify ทั้งบอร์ด (homography) ก่อนหาโน้ต
            rgb, board_info = BR.rectify_board(rgb, corners=board_corners)
        t_rect = time.perf_counter()
        H, W = rgb.shape[:2]
        inst = self.predict(rgb)
        t_seg = time.perf_counter()

        # ขั้น 05: หาช่อง (OCR หัวข้อ + เส้นแบ่ง)
        col_det, col_polys = None, None
        if self.columns:
            note_polys = [d["polygon"] if d["polygon"] is not None else _box_poly(d["bbox"]) for d in inst]
            col_det = CA.detect_columns(rgb, note_polys)
            if col_det["polygons"]:
                col_polys = {k: CA.spoly(v) for k, v in col_det["polygons"].items()}
        t_col = time.perf_counter()

        notes, kept = [], []
        for d in inst:
            x1, y1, x2, y2 = d["bbox"]
            if d["polygon"] is not None:
                corners, method = corners_from_polygon(d["polygon"])
                poly = d["polygon"]
            else:
                poly = _box_poly(d["bbox"])
                corners, method = order_corners(poly), "bbox"
            corners[:, 0] = corners[:, 0].clip(0, W - 1)
            corners[:, 1] = corners[:, 1].clip(0, H - 1)
            region = CA.spoly(poly)
            crop = rectify(rgb, corners, self.crop_pad)
            fail, warn = quality(crop, corners, W, H)
            for r_ in kept:
                u = region.union(r_).area
                if u > 0 and region.intersection(r_).area / u >= Q_DUP_IOU:
                    fail.append("duplicate")
                    break
            if not fail:
                kept.append(region)
            col, col_status = CA.assign_column(region, col_polys) if col_polys else (None, "unassigned")
            cx, cy = region.centroid.x, region.centroid.y
            notes.append({
                "instance_id": None,                       # ใส่หลังเรียงลำดับการอ่าน
                "confidence": round(d["score"], 4),
                "bbox_xyxy": [round(v, 1) for v in (x1, y1, x2, y2)],
                "polygon": _simplify(poly),
                "corners": corners.round(1).tolist(),
                "corners_method": method,
                "center": [round(cx, 1), round(cy, 1)],
                "rotation_deg": round(math.degrees(math.atan2(corners[1][1] - corners[0][1],
                                                              corners[1][0] - corners[0][0])), 2),
                "column": col,
                "column_id": None if col is None else COLUMNS.index(col),
                "column_assignment_status": col_status,
                "quality_status": "failed" if fail else ("warning" if warn else "passed"),
                "quality_reasons": fail + warn,
                "crop_size": [int(crop.shape[1]), int(crop.shape[0])],
                "crop": crop if with_crops else None,
            })

        # ลำดับการอ่าน: ช่องซ้าย -> ขวา (ไม่มีช่องไว้ท้าย), ในช่องเดียวกันบน -> ล่าง
        notes.sort(key=lambda n: (n["column_id"] if n["column_id"] is not None else 99,
                                  round(n["center"][1] / (0.05 * H)), n["center"][0]))
        for i, n in enumerate(notes, 1):
            n["instance_id"] = f"NOTE_{i:03d}"
        t_end = time.perf_counter()

        return {
            "image": str(image) if not isinstance(image, np.ndarray) else None,
            "width": W, "height": H,
            "weights": self.weights,
            "model": self.backend,
            "board_rectify": board_info,             # None = ไม่ได้ rectify ; มี H/H_inv = พิกัดในผลเป็นของภาพที่แก้แล้ว
            "columns": {
                "names": COLUMNS,
                "status": col_det["status"] if col_det else "skipped",
                "polygons": col_det["polygons"] if col_det else None,
                "headers_found": list(col_det["headers"]) if col_det else [],
            },
            "n_notes": len(notes),
            "n_usable": sum(n["quality_status"] != "failed" for n in notes),
            "time_ms": {"board_rectify": round((t_rect - t0) * 1e3, 1), "segmentation": round((t_seg - t_rect) * 1e3, 1), "columns": round((t_col - t_seg) * 1e3, 1),
                        "crop_quality": round((t_end - t_col) * 1e3, 1), "total": round((t_end - t0) * 1e3, 1)},
            "notes": notes,
            "_rgb": rgb,
        }

    # ---- detect + บันทึกไฟล์ ----
    def run(self, image, out_dir="seg_out", save_crops=True, save_annotated=True, board_corners=None, ocr=None):
        """detect + บันทึกไฟล์ ; ocr = TyphoonOCR (final/ocr/typhoon_ocr.py) -> อ่านข้อความทุกใบต่อทันที
        แล้วเพิ่ม n["text"] ใน result.json + เขียน cards.json"""
        res = self.detect(image, with_crops=True, board_corners=board_corners)
        if ocr is not None:
            _ocr_mod().ocr_notes(res, ocr, workers=getattr(ocr, "workers", 1))
        name = Path(image).stem if not isinstance(image, np.ndarray) else "image"
        od = Path(out_dir) / name
        (od / "crops").mkdir(parents=True, exist_ok=True)
        for n in res["notes"]:
            if save_crops:
                p = od / "crops" / f"{n['instance_id']}.png"
                imwrite(p, cv2.cvtColor(n["crop"], cv2.COLOR_RGB2BGR))
                n["crop_path"] = str(p.relative_to(od)).replace("\\", "/")
            else:
                n["crop_path"] = None
        if save_annotated:
            imwrite(od / "annotated.jpg", draw(res))
            res["annotated_path"] = "annotated.jpg"
        save_json(res, od / "result.json")
        if ocr is not None:
            (od / "cards.json").write_text(json.dumps(to_cards(res), ensure_ascii=False, indent=1), encoding="utf-8")
        res["out_dir"] = str(od)
        return res


def _ocr_mod():
    """import final/ocr/typhoon_ocr.py (โฟลเดอร์ข้าง ๆ seg)"""
    p = str(HERE.parent / "ocr")
    if p not in sys.path:
        sys.path.insert(0, p)
    import typhoon_ocr
    return typhoon_ocr


def to_cards(res):
    """ผล seg + OCR -> รายการการ์ดแบบย่อ (ร่าง card-list: ยังไม่มีสีกระดาษ / schema ยังไม่ final)"""
    cards = []
    for n in res["notes"]:
        if n.get("quality_status") == "failed":
            continue
        cards.append({"id": n["instance_id"], "column": n.get("column"), "column_id": n.get("column_id"),
                      "column_status": n.get("column_assignment_status"), "text": n.get("text"),
                      "confidence": n.get("confidence"), "bbox_xyxy": n.get("bbox_xyxy"),
                      "quality": n.get("quality_status"), "crop_path": n.get("crop_path")})
    return {"image": res.get("image"), "columns": res.get("columns", {}).get("names"),
            "ocr": {k: v for k, v in (res.get("ocr") or {}).items() if k in ("engine", "model", "mode", "backend")},
            "n_cards": len(cards), "cards": cards}


def _simplify(poly, eps=1.0):
    """ลดจำนวนจุดของ polygon (คลาดไม่เกิน eps px) ให้ JSON เล็กลง"""
    a = cv2.approxPolyDP(np.asarray(poly, np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    return np.round(a.astype(float), 1).tolist() if len(a) >= 3 else np.round(np.asarray(poly, float), 1).tolist()


def _box_poly(b):
    x1, y1, x2, y2 = b
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)


def to_json(res):
    """ตัด numpy (crop, ภาพ) ออก -> dict ที่ json.dump ได้"""
    out = {k: v for k, v in res.items() if not k.startswith("_")}
    out["notes"] = [{k: v for k, v in n.items() if k != "crop"} for n in res["notes"]]
    return out


def save_json(res, path):
    Path(path).write_text(json.dumps(to_json(res), ensure_ascii=False, indent=1), encoding="utf-8")


def load_result(json_path, load_crops=False):
    """อ่าน result.json กลับมา (สำหรับ OCR ที่รันแยกทีหลัง); load_crops=True -> n["crop"] = numpy RGB"""
    jp = Path(json_path)
    res = json.loads(jp.read_text(encoding="utf-8"))
    if load_crops:
        for n in res["notes"]:
            n["crop"] = load_rgb(jp.parent / n["crop_path"]) if n.get("crop_path") else None
    return res


def draw(res):
    """ภาพตีกรอบ: ขอบช่อง, กรอบโน้ต (สีตามช่อง, เทา = ไม่มีช่อง, แดงเข้ม = failed), ป้าย ID/ช่อง/ความมั่นใจ"""
    im = cv2.cvtColor(res["_rgb"], cv2.COLOR_RGB2BGR).copy()
    H, W = im.shape[:2]
    th = max(2, int(round(max(H, W) / 700)))
    fs = max(0.45, max(H, W) / 2600)
    polys = res["columns"]["polygons"] or {}
    for i, n in enumerate(COLUMNS):
        if n in polys:
            p = np.asarray(polys[n], np.int32)
            cv2.polylines(im, [p], True, PALETTE[i], th)
            _label(im, n, (int(p[3][0]) + 8, int(p[3][1]) - 10), PALETTE[i], fs * 1.2, th)   # ชื่อช่องมุมล่างซ้าย
    for n in res["notes"]:
        col = PALETTE[n["column_id"]] if n["column_id"] is not None else (128, 128, 128)
        if n["quality_status"] == "failed":
            col = (0, 0, 140)
        cv2.polylines(im, [np.asarray(n["polygon"], np.int32)], True, col, th)
        x1, y1, x2, y2 = map(int, n["bbox_xyxy"])
        cv2.rectangle(im, (x1, y1), (x2, y2), col, max(1, th // 2))
        tag = n["column"] or n["column_assignment_status"]
        _label(im, f"{n['instance_id'][-3:]} {tag} {n['confidence']:.2f}", (x1, max(y1 - 4, 12)), col, fs, th)
    _label(im, f"notes {res['n_notes']}  columns: {res['columns']['status']}", (10, int(30 * fs * 1.3)),
           (0, 0, 0), fs * 1.3, th)
    return im


def _label(im, text, org, color, fs, th):
    (tw, tht), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    x, y = org
    cv2.rectangle(im, (x - 2, y - tht - 4), (x + tw + 2, y + bl), (255, 255, 255), -1)
    cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)


def segment_image(image, weights=None, out_dir=None, **kw):
    """เรียกครั้งเดียวจบ (โหลดโมเดลทุกครั้ง — ถ้าหลายภาพให้ใช้ NoteSegmenter แทน)"""
    seg = NoteSegmenter(weights, **kw)
    return seg.run(image, out_dir) if out_dir else seg.detect(image)


def main(argv=None):
    ap = argparse.ArgumentParser(description="AUCC: หาโน้ต + ช่อง kanban + ตัด crop ส่งให้ OCR")
    ap.add_argument("--images", required=True, help="ไฟล์ภาพ หรือโฟลเดอร์ภาพ")
    ap.add_argument("--weights", default=None, help="path ของ best.pt (YOLO) หรือ best.pth (Mask R-CNN) (ไม่ใส่ = ค้นหาเอง)")
    ap.add_argument("--out", default=str(HERE / "seg_out"), help="โฟลเดอร์ผล")
    ap.add_argument("--conf", type=float, default=None, help=f"ไม่ใส่ = YOLO {CONF} / Mask R-CNN {CONF_MASKRCNN}")
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--device", default=DEVICE, help="cpu หรือ 0 (GPU)")
    ap.add_argument("--pad", type=float, default=CROP_PAD, help="ขยาย crop ออก เช่น 0.03")
    ap.add_argument("--no-columns", action="store_true", help="ไม่หาช่อง (เร็วขึ้น ไม่ต้องใช้ EasyOCR)")
    ap.add_argument("--rectify-board", action="store_true",
                    help="แก้ภาพทั้งบอร์ดให้หน้าตรง (homography) ก่อนหาโน้ต — สำหรับภาพถ่ายเฉียง")
    ap.add_argument("--board-coco", default=None,
                    help="COCO จาก Roboflow ที่มี class 'board' (polygon 4 มุม) ใช้มุมนี้แทนการหาเอง (คู่กับ --rectify-board)")
    g = ap.add_argument_group("OCR (Typhoon OCR, final/ocr/typhoon_ocr.py) — ส่ง crop ทุกใบให้อ่านข้อความต่อ")
    g.add_argument("--ocr", choices=["server", "transformers"], default=None,
                   help="server = vLLM/llama-server/Ollama ที่เปิดไว้ | transformers = โหลดโมเดลเอง (GPU)")
    g.add_argument("--ocr-url", default="http://localhost:8000/v1", help="base_url ของ server")
    g.add_argument("--ocr-model", default=None,
                   help="server: ชื่อ served model (ค่าเริ่มต้น typhoon-ocr2) | transformers: HF id (typhoon-ai/typhoon-ocr2-2b)")
    g.add_argument("--ocr-mode", choices=["note", "parse"], default="note")
    g.add_argument("--ocr-workers", type=int, default=4, help="จำนวน request พร้อมกัน (server เท่านั้น)")
    g.add_argument("--ocr-min-long", type=int, default=1600, help="ขยาย crop ให้ด้านยาว >= ค่านี้ (GPU 4 GB ใช้ 1024)")
    g.add_argument("--ocr-max-pixels", type=int, default=16777216, help="transformers: เพดานพิกเซล (GPU 4 GB ใช้ 1100000)")
    g.add_argument("--ocr-no-kernels", action="store_true", help="transformers: ไม่ใช้ kernel จาก HF Hub (triton)")
    a = ap.parse_args(argv)

    src = Path(a.images)
    if src.is_dir():
        paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    elif src.is_file():
        paths = [src]
    else:
        sys.exit(f"ไม่พบ: {src}")
    if not paths:
        sys.exit(f"ไม่มีไฟล์ภาพใน {src}")

    seg = NoteSegmenter(a.weights, conf=a.conf, imgsz=a.imgsz, device=a.device,
                        columns=not a.no_columns, crop_pad=a.pad, rectify_board=a.rectify_board)
    print("weights:", seg.weights, f"({seg.backend}, conf {seg.conf})")
    ocr = None
    if a.ocr:
        ocr = _ocr_mod().TyphoonOCR(backend=a.ocr, base_url=a.ocr_url, model=a.ocr_model, mode=a.ocr_mode,
                                    min_long=a.ocr_min_long, max_pixels=a.ocr_max_pixels,
                                    use_kernels=False if a.ocr_no_kernels else None)
        ocr.workers = a.ocr_workers
        if a.ocr == "server":
            try:
                print("OCR server:", a.ocr_url, "models:", ocr.check())
            except Exception as e:                       # noqa: BLE001
                sys.exit(f"ต่อ OCR server ไม่ได้ ({a.ocr_url}): {e}\n -> เปิด server ก่อน (ดู final/ocr/README.md)")
        print("OCR:", ocr.info())
    coco = BR.load_coco_corners(a.board_coco) if a.board_coco else {}
    summary = []
    for p in paths:
        bc = None
        if a.rectify_board and coco:
            bc, _ = BR.coco_corners_for(p, BR.load_rgb(p).shape, coco)
        res = seg.run(p, a.out, board_corners=bc, ocr=ocr)
        cnt = {c: sum(n["column"] == c for n in res["notes"]) for c in COLUMNS}
        print(f"{p.name}: โน้ต {res['n_notes']} ใบ (ใช้ได้ {res['n_usable']})  ช่อง={res['columns']['status']}  "
              + " ".join(f"{c}:{v}" for c, v in cnt.items()) + f"  {res['time_ms']['total']:.0f} ms")
        summary.append({"image": p.name, "result": str(Path(res["out_dir"]) / "result.json"),
                        "n_notes": res["n_notes"], "columns_status": res["columns"]["status"], **cnt})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("เสร็จ -> ", Path(a.out).resolve())


if __name__ == "__main__":
    main()
