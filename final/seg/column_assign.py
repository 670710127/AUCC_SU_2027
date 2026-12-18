# -*- coding: utf-8 -*-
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
STRONG_LINE_LEN = 0.80     # เส้นแบ่งจริงลากเกือบเต็มบอร์ด: ความยาวรวม >= ค่านี้ x ความสูงภาพ = "เส้นหลัก" (เลือกก่อนเส้นสั้น)
HEADER_GAP_PAD = 0.005     # เส้นแบ่งต้องอยู่ในช่องว่างระหว่างกรอบหัวข้อสองคำ (หด/ขยายขอบกรอบได้เท่านี้ x กว้างภาพ)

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

    # ขอบซ้าย/ขวาของกรอบหัวข้อ (หัวข้อที่ OCR หาไม่เจอ = ใช้จุดกลางที่ประมาณไว้)
    pad = HEADER_GAP_PAD * W
    hl = {n: (min(p[0] for p in hd[n]["box"]) if n in hd else hx[n]) for n in names}
    hr = {n: (max(p[0] for p in hd[n]["box"]) if n in hd else hx[n]) for n in names}

    def pick(lo, hi, target):
        c = [l for l in lines if lo < _xline(l, y_head) < hi]
        # เส้นสั้น ๆ (ขีดข้างหัวข้อ, เงา/ขอบโน้ต) อาจใกล้จุดกึ่งกลางกว่าเส้นแบ่งจริง -> ใช้เส้นหลักก่อน ไม่มีค่อยใช้เส้นสั้น
        strong = [l for l in c if l["len"] >= STRONG_LINE_LEN * H]
        c = strong or c
        return min(c, key=lambda l: abs(_xline(l, y_head) - target)) if c else None

    def const(x):
        return {"a": 0.0, "b": float(x), "y1": y_top, "y2": float(H), "len": 0.0}

    # ขอบนอกสุด: Backlog ยาวถึงขอบซ้ายภาพ, Done ยาวถึงขอบขวาภาพ (ไม่หยุดที่เส้นใกล้ ๆ ซึ่งมักเป็นขีด/เงาหลอก)
    bounds, src = [const(0.0)], ["edge"]
    for i in range(len(names) - 1):                               # เส้นแบ่งระหว่างหัวข้อ i กับ i+1
        a_, b_ = names[i], names[i + 1]
        lo, hi = hr[a_] - pad, hl[b_] + pad                       # ต้องอยู่ในช่องว่างระหว่างกรอบหัวข้อสองคำ
        if hi <= lo:                                              # กรอบชน/ซ้อนกัน -> ใช้ช่วงระหว่างจุดกลางหัวข้อ
            lo, hi = hx[a_], hx[b_]
        mid = (lo + hi) / 2
        l = pick(lo, hi, mid)
        bounds.append(l or const(mid)); src.append("line" if l else "fallback")
    bounds.append(const(W - 1.0)); src.append("edge")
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
