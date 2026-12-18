# -*- coding: utf-8 -*-
"""ฟังก์ชันวัดผลระดับการ์ดที่ใช้ร่วมกันใน eval_card_e2e.py และ eval_vlm_board.py

การ์ดอ้างอิง (GT) 1 ใบ = โน้ต 1 ใบใน data/<ชุด>/gt/<image>.json + ข้อความที่ถอดด้วยมือ (transcribe csv)
normalize ข้อความแบบเดียวกับ final/ocr/run_ocr.py: NFC, \\n -> ช่องว่าง, "ํา" -> "ำ", ตัดช่องว่างทั้งหมด, แยกตัวพิมพ์เล็ก/ใหญ่
"""
import csv, json, unicodedata
from pathlib import Path

COLUMNS = ["Backlog", "Todo", "Doing", "Review", "Done"]
BLANK = {"-", "<blank>", "(ว่าง)"}


def norm_text(s):
    s = unicodedata.normalize("NFC", (s or "").replace("\\n", " ").replace("\n", " ")).replace("ํา", "ำ")
    return "".join(s.split())


def levenshtein(a, b):
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(gt, pred):
    g, p = norm_text(gt), norm_text(pred)
    return levenshtein(g, p) / max(len(g), 1)


def norm_col(c):
    if c is None:
        return None
    c = str(c).strip().lower()
    for k in COLUMNS:
        if c == k.lower() or c.replace(" ", "") in (k.lower(), "to-do" if k == "Todo" else k.lower(), "todo" if k == "Todo" else k.lower()):
            return k
    return None


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def load_gt_cards(test_dir, transcribe_csv):
    """-> {image_id: {"path", "condition", "cards": [{instance_id, column, text, bbox, polygon}]}}
    ใช้เฉพาะภาพที่ถอดข้อความครบทุกใบ (ภาพที่ถอดไม่ครบจะวัดระดับการ์ดไม่ได้ จึงข้าม และแจ้งไว้)"""
    test_dir = Path(test_dir)
    tx = {}
    for r in read_csv(transcribe_csv):
        t = (r.get("gt_text") or "").strip()
        if t == "":
            continue
        tx[(r["image_id"], r["instance_id"])] = "" if t in BLANK else t
    out, skipped = {}, []
    for jp in sorted((test_dir / "gt").glob("*.json")):
        g = json.loads(jp.read_text(encoding="utf-8"))
        iid = g["image_id"]
        notes = g["notes"]
        if not any((iid, n["instance_id"]) in tx for n in notes):
            continue
        if not all((iid, n["instance_id"]) in tx for n in notes):
            skipped.append((iid, sum((iid, n["instance_id"]) in tx for n in notes), len(notes)))
            continue
        img = [p for p in (test_dir / "images").glob(iid + ".*")]
        out[iid] = {"path": img[0] if img else None, "condition": g.get("condition"),
                    "cards": [{"instance_id": n["instance_id"], "column": n.get("gt_column"),
                               "text": tx[(iid, n["instance_id"])], "bbox": n["bbox_xyxy"],
                               "polygon": n.get("polygon")} for n in notes]}
    return out, skipped


def box_iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def poly_iou(p, q):
    try:
        from shapely.geometry import Polygon
        P, Q = Polygon(p).buffer(0), Polygon(q).buffer(0)
        u = P.union(Q).area
        return P.intersection(Q).area / u if u > 0 else 0.0
    except Exception:                                  # ไม่มี shapely / polygon เสีย -> ใช้กรอบแทน
        return None


def assign(score, thr):
    """จับคู่หนึ่งต่อหนึ่งแบบ Hungarian บนเมทริกซ์คะแนน (มากดี) เฉพาะคู่ที่ >= thr -> [(i, j)]"""
    if not score or not score[0]:
        return []
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        M = np.asarray(score, float)
        r, c = linear_sum_assignment(-M)
        return [(i, j) for i, j in zip(r, c) if M[i, j] >= thr]
    except ImportError:                                # สำรอง: greedy
        pairs = sorted(((s, i, j) for i, row in enumerate(score) for j, s in enumerate(row) if s >= thr), reverse=True)
        ui, uj, out = set(), set(), []
        for s, i, j in pairs:
            if i not in ui and j not in uj:
                ui.add(i); uj.add(j); out.append((i, j))
        return out


def prf(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def card_levels(rows, n_pred, n_gt, cer_thr):
    """rows = การ์ด GT ที่จับคู่ได้ (มี col_ok, cer) -> ตารางระดับความถูกต้อง 4 ระดับ"""
    lv = {
        "พบการ์ด (ตำแหน่ง/จับคู่)": len(rows),
        "+ คอลัมน์ถูก": sum(r["col_ok"] for r in rows),
        f"+ ข้อความ CER ≤ {cer_thr:g}": sum(r["col_ok"] and r["cer"] <= cer_thr for r in rows),
        "+ ข้อความตรงทุกตัว": sum(r["col_ok"] and r["cer"] == 0 for r in rows),
    }
    out = []
    for k, tp in lv.items():
        p, r, f = prf(tp, n_pred, n_gt)
        out.append({"ระดับ": k, "TP": tp, "pred": n_pred, "GT": n_gt, "precision": round(p, 4), "recall": round(r, 4), "F1": round(f, 4)})
    return out


def md_table(rows):
    if not rows:
        return ""
    keys = list(rows[0])
    s = "| " + " | ".join(keys) + " |\n|" + "|".join("---" for _ in keys) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(r[k]) for k in keys) + " |\n"
    return s
