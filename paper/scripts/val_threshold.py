# -*- coding: utf-8 -*-
"""เลือก confidence threshold ของ Mask R-CNN จากภาพกระดานจริงชุด validation (ไม่ใช่ชุดทดสอบ) โดยไม่ต้องเทรนใหม่

ขั้น 1  detect : รัน Mask R-CNN (weights เดิม) แบบคะแนนต่ำ (>= 0.30) บนภาพ validation
                 -> review/<ภาพ>.jpg  (กรอบมีเลข id + คะแนน)  และ  detections.csv (คอลัมน์ ghost ว่างไว้)
ขั้น 2  (คน)  : เปิดภาพใน review/ ดูว่ากรอบไหนไม่ใช่กระดาษโน้ต แล้วใส่ x ในคอลัมน์ ghost ของแถวนั้นใน detections.csv
                 กรอบที่ไม่ได้ใส่ = โน้ตจริง (ส่วนใหญ่เป็นโน้ตจริง จึงพิมพ์แค่ใบที่ผิด)
                 ถ้ามีโน้ตจริงที่ไม่มีกรอบเลย ใส่จำนวนในไฟล์ missed.csv (สร้างให้แล้ว คอลัมน์ missed_notes)
ขั้น 3  pick   : เลือก threshold ที่ F1 บน validation สูงสุด (ถ้าเท่ากันหลายค่า เลือกจุดกึ่งกลางของช่วงที่กว้างที่สุด)
                 -> threshold.json  แล้วใช้กับ rescore_threshold.py

ใช้ (จากโฟลเดอร์ AUCC):
  python paper/scripts/val_threshold.py detect --images data/val_real/images
  python paper/scripts/val_threshold.py pick
"""
import argparse, csv, json, sys, time
from pathlib import Path

AUCC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AUCC / "final/seg"))
OUT = AUCC / "paper/results/val_threshold"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def detect(a):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import aucc_seg as S
    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXT)
    assert imgs, f"ไม่พบภาพใน {a.images}"
    test_ids = {p.stem for p in (AUCC / "data/test_real/images").iterdir()}
    clash = [p.name for p in imgs if p.stem in test_ids]
    assert not clash, f"ภาพเหล่านี้ชื่อซ้ำกับชุดทดสอบ ห้ามใช้เป็น validation: {clash}"
    md5_test = {S_md5(p) for p in (AUCC / "data/test_real/images").iterdir()}
    dup = [p.name for p in imgs if S_md5(p) in md5_test]
    assert not dup, f"ภาพเหล่านี้เป็นไฟล์เดียวกับในชุดทดสอบ: {dup}"
    m = S.MaskRCNNModel(a.weights, a.device)
    out = Path(a.out); (out / "review").mkdir(parents=True, exist_ok=True)
    if (out / "detections.csv").exists() and not a.force:
        sys.exit(f"มี {out / 'detections.csv'} อยู่แล้ว (อาจติ๊กไปแล้ว) ใส่ --force ถ้าจะสร้างใหม่")
    font = ImageFont.truetype("/usr/share/fonts/noto/NotoSans-Bold.ttf", 22) if Path("/usr/share/fonts/noto/NotoSans-Bold.ttf").exists() else ImageFont.load_default()
    rows, miss = [], []
    for p in imgs:
        rgb = S.load_rgb(p)
        t0 = time.perf_counter()
        inst = sorted(m.predict(rgb, a.floor), key=lambda d: -d["score"])
        ms = (time.perf_counter() - t0) * 1e3
        im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
        for k, n in enumerate(inst, 1):
            x0, y0, x1, y1 = n["bbox"]
            col = (0, 170, 0) if n["score"] >= 0.99 else (230, 140, 0) if n["score"] >= 0.5 else (220, 0, 0)
            d.rectangle([x0, y0, x1, y1], outline=col, width=3)
            t = f"{k}: {n['score']:.3f}"
            tw = d.textlength(t, font=font)
            d.rectangle([x0, y0 - 26, x0 + tw + 6, y0], fill=col)
            d.text((x0 + 3, y0 - 26), t, font=font, fill="white")
            rows.append({"image": p.name, "det_id": k, "score": round(n["score"], 5),
                         "bbox_xyxy": json.dumps([round(v, 1) for v in n["bbox"]]), "ghost": ""})
        d.rectangle([0, 0, 520, 34], fill="black")
        d.text((8, 4), f"{p.name}: {len(inst)} boxes (score >= {a.floor})", font=font, fill="white")
        im.save(out / "review" / (p.stem + ".jpg"), quality=90)
        miss.append({"image": p.name, "n_boxes": len(inst), "missed_notes": "", "condition": ""})
        print(f"{p.name}: {len(inst)} กรอบ  {ms:.0f} ms")
    write(out / "detections.csv", rows)
    write(out / "missed.csv", miss)
    (out / "detect_config.json").write_text(json.dumps({"weights": a.weights, "weights_md5": S_md5(Path(a.weights)),
        "images": [p.name for p in imgs], "floor": a.floor, "device": m.device}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nต่อไป: เปิด {out / 'review'} แล้วใส่ x ในคอลัมน์ ghost ของ {out / 'detections.csv'} สำหรับกรอบที่ไม่ใช่โน้ต"
          f"\n(สีเขียว = คะแนน >= 0.99, ส้ม = 0.5–0.99, แดง = ต่ำกว่า 0.5)  แล้วรัน: python paper/scripts/val_threshold.py pick")


def S_md5(p):
    import hashlib
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def write(p, rows):
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def pick(a):
    out = Path(a.out)
    rows = list(csv.DictReader(open(out / "detections.csv", encoding="utf-8-sig")))
    missed = 0
    if (out / "missed.csv").exists():
        missed = sum(int(r["missed_notes"] or 0) for r in csv.DictReader(open(out / "missed.csv", encoding="utf-8-sig")))
    det = [(float(r["score"]), r["ghost"].strip().lower() in {"x", "1", "y", "yes", "ghost"}) for r in rows]
    n_note = sum(not g for _, g in det) + missed
    n_ghost = sum(g for _, g in det)
    assert n_note, "ไม่มีโน้ตจริงเลย"
    print(f"กรอบทั้งหมด {len(det)}: โน้ตจริง {n_note - missed} ผี {n_ghost}  (+ โน้ตที่ไม่มีกรอบ {missed})")
    scores = sorted({s for s, _ in det})
    table = []
    for i, t in enumerate(scores):
        tp = sum(1 for s, g in det if s >= t and not g)
        fp = sum(1 for s, g in det if s >= t and g)
        p_ = tp / (tp + fp) if tp + fp else 0
        r_ = tp / n_note
        f = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0
        lo = scores[i - 1] if i else a.floor        # ทุกค่าในช่วง (lo, t] ให้ผลเท่ากัน
        table.append({"t": t, "lo": lo, "tp": tp, "fp": fp, "fn": n_note - tp, "P": p_, "R": r_, "F1": f})
    best = max(x["F1"] for x in table)
    cand = [x for x in table if abs(x["F1"] - best) < 1e-12]
    c = max(cand, key=lambda x: x["t"] - x["lo"])
    thr = round((c["lo"] + c["t"]) / 2, 4)
    ghosts = sorted(s for s, g in det if g)
    notes = sorted(s for s, g in det if not g)
    res = {"threshold": thr, "rule": "F1 สูงสุดบน validation, จุดกึ่งกลางของช่วงคะแนนที่ให้ผลเท่ากัน (ช่วงกว้างสุด)",
           "interval": [c["lo"], c["t"]], "val_at_threshold": {k: c[k] for k in ("tp", "fp", "fn", "P", "R", "F1")},
           "val_at_0.50": _at(det, n_note, 0.5),
           "n_val_images": len({r["image"] for r in rows}), "n_note": n_note, "n_ghost": n_ghost, "missed_no_box": missed,
           "max_ghost_score": ghosts[-1] if ghosts else None, "min_note_score": notes[0] if notes else None,
           "separable": bool(ghosts and notes and ghosts[-1] < notes[0])}
    (out / "threshold.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("\nต่อไป: python paper/scripts/rescore_threshold.py --threshold", thr)


def _at(det, n_note, t):
    tp = sum(1 for s, g in det if s >= t and not g); fp = sum(1 for s, g in det if s >= t and g)
    p_ = tp / (tp + fp) if tp + fp else 0; r_ = tp / n_note
    return {"tp": tp, "fp": fp, "fn": n_note - tp, "P": p_, "R": r_, "F1": 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0}


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
d = sub.add_parser("detect")
d.add_argument("--images", default=str(AUCC / "data/val_real/images"))
d.add_argument("--weights", default=str(AUCC / "final/seg/weights/best.pth"))
d.add_argument("--floor", type=float, default=0.30, help="คะแนนต่ำสุดที่เก็บไว้ให้ดู")
d.add_argument("--device", default=None)
d.add_argument("--out", default=str(OUT))
d.add_argument("--force", action="store_true")
p = sub.add_parser("pick")
p.add_argument("--out", default=str(OUT))
p.add_argument("--floor", type=float, default=0.30)
a = ap.parse_args()
detect(a) if a.cmd == "detect" else pick(a)
