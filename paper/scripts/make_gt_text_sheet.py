# -*- coding: utf-8 -*-
"""สร้างแผ่นถอดข้อความจริง (gt_text) ของโน้ตทุกใบในชุดทดสอบภาพจริง สำหรับวัดผลระดับการ์ด

ข้อความที่ถอดไว้แล้วใน OCR benchmark (20 ใบของ test10_261225_normal_010) ถูกเติมให้อัตโนมัติ
ที่เหลือให้คนเปิดภาพใน crops/ แล้วพิมพ์ลงคอลัมน์ gt_text (โน้ตที่ไม่มีข้อความพิมพ์ว่า <blank>)
ภาพไหนพิมพ์ครบทุกใบ ภาพนั้นจะถูกใช้ใน eval_card_e2e.py และ eval_vlm_board.py ทันที (ไม่ต้องรอครบ 23 ภาพ)

ใช้:  python3 paper/scripts/make_gt_text_sheet.py            -> data/test_real/gt_text.csv + data/test_real/gt_text_crops/
"""
import argparse, csv, json, sys
from pathlib import Path

AUCC = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--test", default=str(AUCC / "data/test_real"))
ap.add_argument("--seed", default=str(AUCC / "paper/results/ocr_bench_v1/tables/ocr_per_note.csv"),
                help="ไฟล์ที่มี note_id (=<image>__<NOTE>) + gt_text ที่ถอดไว้แล้ว")
ap.add_argument("--out", default=None, help="ค่าเริ่มต้น <test>/gt_text.csv")
ap.add_argument("--no-crops", action="store_true", help="ไม่ต้องตัดภาพโน้ต (ไม่ต้องมี OpenCV)")
a = ap.parse_args()

test = Path(a.test)
out = Path(a.out or test / "gt_text.csv")
if out.exists():
    sys.exit(f"มี {out} อยู่แล้ว (อาจพิมพ์ไปแล้ว) ไม่เขียนทับ ลบหรือย้ายเองก่อนถ้าจะสร้างใหม่")

seed = {}
if Path(a.seed).exists():
    for r in csv.DictReader(open(a.seed, encoding="utf-8-sig")):
        seed[r["note_id"]] = r["gt_text"]

crop_dir = test / "gt_text_crops"
if not a.no_crops:
    import cv2, numpy as np
    crop_dir.mkdir(exist_ok=True)

rows = []
for jp in sorted((test / "gt").glob("*.json")):
    g = json.loads(jp.read_text(encoding="utf-8"))
    iid = g["image_id"]
    img = None
    if not a.no_crops:
        p = test / "images" / g.get("file", "")
        p = p if p.is_file() else next((q for q in (test / "images").glob(iid + ".*")), None)
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) if p else None
    for n in g["notes"]:
        key = f"{iid}__{n['instance_id']}"
        rel = ""
        if img is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in n["bbox_xyxy"]]
            pad = int(0.1 * max(x1 - x0, y1 - y0))
            crop = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
            rel = f"gt_text_crops/{key}.jpg"
            cv2.imencode(".jpg", crop)[1].tofile(str(test / rel))
        rows.append({"image_id": iid, "instance_id": n["instance_id"], "condition": g.get("condition"),
                     "gt_column": n.get("gt_column"), "crop_path": rel,
                     "gt_text": seed.get(key, ""), "source": "ocr_bench_v1" if key in seed else ""})

with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
done = sum(bool(r["gt_text"]) for r in rows)
print(f"เขียน {out}: {len(rows)} ใบ, เติมให้แล้ว {done} ใบ, ต้องพิมพ์เพิ่ม {len(rows) - done} ใบ")
