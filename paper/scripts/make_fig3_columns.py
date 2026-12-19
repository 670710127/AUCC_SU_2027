# -*- coding: utf-8 -*-
"""รูปที่ 3: ผลระบุคอลัมน์บนภาพจริงด้วย final/seg/column_assign.py (รุ่นที่ระบบใช้) + สี่มุมของ Mask R-CNN (conf >= 0.9268)"""
import csv, json, sys
from pathlib import Path
import cv2
AUCC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AUCC / "final/seg"))
import column_assign as CA
IMG = sys.argv[1] if len(sys.argv) > 1 else "test14_261229_low_light_014"
OUT = AUCC / "paper/figures/fig3_real_result.jpg"
g = json.load(open(AUCC / f"data/test_real/gt/{IMG}.json", encoding="utf-8"))
rgb = cv2.cvtColor(cv2.imread(str(AUCC / "data/test_real/images" / g["file"])), cv2.COLOR_BGR2RGB)
rows = [r for r in csv.DictReader(open(AUCC / "paper/results/seg_test_real_local_20261217/note_results.csv", encoding="utf-8-sig"))
        if r["model"] == "Mask R-CNN" and r["variant"] == "original" and r["image_id"] == IMG and float(r["confidence"]) >= 0.9268]
polys = [json.loads(r["corners"]) for r in rows]
det = CA.detect_columns(rgb, polys, ocr=CA.get_ocr())
cp = {k: CA.spoly(v) for k, v in det["polygons"].items()}
labels = [CA.assign_column(CA.spoly(p), cp)[0] or "?" for p in polys]
im = CA.draw_columns(rgb, det, polys, labels)
h, w = im.shape[:2]
if w > 1500:
    im = cv2.resize(im, (1500, int(h * 1500 / w)), interpolation=cv2.INTER_AREA)
cv2.imwrite(str(OUT), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(IMG, len(polys), det["status"], [d["source"] for d in det["dividers"]], labels.count("Done"))
