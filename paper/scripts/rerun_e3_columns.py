# -*- coding: utf-8 -*-
"""E3 บนภาพจริงใหม่ด้วย final/seg/column_assign.py รุ่นที่ระบบใช้จริง (ไม่ต้องรันโมเดลแบ่งส่วนซ้ำ)
แหล่ง polygon โน้ต: GT (polygon อ้างอิง) และผลทำนายที่บันทึกไว้ (สี่มุมใน note_results.csv) ของแต่ละโมเดล
ใช้: python rerun_e3_columns.py --out <dir>"""
import argparse, csv, json, sys, time, collections
from pathlib import Path
import cv2
AUCC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AUCC / "final/seg"))
import column_assign as CA
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--conf-mrcnn", type=float, default=0.9268)
ap.add_argument("--models", nargs="*", default=None, help="จำกัดโมเดล (ค่าเริ่มต้น ทุกตัวยกเว้น OpenCV)"); ap.add_argument("--no-gt", action="store_true")
ap.add_argument("--test", default="data/test_real"); ap.add_argument("--preds", nargs="+", default=["seg_test_real_local_20261217", "seg_test_real_colab_20261218"])
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
R = AUCC / "paper/results"
rows = []
for d in a.preds:
    rows += list(csv.DictReader(open(R / d / "note_results.csv", encoding="utf-8-sig")))
T = AUCC / a.test
pred = collections.defaultdict(list)          # (model, image) -> rows
for r in rows:
    if r["variant"] != "original" or r["match"] == "FN" or (r["model"] not in a.models if a.models else r["model"] == "OpenCV"):   # FN = โน้ตที่โมเดลหาไม่พบ (ไม่ใช่ผลทำนาย)
        continue
    if r["model"] == "Mask R-CNN" and float(r["confidence"]) < a.conf_mrcnn:
        continue
    pred[(r["model"], r["image_id"])].append(r)
models = sorted({m for m, _ in pred})
print("models", models)
def region(r):
    """สี่มุมของผลทำนาย; ถ้าไม่มี (หาสี่มุมไม่ได้) ใช้กรอบสี่เหลี่ยม"""
    if r["corners"].strip():
        return json.loads(r["corners"])
    x1, y1, x2, y2 = json.loads(r["bbox_xyxy"])
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


ocr = CA.get_ocr()
res, times = [], collections.defaultdict(list)
for gf in sorted((T / "gt").glob("*.json")):
    g = json.load(open(gf, encoding="utf-8"))
    rgb = cv2.cvtColor(cv2.imread(str(T / "images" / g["file"])), cv2.COLOR_BGR2RGB)
    gt = {n["instance_id"]: n for n in g["notes"]}
    srcs = {} if a.no_gt else {"GT mask": [(n["instance_id"], json.loads(n["polygon"]) if isinstance(n["polygon"], str) else n["polygon"]) for n in g["notes"]]}
    for m in models:
        srcs[m] = [(r["gt_instance_id"] if r["match"] == "TP" else None, region(r)) for r in pred[(m, g["image_id"])]]
    for s, items in srcs.items():
        t = time.perf_counter()
        det = CA.detect_columns(rgb, [p for _, p in items], ocr=ocr)
        cp = {k: CA.spoly(v) for k, v in (det["polygons"] or {}).items()}
        got = {}
        for gid, p in items:
            if gid:
                got[gid] = CA.assign_column(CA.spoly(p), cp)
        times[s].append((time.perf_counter() - t) * 1000)
        for iid, n in gt.items():
            col, st = got.get(iid, (None, "missed"))
            res.append({"source": s, "image_id": g["image_id"], "condition": g["condition"], "instance_id": iid,
                        "gt_column": n["gt_column"], "pred_column": col or st, "ok": col == n["gt_column"]})
    print(g["image_id"], {s: sum(r["ok"] for r in res if r["source"] == s and r["image_id"] == g["image_id"]) for s in srcs}, len(gt), flush=True)
with open(out / "e3_notes.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, res[0].keys()); w.writeheader(); w.writerows(res)
summ = []
for s in ([] if a.no_gt else ["GT mask"]) + models:
    rs = [r for r in res if r["source"] == s]
    row = {"source": s, "all": round(sum(r["ok"] for r in rs) / len(rs), 4), "n": len(rs), "ms_mean": round(sum(times[s]) / len(times[s]), 1)}
    for c in sorted({r["condition"] for r in rs}):
        cc = [r for r in rs if r["condition"] == c]; row[c] = round(sum(r["ok"] for r in cc) / len(cc), 4)
    for col in CA.COLUMNS:
        cc = [r for r in rs if r["gt_column"] == col]; row[col] = round(sum(r["ok"] for r in cc) / len(cc), 4)
    row["errors"] = dict(collections.Counter(f'{r["gt_column"]}->{r["pred_column"]}' for r in rs if not r["ok"]))
    summ.append(row)
json.dump({"column_assign": str(AUCC / "final/seg/column_assign.py"), "note_region": "GT polygon / predicted 4 corners", "summary": summ},
          open(out / "e3_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for r in summ: print(r)
