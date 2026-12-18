# -*- coding: utf-8 -*-
"""E4 ระดับการ์ด: ภาพกระดาน -> final/seg/aucc_seg.py (seg + แก้เอียง + คอลัมน์) -> OCR ทีละใบ -> การ์ด
แล้ววัดเทียบการ์ดอ้างอิง (ตำแหน่ง + คอลัมน์ + ข้อความ) ที่ถอดไว้ใน gt_text.csv

การจับคู่: การ์ดที่ทำนาย <-> โน้ต GT แบบหนึ่งต่อหนึ่ง (Hungarian) ด้วย mask IoU (polygon) >= 0.5
ผลรายระดับ: พบการ์ด / + คอลัมน์ถูก / + CER <= เกณฑ์ / + ข้อความตรงทุกตัว  (precision, recall, F1)
และ CER เฉลี่ยของการ์ดที่จับคู่ได้ เวลาต่อภาพ แยกตามสภาพแสง

ต้องมี: torch/torchvision + opencv + shapely + scipy (เหมือน final/seg) และ server OCR แบบ OpenAI-compatible
ตัวอย่าง (vLLM บน Colab L4 กับ Gemma 4 31B 4-bit = โมเดลที่ดีที่สุดใน E2):
  python paper/scripts/eval_card_e2e.py --url http://localhost:8000/v1 --model gemma4-31b
ลองไม่ต่อ OCR (วัดเฉพาะตำแหน่ง+คอลัมน์):  --no-ocr
"""
import argparse, json, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUCC = HERE.parents[1]
sys.path[:0] = [str(HERE), str(AUCC / "final/seg"), str(AUCC / "final/ocr")]
import card_metrics as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--test", default=str(AUCC / "data/test_real"))
ap.add_argument("--gt-text", default=None, help="ค่าเริ่มต้น <test>/gt_text.csv (สร้างด้วย make_gt_text_sheet.py)")
ap.add_argument("--weights", default=str(AUCC / "final/seg/weights/best.pth"), help=".pth = Mask R-CNN, .pt = YOLO")
ap.add_argument("--url", default="http://localhost:8000/v1")
ap.add_argument("--model", default=None, help="ชื่อโมเดลบน server (ดู GET /v1/models)")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--min-long", type=int, default=1600)
ap.add_argument("--no-ocr", action="store_true")
ap.add_argument("--iou", type=float, default=0.5)
ap.add_argument("--cer-thr", type=float, default=0.1)
ap.add_argument("--out", default=str(AUCC / "paper/results/card_e2e"))
a = ap.parse_args()

gt, skipped = M.load_gt_cards(a.test, a.gt_text or Path(a.test) / "gt_text.csv")
for iid, k, n in skipped:
    print(f"ข้าม {iid}: ถอดข้อความแล้ว {k}/{n} ใบ")
if not gt:
    sys.exit("ไม่มีภาพที่ถอดข้อความครบทุกใบ (รัน make_gt_text_sheet.py แล้วพิมพ์ gt_text ก่อน)")
print(f"ใช้ {len(gt)} ภาพ / {sum(len(v['cards']) for v in gt.values())} การ์ด")

import aucc_seg as S  # noqa: E402
seg = S.NoteSegmenter(weights=a.weights)
ocr = None
if not a.no_ocr:
    from typhoon_ocr import TyphoonOCR, ocr_notes
    ocr = TyphoonOCR(backend="server", base_url=a.url, model=a.model, mode="note", min_long=a.min_long)
    print("OCR:", ocr.info(), "models:", ocr.check())

run = Path(a.out) / time.strftime("%Y%m%d_%H%M")
run.mkdir(parents=True, exist_ok=True)
card_rows, img_rows = [], []
for iid, g in gt.items():
    t0 = time.perf_counter()
    res = seg.detect(str(g["path"]))
    t_seg = time.perf_counter()
    if ocr:
        ocr_notes(res, ocr, skip_failed=True, workers=a.workers, progress=False)
    t_end = time.perf_counter()
    preds = [n for n in res["notes"] if n.get("quality_status") != "failed"]   # การ์ดที่ระบบส่งออกจริง (to_cards)
    cards = g["cards"]
    score = []
    for c in cards:
        row = []
        for p in preds:
            v = M.poly_iou(c["polygon"], p["polygon"]) if c.get("polygon") and p.get("polygon") else None
            row.append(v if v is not None else M.box_iou(c["bbox"], p["bbox_xyxy"]))
        score.append(row)
    pairs = M.assign(score, a.iou)
    matched = {i: j for i, j in pairs}
    rows = []
    for i, c in enumerate(cards):
        r = {"image_id": iid, "condition": g["condition"], "instance_id": c["instance_id"], "gt_column": c["column"],
             "gt_text": c["text"], "matched": i in matched}
        if i in matched:
            p = preds[matched[i]]
            r.update({"pred_id": p["instance_id"], "iou": round(score[i][matched[i]], 4), "pred_column": p.get("column"),
                      "col_ok": p.get("column") == c["column"], "pred_text": p.get("text"),
                      "cer": round(M.cer(c["text"], p.get("text") or ""), 4) if ocr else None})
        rows.append(r)
    card_rows += rows
    m = [r for r in rows if r["matched"]]
    img_rows.append({"image_id": iid, "condition": g["condition"], "n_gt": len(cards), "n_pred": len(preds),
                     "n_failed_quality": len(res["notes"]) - len(preds), "n_matched": len(m),
                     "seg_ms": round((t_seg - t0) * 1e3, 1), "ocr_ms": round((t_end - t_seg) * 1e3, 1),
                     "total_ms": round((t_end - t0) * 1e3, 1)})
    out_json = {k: v for k, v in res.items() if k != "_rgb"}
    for n in out_json["notes"]:
        n.pop("crop", None)
    (run / f"{iid}.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"{iid}: GT {len(cards)} pred {len(preds)} matched {len(m)}  {img_rows[-1]['total_ms'] / 1000:.1f} s")

M.write_csv(run / "card_results.csv", card_rows)
M.write_csv(run / "image_results.csv", img_rows)


def summary(sel_imgs, label):
    rows = [r for r in card_rows if r["image_id"] in sel_imgs and r["matched"]]
    n_gt = sum(i["n_gt"] for i in img_rows if i["image_id"] in sel_imgs)
    n_pred = sum(i["n_pred"] for i in img_rows if i["image_id"] in sel_imgs)
    if not ocr:
        for r in rows:
            r["cer"] = 9.0
    lv = M.card_levels(rows, n_pred, n_gt, a.cer_thr)
    for x in lv:
        x["ชุด"] = label
    cers = [r["cer"] for r in rows if ocr]
    return lv, {"ชุด": label, "ภาพ": len(sel_imgs), "การ์ด GT": n_gt, "การ์ดที่ส่งออก": n_pred,
                "CER เฉลี่ย (คู่ที่จับได้)": round(statistics.mean(cers), 4) if cers else None,
                "เวลาเฉลี่ย/ภาพ (s)": round(statistics.mean(i["total_ms"] for i in img_rows if i["image_id"] in sel_imgs) / 1000, 2)}


levels, overview = [], []
groups = {"ทั้งหมด": set(gt)}
for cond in sorted({g["condition"] for g in gt.values()}):
    groups[cond] = {k for k, g in gt.items() if g["condition"] == cond}
for label, sel in groups.items():
    lv, ov = summary(sel, label)
    levels += lv; overview.append(ov)
M.write_csv(run / "E4_card_levels.csv", levels)
M.write_csv(run / "E4_card_overview.csv", overview)
cfg = {"test": a.test, "images": list(gt), "weights": a.weights, "seg_backend": seg.backend, "conf": seg.conf,
       "ocr": ocr.info() if ocr else None, "iou": a.iou, "cer_thr": a.cer_thr,
       "skipped_incomplete": skipped, "text_norm": "NFC, ลบช่องว่าง/ขึ้นบรรทัด, ํา->ำ, แยกตัวพิมพ์"}
(run / "experiment_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
md = "## ระดับการ์ด\n\n" + M.md_table(levels) + "\n## ภาพรวม\n\n" + M.md_table(overview)
(run / "E4_card_tables.md").write_text(md, encoding="utf-8")
print(md)
print("ผลอยู่ที่", run)
