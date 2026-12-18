# -*- coding: utf-8 -*-
"""คิดผล Mask R-CNN บนชุดทดสอบภาพจริงใหม่ที่ confidence threshold ที่เลือกจาก validation (val_threshold.py)
ไม่ต้องรันโมเดลซ้ำ: ผลรายใบเดิม (note_results.csv) เก็บทุกกรอบที่คะแนน >= 0.50 พร้อมคะแนนไว้แล้ว
การยก threshold = ตัดกรอบที่คะแนนต่ำกว่าออก (ผลจับคู่ของกรอบที่เหลือไม่เปลี่ยน เพราะจับคู่หนึ่งต่อหนึ่งตาม IoU)

ที่เปลี่ยน: P, R, F1 (+ 95% CI bootstrap ระดับภาพ 2,000 รอบ), Count MAE, คอลัมน์ end-to-end, แยกตามสภาพแสง, Wilcoxon เทียบโมเดลอื่น
ที่ไม่เปลี่ยน: mAP (คิดจากทุกคะแนนอยู่แล้ว ไม่ขึ้นกับ threshold), mask IoU ของคู่ที่จับได้

ใช้:  python paper/scripts/rescore_threshold.py                   (อ่าน threshold จาก paper/results/val_threshold/threshold.json)
      python paper/scripts/rescore_threshold.py --threshold 0.9   (ระบุเอง)
"""
import argparse, csv, json, random, statistics
from collections import defaultdict
from pathlib import Path

AUCC = Path(__file__).resolve().parents[2]
RES = AUCC / "paper/results"
ap = argparse.ArgumentParser()
ap.add_argument("--threshold", type=float, default=None)
ap.add_argument("--local", default=str(RES / "seg_test_real_local_20261217"))
ap.add_argument("--others", default=str(RES / "seg_test_real_colab_20261218"), help="ผล YOLO/GDINO สำหรับ Wilcoxon")
ap.add_argument("--out", default=str(RES / "val_threshold"))
ap.add_argument("--model", default="Mask R-CNN")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
thr_info = None
if a.threshold is None:
    thr_info = json.loads((Path(a.out) / "threshold.json").read_text(encoding="utf-8"))
    a.threshold = thr_info["threshold"]


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


notes = [r for r in rd(Path(a.local) / "note_results.csv") if r["model"] == a.model and r["variant"] == "original"]
imgs = [r for r in rd(Path(a.local) / "image_results.csv") if r["model"] == a.model and r["variant"] == "original"]
n_gt = {r["image_id"]: int(r["n_gt"]) for r in imgs}
cond = {r["image_id"]: r["condition"] for r in imgs}
assert min(float(r["confidence"]) for r in notes) >= 0.5 - 1e-9
assert a.threshold >= 0.5, "ผลเดิมเก็บไว้แค่กรอบที่คะแนน >= 0.50 จึงลด threshold ต่ำกว่านี้ไม่ได้"


def per_image(t):
    out = {}
    for iid in n_gt:
        rs = [r for r in notes if r["image_id"] == iid and float(r["confidence"]) >= t]
        tp = sum(r["match"] == "TP" for r in rs); fp = len(rs) - tp
        col = sum(r["match"] == "TP" and r["predicted_column"] == r["gt_column"] for r in rs)
        g = n_gt[iid]
        p = tp / (tp + fp) if tp + fp else 0; rc = tp / g if g else 0
        out[iid] = {"tp": tp, "fp": fp, "fn": g - tp, "n_gt": g, "col_ok": col, "f1": 2 * p * rc / (p + rc) if p + rc else 0,
                    "count_err": abs(len(rs) - g)}
    return out


def agg(pi, ids):
    tp = sum(pi[i]["tp"] for i in ids); fp = sum(pi[i]["fp"] for i in ids); g = sum(pi[i]["n_gt"] for i in ids)
    p = tp / (tp + fp) if tp + fp else 0; r = tp / g
    return {"images": len(ids), "TP": tp, "FP": fp, "FN": g - tp, "P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0,
            "F1/img mean": statistics.mean(pi[i]["f1"] for i in ids),
            "Count MAE": statistics.mean(pi[i]["count_err"] for i in ids),
            "column E2E": sum(pi[i]["col_ok"] for i in ids) / g}


def ci(pi, ids, n=2000):
    rng = random.Random(a.seed); v = []
    for _ in range(n):
        s = [rng.choice(ids) for _ in ids]
        v.append(agg(pi, s)["F1"])
    v.sort()
    return v[int(0.025 * n)], v[int(0.975 * n) - 1]


ids = sorted(n_gt)
rows = []
for label, t in [("0.50 (เดิม)", 0.5), (f"{a.threshold:g} (จาก validation)", a.threshold)]:
    pi = per_image(t)
    r = {"threshold": label, **agg(pi, ids)}
    lo, hi = ci(pi, ids); r["F1 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
    rows.append(r)
pi_new = per_image(a.threshold)
by_cond = []
for c in ["normal", "low_light", "bright"]:
    sel = [i for i in ids if cond[i] == c]
    if sel:
        by_cond.append({"condition": c, **agg(pi_new, sel)})

wil = []
try:
    from scipy.stats import wilcoxon
    oth = [r for r in rd(Path(a.others) / "image_results.csv") if r["variant"] == "original" and r["status"] == "ok"]
    for m in sorted({r["model"] for r in oth}):
        f = {r["image_id"]: float(r["f1"]) for r in oth if r["model"] == m}
        c = [i for i in ids if i in f]
        x = [pi_new[i]["f1"] for i in c]; y = [f[i] for i in c]
        try:
            pv = wilcoxon(x, y, zero_method="zsplit").pvalue
        except ValueError:
            pv = float("nan")
        wil.append({"reference": f"{a.model} @ {a.threshold:g}", "model": m, "n_images": len(c),
                    "mean F1 ref": statistics.mean(x), "mean F1 model": statistics.mean(y), "wilcoxon p": pv})
except ImportError:
    print("ไม่มี scipy: ข้าม Wilcoxon")

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)


def fmt(rows):
    if not rows:
        return ""
    k = list(rows[0])
    f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    return "| " + " | ".join(k) + " |\n|" + "|".join("---" for _ in k) + "|\n" + "".join("| " + " | ".join(f(r[x]) for x in k) + " |\n" for r in rows)


md = (f"# Mask R-CNN บนภาพจริงที่ threshold {a.threshold:g}\n\n" + (f"ที่มา: {json.dumps(thr_info, ensure_ascii=False)}\n\n" if thr_info else "")
      + "## ภาพรวม\n\n" + fmt(rows) + "\n## แยกตามสภาพแสง\n\n" + fmt(by_cond) + "\n## Wilcoxon (F1 รายภาพ)\n\n" + fmt(wil)
      + "\nmAP และ mask IoU ไม่เปลี่ยน (ไม่ขึ้นกับ threshold)\n")
(out / f"rescore_{a.threshold:g}.md").write_text(md, encoding="utf-8")
for name, rr in [("overall", rows), ("by_condition", by_cond), ("wilcoxon", wil)]:
    if rr:
        with open(out / f"rescore_{a.threshold:g}_{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
print(md)
