# -*- coding: utf-8 -*-
"""รวมผลภาพจริงรอบใหม่ (เช่น YOLO + GDINO/SAM2 ที่รันบน Colab) เข้ากับรอบเดิม (Mask R-CNN + OpenCV ที่รันในเครื่อง)
โดยไม่ต้องรันโมเดลเดิมซ้ำ

- ต่อแถวของตารางหลัก (E1_main, E1_model_comparison, E2_by_condition, column_end_to_end ฯลฯ) จากทั้งสองรอบ
- คิด Wilcoxon signed-rank ของ F1 รายภาพ เทียบกับ Mask R-CNN (โมเดลหลักของบทความ) ใหม่จาก image_results.csv ของทั้งสองรอบ
- ระวัง: เวลา (ms) ของสองรอบวัดคนละ GPU (เครื่อง GTX 1650 SUPER vs Colab) เทียบกันตรง ๆ ไม่ได้ ตารางจะมีคอลัมน์ run บอกไว้

ใช้:  python paper/scripts/merge_real_results.py <โฟลเดอร์ผลรอบใหม่> [--old paper/results/seg_test_real_local_20261217]
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

AUCC = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("new")
ap.add_argument("--old", default=str(AUCC / "paper/results/seg_test_real_local_20261217"))
ap.add_argument("--ref", default="Mask R-CNN")
ap.add_argument("--out", default=None, help="ค่าเริ่มต้น <new>/merged")
a = ap.parse_args()
old, new = Path(a.old), Path(a.new)
out = Path(a.out or new / "merged"); out.mkdir(parents=True, exist_ok=True)

for f in sorted((new / "tables").glob("*.csv")):
    o = old / "tables" / f.name
    if not o.exists():
        continue
    A, B = pd.read_csv(o, encoding="utf-8-sig"), pd.read_csv(f, encoding="utf-8-sig")
    A.insert(0, "run", old.name); B.insert(0, "run", new.name)
    key = "model" if "model" in A.columns else A.columns[1]   # E2_by_condition มีคอลัมน์ condition มาก่อน model
    if key in B.columns:            # โมเดลที่มีทั้งสองรอบ ใช้รอบใหม่
        A = A[~A[key].isin(set(B[key]))]
    M = pd.concat([A, B], ignore_index=True)
    M.to_csv(out / f.name, index=False, encoding="utf-8-sig")
    (out / f.with_suffix(".md").name).write_text(M.to_markdown(index=False), encoding="utf-8")
    print("รวม", f.name, f"({len(A)} + {len(B)} แถว)")

I = pd.concat([pd.read_csv(old / "image_results.csv", encoding="utf-8-sig"),
               pd.read_csv(new / "image_results.csv", encoding="utf-8-sig")], ignore_index=True)
I = I[(I.variant == "original") & (I.status == "ok")].drop_duplicates(["model", "image_id"], keep="last")
piv = I.pivot(index="image_id", columns="model", values="f1")
rows = []
for m in piv.columns:
    if m == a.ref:
        continue
    x, y = piv[a.ref].dropna(), piv[m].dropna(); c = x.index.intersection(y.index)
    try:
        p = wilcoxon(x[c], y[c], zero_method="zsplit").pvalue
    except ValueError:
        p = float("nan")
    rows.append({"reference": a.ref, "model": m, "n_images": len(c), "mean F1 ref": x[c].mean(),
                 "mean F1 model": y[c].mean(), "mean diff F1": (x[c] - y[c]).mean(), "wilcoxon p": p})
W = pd.DataFrame(rows)
W.to_csv(out / "E1_wilcoxon_vs_ref.csv", index=False, encoding="utf-8-sig")
(out / "E1_wilcoxon_vs_ref.md").write_text(W.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")
print(W.to_string(index=False))
print("ผลรวมอยู่ที่", out)
