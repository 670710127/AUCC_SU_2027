# -*- coding: utf-8 -*-
"""คิดผล E4 ระดับการ์ดใหม่จากผลที่บันทึกไว้ (ไม่ต้องรันโมเดลซ้ำ) เช่น หลังแก้ข้อความอ้างอิงใน gt_text.csv

ไปป์ไลน์: ใช้ card_results.csv (การจับคู่ด้วย mask IoU ไม่ขึ้นกับข้อความ จึงใช้ของเดิม) + image_results.csv (จำนวนการ์ดที่ส่งออก)
VLM ทั้งกระดาน: อ่านคำตอบดิบ <image>_r0.txt แล้วจับคู่ด้วยข้อความใหม่ (Hungarian บน 1 - CER >= match_sim) เหมือน eval_vlm_board.py
เพิ่มช่วงความเชื่อมั่น 95% แบบ bootstrap ระดับภาพ (2,000 รอบ) ของ F1 แต่ละระดับ และของผลต่าง ไปป์ไลน์ − VLM (จับคู่ภาพเดียวกัน)

ใช้:  python paper/scripts/rescore_card_e2e.py --pipe <run card_e2e> --vlm <run vlm_board> --gt-text data/test_real/gt_text.csv --out <โฟลเดอร์>
"""
import argparse, csv, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import card_metrics as M  # noqa: E402

AUCC = HERE.parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--pipe", required=True)
ap.add_argument("--vlm", required=True)
ap.add_argument("--test", default=str(AUCC / "data/test_real"))
ap.add_argument("--gt-text", default=str(AUCC / "data/test_real/gt_text.csv"))
ap.add_argument("--cer-thr", type=float, default=0.1)
ap.add_argument("--match-sim", type=float, default=0.5)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

gt, skipped = M.load_gt_cards(a.test, a.gt_text)
assert not skipped, skipped
LEVELS = ["found", "column", "cer", "exact"]
NAMES = {"found": "พบการ์ด", "column": "+ คอลัมน์ถูก", "cer": f"+ CER ≤ {a.cer_thr:g}", "exact": "+ ข้อความตรงทุกตัว"}


def levels_of(rows):
    """rows = การ์ด GT ที่จับคู่ได้ [{col_ok, cer}] -> TP ของแต่ละระดับ"""
    return {"found": len(rows), "column": sum(r["col_ok"] for r in rows),
            "cer": sum(r["col_ok"] and r["cer"] <= a.cer_thr for r in rows),
            "exact": sum(r["col_ok"] and r["cer"] == 0 for r in rows)}


# ---------- ไปป์ไลน์
pc = M.read_csv(Path(a.pipe) / "card_results.csv")
pi = {r["image_id"]: r for r in M.read_csv(Path(a.pipe) / "image_results.csv")}
pipe = {}           # image_id -> {"tp": {...}, "n_pred", "n_gt", "rows"}
for iid, g in gt.items():
    txt = {c["instance_id"]: c["text"] for c in g["cards"]}
    rows = []
    for r in pc:
        if r["image_id"] != iid or r["matched"] != "True":
            continue
        rows.append({"instance_id": r["instance_id"], "col_ok": r["col_ok"] == "True",
                     "gt_text": txt[r["instance_id"]], "pred_text": r["pred_text"],
                     "cer": M.cer(txt[r["instance_id"]], r["pred_text"] or "")})
    pipe[iid] = {"tp": levels_of(rows), "n_pred": int(pi[iid]["n_pred"]), "n_gt": len(g["cards"]), "rows": rows}


# ---------- VLM ทั้งกระดาน
def parse_cards(raw):
    s = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    i, j = s.find("["), s.rfind("]")
    if i < 0 or j <= i:
        return None
    try:
        arr = json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return None
    return [{"column": M.norm_col(c.get("column")), "text": str(c.get("text") or "")} for c in arr if isinstance(c, dict)]


vlm = {}
for iid, g in gt.items():
    raw = (Path(a.vlm) / f"{iid}_r0.txt").read_text(encoding="utf-8")
    preds = parse_cards(raw) or []
    cards = g["cards"]
    sim = [[1 - min(1.0, M.cer(c["text"], p["text"])) for p in preds] for c in cards]
    pairs = dict(M.assign(sim, a.match_sim))
    rows = [{"instance_id": c["instance_id"], "col_ok": preds[pairs[i]]["column"] == c["column"],
             "gt_text": c["text"], "pred_text": preds[pairs[i]]["text"], "cer": M.cer(c["text"], preds[pairs[i]]["text"])}
            for i, c in enumerate(cards) if i in pairs]
    vlm[iid] = {"tp": levels_of(rows), "n_pred": len(preds), "n_gt": len(cards), "rows": rows}


def f1(res, ids, lv):
    tp = sum(res[i]["tp"][lv] for i in ids)
    p_, r_, f_ = M.prf(tp, sum(res[i]["n_pred"] for i in ids), sum(res[i]["n_gt"] for i in ids))
    return tp, p_, r_, f_


def boot(fn, ids, n):
    rnd = random.Random(0)
    vals = sorted(fn([rnd.choice(ids) for _ in ids]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


ids_all = sorted(gt)
groups = {"ทั้งหมด": ids_all}
for cond in ("normal", "low_light", "bright"):
    groups[cond] = [i for i in ids_all if gt[i]["condition"] == cond]

table = []
for label, ids in groups.items():
    for lv in LEVELS:
        row = {"ชุด": label, "ระดับ": NAMES[lv]}
        for name, res in (("ไปป์ไลน์", pipe), ("VLM ทั้งกระดาน", vlm)):
            tp, p_, r_, f_ = f1(res, ids, lv)
            lo, hi = boot(lambda s, res=res, lv=lv: f1(res, s, lv)[3], ids, a.boot)
            row.update({f"{name} TP": tp, f"{name} P": round(p_, 4), f"{name} R": round(r_, 4),
                        f"{name} F1": round(f_, 4), f"{name} CI": f"{lo:.3f}–{hi:.3f}"})
        lo, hi = boot(lambda s, lv=lv: f1(pipe, s, lv)[3] - f1(vlm, s, lv)[3], ids, a.boot)
        row["ผลต่าง F1 (ไปป์ไลน์−VLM)"] = round(row["ไปป์ไลน์ F1"] - row["VLM ทั้งกระดาน F1"], 4)
        row["CI ผลต่าง"] = f"{lo:.3f}–{hi:.3f}"
        table.append(row)
M.write_csv(out / "E4_rescored.csv", table)

detail = []
for name, res in (("pipeline", pipe), ("vlm_board", vlm)):
    for iid in ids_all:
        for r in res[iid]["rows"]:
            detail.append({"method": name, "image_id": iid, "condition": gt[iid]["condition"], **r, "cer": round(r["cer"], 4)})
M.write_csv(out / "E4_rescored_cards.csv", detail)
cers = {n: [r["cer"] for i in ids_all for r in res[i]["rows"]] for n, res in (("pipeline", pipe), ("vlm_board", vlm))}
summ = {n: {"matched": len(v), "mean_cer": round(sum(v) / len(v), 4)} for n, v in cers.items()}
summ["n_pred"] = {"pipeline": sum(pipe[i]["n_pred"] for i in ids_all), "vlm_board": sum(vlm[i]["n_pred"] for i in ids_all)}
summ["gt_text"] = str(a.gt_text)
(out / "E4_rescored_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "E4_rescored.md").write_text(M.md_table(table), encoding="utf-8")
print(M.md_table([r for r in table if r["ชุด"] == "ทั้งหมด"]))
print(json.dumps(summ, ensure_ascii=False))
