# -*- coding: utf-8 -*-
"""E4 baseline: ส่งภาพทั้งกระดานให้ VLM อ่านครั้งเดียว (ไม่มี seg / crop) แล้วให้ตอบเป็นรายการการ์ด JSON
วัดด้วยเกณฑ์ระดับการ์ดเดียวกับ eval_card_e2e.py เพื่อเทียบกับไปป์ไลน์ของเรา

VLM ไม่ให้ตำแหน่ง จึงจับคู่การ์ดด้วยข้อความ: Hungarian บน (1 - CER) และนับว่าพบเมื่อ 1 - CER >= --match-sim
(ไปป์ไลน์ของเราจับคู่ด้วย mask IoU จึงไม่ได้เปรียบจากเกณฑ์นี้ — ถ้าข้อความผิดมาก VLM จะถูกนับว่าไม่พบ ซึ่งตรงกับการใช้งานจริง)
ระดับ "พบการ์ด" ของ baseline นี้จึงหมายถึง "พบการ์ดที่ข้อความใกล้เคียง" ให้เขียนแบบนี้ในบทความ

ตัวอย่าง (ใช้ server/โมเดลเดียวกับที่ใช้อ่านโน้ตใน eval_card_e2e.py เพื่อให้เทียบกันได้):
  python paper/scripts/eval_vlm_board.py --url http://localhost:8000/v1 --model gemma4-31b
"""
import argparse, json, re, statistics, sys, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
AUCC = HERE.parents[1]
sys.path.insert(0, str(HERE))
import card_metrics as M  # noqa: E402
import vlm_client as V  # noqa: E402

PROMPT = """ภาพนี้คือกระดานคัมบัง มี 5 คอลัมน์จากซ้ายไปขวา: Backlog, Todo, Doing, Review, Done
บนกระดานมีกระดาษโน้ตที่เขียนด้วยลายมือ (ภาษาไทยและ/หรืออังกฤษ)
ให้อ่านกระดาษโน้ตทุกใบ แล้วตอบเป็น JSON array เท่านั้น ไม่ต้องมีคำอธิบาย รูปแบบ:
[{"column": "<Backlog|Todo|Doing|Review|Done>", "text": "<ข้อความบนโน้ตตามที่เขียน>"}]
- 1 object ต่อโน้ต 1 ใบ อย่าข้ามใบใด และอย่ารวมหลายใบเป็นใบเดียว
- column = คอลัมน์ที่โน้ตใบนั้นอยู่
- text = ข้อความตามภาพตรง ๆ ไม่แก้คำ ไม่แปล ถ้าโน้ตว่างให้ใส่ ""
- ไม่ต้องใส่ข้อความหัวคอลัมน์หรือชื่อกระดานเป็นการ์ด"""

ap = argparse.ArgumentParser()
ap.add_argument("--test", default=str(AUCC / "data/test_real"))
ap.add_argument("--gt-text", default=None)
ap.add_argument("--url", default="http://localhost:8000/v1")
ap.add_argument("--model", required=True, help="ชื่อโมเดลบน server (ดู GET /v1/models)")
ap.add_argument("--max-long", type=int, default=0, help="ย่อภาพให้ด้านยาวไม่เกินค่านี้ (0 = ส่งขนาดเดิม)")
ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--match-sim", type=float, default=0.5, help="นับว่าเป็นการ์ดเดียวกันเมื่อ 1 - CER >= ค่านี้")
ap.add_argument("--cer-thr", type=float, default=0.1)
ap.add_argument("--repeat", type=int, default=1, help="รันซ้ำกี่รอบต่อภาพ (ดูความนิ่งของผล)")
ap.add_argument("--out", default=str(AUCC / "paper/results/vlm_board"))
a = ap.parse_args()

gt, skipped = M.load_gt_cards(a.test, a.gt_text or Path(a.test) / "gt_text.csv")
for iid, k, n in skipped:
    print(f"ข้าม {iid}: ถอดข้อความแล้ว {k}/{n} ใบ")
if not gt:
    sys.exit("ไม่มีภาพที่ถอดข้อความครบทุกใบ (รัน make_gt_text_sheet.py แล้วพิมพ์ gt_text ก่อน)")
print("server models:", V.list_models(a.url))


def parse_cards(raw):
    s = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    i, j = s.find("["), s.rfind("]")
    if i < 0 or j <= i:
        return None
    try:
        arr = json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return None
    return [{"column": M.norm_col(c.get("column")), "column_raw": c.get("column"), "text": str(c.get("text") or "")}
            for c in arr if isinstance(c, dict)]


run = Path(a.out) / time.strftime("%Y%m%d_%H%M")
run.mkdir(parents=True, exist_ok=True)
card_rows, img_rows = [], []
for rep in range(a.repeat):
    for iid, g in gt.items():
        rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(str(g["path"]), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        err = None
        try:
            raw, ms, usage = V.chat(a.url, a.model, rgb, PROMPT, a.max_tokens, max_long=a.max_long or None)
        except Exception as e:                                  # noqa: BLE001
            raw, ms, usage, err = "", 0.0, {}, f"{type(e).__name__}: {e}"
        preds = parse_cards(raw)
        parse_ok = preds is not None
        preds = preds or []
        (run / f"{iid}_r{rep}.txt").write_text(raw, encoding="utf-8")
        cards = g["cards"]
        sim = [[1 - min(1.0, M.cer(c["text"], p["text"])) for p in preds] for c in cards]
        pairs = dict(M.assign(sim, a.match_sim))
        for i, c in enumerate(cards):
            r = {"rep": rep, "image_id": iid, "condition": g["condition"], "instance_id": c["instance_id"],
                 "gt_column": c["column"], "gt_text": c["text"], "matched": i in pairs}
            if i in pairs:
                p = preds[pairs[i]]
                r.update({"pred_column": p["column_raw"], "col_ok": p["column"] == c["column"], "pred_text": p["text"],
                          "cer": round(M.cer(c["text"], p["text"]), 4)})
            card_rows.append(r)
        img_rows.append({"rep": rep, "image_id": iid, "condition": g["condition"], "n_gt": len(cards), "n_pred": len(preds),
                         "n_matched": len(pairs), "parse_ok": parse_ok, "error": err, "ms": round(ms, 1),
                         "completion_tokens": usage.get("completion_tokens")})
        print(f"[r{rep}] {iid}: GT {len(cards)} pred {len(preds)} matched {len(pairs)} parse_ok={parse_ok} {ms / 1000:.1f} s {err or ''}")

M.write_csv(run / "card_results.csv", card_rows)
M.write_csv(run / "image_results.csv", img_rows)

levels, overview = [], []
groups = {"ทั้งหมด": set(gt)}
for cond in sorted({g["condition"] for g in gt.values()}):
    groups[cond] = {k for k, g in gt.items() if g["condition"] == cond}
for label, sel in groups.items():
    rows = [r for r in card_rows if r["image_id"] in sel and r["matched"]]
    ims = [i for i in img_rows if i["image_id"] in sel]
    lv = M.card_levels(rows, sum(i["n_pred"] for i in ims), sum(i["n_gt"] for i in ims), a.cer_thr)
    for x in lv:
        x["ชุด"] = label
    levels += lv
    overview.append({"ชุด": label, "ภาพ×รอบ": len(ims), "parse ไม่ได้": sum(not i["parse_ok"] for i in ims),
                     "CER เฉลี่ย (คู่ที่จับได้)": round(statistics.mean(r["cer"] for r in rows), 4) if rows else None,
                     "เวลาเฉลี่ย/ภาพ (s)": round(statistics.mean(i["ms"] for i in ims) / 1000, 2)})
M.write_csv(run / "E4_vlm_board_levels.csv", levels)
M.write_csv(run / "E4_vlm_board_overview.csv", overview)
(run / "experiment_config.json").write_text(json.dumps(
    {"test": a.test, "images": list(gt), "url": a.url, "model": a.model, "prompt": PROMPT, "max_long": a.max_long,
     "max_tokens": a.max_tokens, "match": f"Hungarian on 1-CER >= {a.match_sim}", "cer_thr": a.cer_thr,
     "repeat": a.repeat, "skipped_incomplete": skipped}, ensure_ascii=False, indent=1), encoding="utf-8")
md = "## VLM ทั้งกระดาน: ระดับการ์ด\n\n" + M.md_table(levels) + "\n## ภาพรวม\n\n" + M.md_table(overview)
(run / "E4_vlm_board_tables.md").write_text(md, encoding="utf-8")
print(md)
print("ผลอยู่ที่", run)
