# -*- coding: utf-8 -*-
"""ลด token ของขั้นอ่านในระบบ (E4 เพิ่มเติม) — แบ่งส่วนครั้งเดียว แล้วอ่าน crop ชุดเดียวกันหลายแบบ

แบบที่ทดลอง (--variants คั่นด้วยจุลภาค):
  note:<S>      อ่านโน้ตทีละใบ งบภาพ S soft tokens ต่อใบ (ระบบเดิม = note:560)
  grid<K>:<S>   ต่อโน้ตเป็นตาราง ภาพละไม่เกิน K ใบ มีหมายเลขกำกับเหนือโน้ตแต่ละใบ ส่งครั้งเดียวต่อภาพตาราง งบภาพ S
                ให้โมเดลตอบ JSON [{"id": n, "text": "..."}] -> ยังรู้ว่าข้อความมาจากโน้ตใบไหน (ตำแหน่ง/คอลัมน์มาจาก seg เหมือนเดิม)
นับ token จริงจาก processor: in_tokens = ความยาว input ทั้งหมด (ภาพ+prompt), out_tokens = token ที่ตอบ
และนับ input ของการส่งภาพทั้งกระดาน (prompt ของ eval_vlm_board.py, 1120) แบบไม่ generate เพื่อเทียบ

ผล: <out>/<run>/<variant>/card_results.csv + image_results.csv (รูปแบบเดียวกับ eval_card_e2e.py -> ใช้ rescore_card_e2e.py ได้)
     <out>/<run>/summary.csv, board_input_tokens.csv, grids/*.jpg (ตัวอย่างภาพตาราง)
ตัวอย่าง (Colab L4):
  python paper/scripts/eval_ocr_budget.py --model google/gemma-4-31B-it --quant 4bit --variants note:280,note:140,grid6:560,grid20:1120,note:560
"""
import argparse, json, math, re, statistics, sys, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
AUCC = HERE.parents[1]
sys.path[:0] = [str(HERE), str(AUCC / "final/seg"), str(AUCC / "final/ocr")]
import card_metrics as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--test", default=str(AUCC / "data/test_real"))
ap.add_argument("--gt-text", default=None)
ap.add_argument("--weights", default=str(AUCC / "final/seg/weights/best.pth"))
ap.add_argument("--model", default="google/gemma-4-31B-it")
ap.add_argument("--quant", default="4bit")
ap.add_argument("--variants", default="note:280,note:140,grid6:560,grid20:1120,note:560")
ap.add_argument("--tile", type=int, default=448, help="ด้านยาวของโน้ตแต่ละใบในภาพตาราง (px)")
ap.add_argument("--iou", type=float, default=0.5)
ap.add_argument("--cer-thr", type=float, default=0.1)
ap.add_argument("--limit", type=int, default=0, help="ทดสอบเร็ว: ใช้แค่ N ภาพแรก")
ap.add_argument("--stub", action="store_true", help="ไม่โหลดโมเดล (ทดสอบโค้ด)")
ap.add_argument("--out", default=str(AUCC / "paper/results/ocr_budget"))
a = ap.parse_args()

GRID_PROMPT = ("ภาพนี้มีกระดาษโน้ตหลายใบ แต่ละใบมีหมายเลขสีแดงอยู่ด้านบน อ่านข้อความที่เขียนด้วยลายมือบนโน้ตแต่ละใบ "
               "ตอบเป็น JSON array เท่านั้น เช่น [{\"id\": 1, \"text\": \"ข้อความ\"}] ให้ครบทุกหมายเลข "
               "ข้อความต้องตรงตามที่เขียนจริงทุกตัวอักษร (ไทยและ/หรืออังกฤษ) ห้ามแปล ห้ามแก้คำ ห้ามอธิบาย ถ้าโน้ตไม่มีข้อความให้ใส่ข้อความว่าง")

# ---------------------------------------------------------------- ข้อมูล + แบ่งส่วน (ครั้งเดียว)
gt, skipped = M.load_gt_cards(a.test, a.gt_text or Path(a.test) / "gt_text.csv")
assert not skipped, skipped
ids = list(gt)[: a.limit or None]
import aucc_seg as S  # noqa: E402
seg = S.NoteSegmenter(weights=a.weights)
SEG = {}
for iid in ids:
    g = gt[iid]
    t0 = time.perf_counter()
    res = seg.detect(str(g["path"]))
    seg_ms = (time.perf_counter() - t0) * 1e3
    preds = [n for n in res["notes"] if n.get("quality_status") != "failed"]
    score = [[(M.poly_iou(c["polygon"], p["polygon"]) if c.get("polygon") and p.get("polygon") else None)
              or M.box_iou(c["bbox"], p["bbox_xyxy"]) for p in preds] for c in g["cards"]]
    SEG[iid] = {"preds": preds, "matched": dict(M.assign(score, a.iou)), "score": score, "seg_ms": seg_ms,
                "rgb": cv2.cvtColor(cv2.imread(str(g["path"])), cv2.COLOR_BGR2RGB)}
    print(f"seg {iid}: pred {len(preds)} matched {len(SEG[iid]['matched'])}/{len(g['cards'])}", flush=True)

# ---------------------------------------------------------------- โมเดล
if a.stub:
    class _Stub:
        def gen(self, img, prompt, max_tokens, soft):
            return ('[{"id": 1, "text": "x"}]' if "JSON" in prompt else "x"), 1000 + soft, 3
    LM = _Stub()
    INFO = {"stub": True}
else:
    from gemma_local import GemmaOCR, gemma_clean, PROMPT as NOTE_PROMPT, MIN_LONG
    import typhoon_ocr as T
    G = GemmaOCR(a.model, a.quant)
    INFO = G.info()

    class _LM:
        def gen(self, img, prompt, max_tokens, soft):
            """-> (raw, in_tokens, out_tokens)"""
            from PIL import Image
            G._p.image_processor.max_soft_tokens = soft
            msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(img)}, {"type": "text", "text": prompt}]}]
            inputs = G._p.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                              add_generation_prompt=True, enable_thinking=False).to(G._m.device)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(G._m.dtype)
            n = inputs["input_ids"].shape[-1]
            if max_tokens == 0:
                return "", int(n), 0
            with G._torch.inference_mode():
                out = G._m.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            return G._p.decode(out[0][n:], skip_special_tokens=True), int(n), int(out.shape[-1] - n)
    LM = _LM()


def clean(raw):
    return raw if a.stub else gemma_clean(raw)


def prep(crop):
    return crop if a.stub else T.prepare_image(crop, MIN_LONG)


def make_grids(crops, k, tile):
    """crops -> [(ภาพตาราง RGB, [หมายเลขที่อยู่ในภาพนี้])]; หมายเลข 1.. ตามลำดับ crops"""
    out = []
    for s in range(0, len(crops), k):
        part = list(enumerate(crops[s:s + k], s + 1))
        cols = math.ceil(math.sqrt(len(part)))
        rows = math.ceil(len(part) / cols)
        lab = int(tile * 0.18)
        cell_w, cell_h = tile + 16, tile + lab + 16
        canvas = np.full((rows * cell_h, cols * cell_w, 3), 255, np.uint8)
        for q, (num, c) in enumerate(part):
            h, w = c.shape[:2]
            f = tile / max(h, w)
            c2 = cv2.resize(c, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            r_, k_ = divmod(q, cols)
            x0, y0 = k_ * cell_w + 8, r_ * cell_h + 8
            cv2.putText(canvas, str(num), (x0, y0 + lab - 10), cv2.FONT_HERSHEY_SIMPLEX, lab / 32, (220, 0, 0), max(2, lab // 14))
            canvas[y0 + lab:y0 + lab + c2.shape[0], x0:x0 + c2.shape[1]] = c2
        out.append((canvas, [n for n, _ in part]))
    return out


def parse_grid(raw):
    s = re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.M).strip()
    i, j = s.find("["), s.rfind("]")
    try:
        arr = json.loads(s[i:j + 1]) if 0 <= i < j else []
    except json.JSONDecodeError:
        arr = []
    d = {}
    for x in arr:
        if isinstance(x, dict):
            try:
                d[int(x.get("id"))] = clean(str(x.get("text") or ""))
            except (TypeError, ValueError):
                pass
    return d, bool(arr)


# ---------------------------------------------------------------- รัน
run = Path(a.out) / time.strftime("%Y%m%d_%H%M")
(run / "grids").mkdir(parents=True, exist_ok=True)
summary = []
# input ของการส่งภาพทั้งกระดาน (เทียบ token) — ไม่ generate
if not a.stub:
    import ast
    BOARD_PROMPT = next(ast.literal_eval(n.value) for n in ast.parse((HERE / "eval_vlm_board.py").read_text(encoding="utf-8")).body
                        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PROMPT")
    bt = [{"image_id": i, "board_in_tokens": LM.gen(SEG[i]["rgb"], BOARD_PROMPT, 0, 1120)[1]} for i in ids]
    M.write_csv(run / "board_input_tokens.csv", bt)
    print("board input tokens mean", statistics.mean(r["board_in_tokens"] for r in bt), flush=True)

for v in a.variants.split(","):
    kind, soft = v.split(":")
    soft = int(soft)
    vd = run / v.replace(":", "_")
    vd.mkdir(exist_ok=True)
    card_rows, img_rows = [], []
    for iid in ids:
        g, sg = gt[iid], SEG[iid]
        preds = sg["preds"]
        texts, tin, tout, ncall, nparse = {}, 0, 0, 0, 0
        t0 = time.perf_counter()
        if kind == "note":
            for j, p in enumerate(preds):
                raw, i_, o_ = LM.gen(prep(p["crop"]), NOTE_PROMPT if not a.stub else "note", 128, soft)
                texts[j], tin, tout, ncall = clean(raw), tin + i_, tout + o_, ncall + 1
        else:
            k = int(kind[4:])
            for q, (img, nums) in enumerate(make_grids([p["crop"] for p in preds], k, a.tile)):
                if iid == ids[0]:
                    cv2.imwrite(str(run / "grids" / f"{v.replace(':', '_')}_{iid}_{q}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                raw, i_, o_ = LM.gen(img, GRID_PROMPT, 64 + 48 * len(nums), soft)
                d, ok = parse_grid(raw)
                (vd / f"{iid}_{q}_raw.txt").write_text(raw, encoding="utf-8")
                for n in nums:
                    texts[n - 1] = d.get(n, "")
                tin, tout, ncall, nparse = tin + i_, tout + o_, ncall + 1, nparse + (not ok)
        ocr_ms = (time.perf_counter() - t0) * 1e3
        for i, c in enumerate(g["cards"]):
            r = {"image_id": iid, "condition": g["condition"], "instance_id": c["instance_id"], "gt_column": c["column"],
                 "gt_text": c["text"], "matched": i in sg["matched"]}
            if i in sg["matched"]:
                j = sg["matched"][i]
                r.update({"pred_id": preds[j]["instance_id"], "iou": round(sg["score"][i][j], 4), "pred_column": preds[j].get("column"),
                          "col_ok": preds[j].get("column") == c["column"], "pred_text": texts.get(j, ""),
                          "cer": round(M.cer(c["text"], texts.get(j, "")), 4)})
            card_rows.append(r)
        img_rows.append({"image_id": iid, "condition": g["condition"], "n_gt": len(g["cards"]), "n_pred": len(preds),
                         "n_matched": len(sg["matched"]), "seg_ms": round(sg["seg_ms"], 1), "ocr_ms": round(ocr_ms, 1),
                         "total_ms": round(sg["seg_ms"] + ocr_ms, 1), "calls": ncall, "in_tokens": tin, "out_tokens": tout,
                         "parse_fail": nparse})
        print(f"{v} {iid}: {ocr_ms / 1000:.1f} s in {tin} out {tout}", flush=True)
    M.write_csv(vd / "card_results.csv", card_rows)
    M.write_csv(vd / "image_results.csv", img_rows)
    m = [r for r in card_rows if r["matched"]]
    lv = M.card_levels(m, sum(i["n_pred"] for i in img_rows), sum(i["n_gt"] for i in img_rows), a.cer_thr)
    row = {"variant": v, "images": len(img_rows), "in_tokens/img": round(statistics.mean(i["in_tokens"] for i in img_rows)),
           "out_tokens/img": round(statistics.mean(i["out_tokens"] for i in img_rows)),
           "ocr_s/img": round(statistics.mean(i["ocr_ms"] for i in img_rows) / 1000, 2),
           "total_s/img": round(statistics.mean(i["total_ms"] for i in img_rows) / 1000, 2),
           "mean_cer": round(statistics.mean(r["cer"] for r in m), 4), "parse_fail": sum(i["parse_fail"] for i in img_rows)}
    for x in lv:
        row[f"F1 {x['ระดับ']}"] = x["F1"]
    summary.append(row)
    M.write_csv(run / "summary.csv", summary)
    print(row, flush=True)

(run / "experiment_config.json").write_text(json.dumps({"variants": a.variants, "tile": a.tile, "ocr": INFO, "grid_prompt": GRID_PROMPT,
                                                         "images": ids, "seg_conf": seg.conf, "weights": a.weights}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(M.md_table(summary))
print("ผลอยู่ที่", run)
