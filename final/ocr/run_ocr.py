# -*- coding: utf-8 -*-
"""
run_ocr.py  —  รัน Typhoon OCR กับโน้ตที่แยกไว้แล้ว / วัดผล OCR

3 แบบ:
  1) ต่อจากผล seg ที่รันไว้แล้ว (มี seg_out/<ภาพ>/result.json + crops/):
       python final/ocr/run_ocr.py --seg-out final/seg/seg_out
     -> เติม "text" ลงใน result.json ของแต่ละภาพ + เขียน cards.json
     (ถ้าจะ seg + OCR ในคำสั่งเดียว ใช้  python final/seg/aucc_seg.py --images ... --ocr server)

  2) อ่านโน้ตในชุดทดสอบจาก GT polygon (ไม่ต้องมี weights ของ YOLO — ใช้วัด OCR ล้วน ๆ):
       python final/ocr/run_ocr.py --gt data/test_real --out ocr_eval/test_real
     -> crops/ + ocr_pred.csv (image_id, instance_id, สีหมึก, คอลัมน์, pred_text, ms, error)
     ใส่ --transcribe-sheet เพื่อสร้างไฟล์ transcribe.csv ให้พิมพ์ข้อความจริงของแต่ละใบ (ไม่ต้องรัน OCR)

  3) วัดผล: เทียบ ocr_pred.csv กับ transcribe.csv ที่พิมพ์ข้อความจริงแล้ว
       python final/ocr/run_ocr.py --score ocr_eval/test_real/ocr_pred.csv --gt-text ocr_eval/test_real/transcribe.csv
     -> CER / WER / exact รวม และแยก ภาษา (th / en / mixed) / สีหมึก / คอลัมน์ -> ocr_scores.csv

ตัวเลือก OCR (แบบ 1, 2): --backend server|transformers --url --model --mode note|parse --workers
"""
import argparse
import csv
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "seg"))
from typhoon_ocr import TyphoonOCR, ocr_notes          # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ------------------------------------------------------------------ OCR
def make_ocr(a):
    ocr = TyphoonOCR(backend=a.backend, base_url=a.url, model=a.model, mode=a.mode, min_long=a.min_long,
                     max_pixels=a.max_pixels, use_kernels=False if a.no_kernels else None)
    if a.backend == "server":
        try:
            print("OCR server:", a.url, "models:", ocr.check())
        except Exception as e:                                       # noqa: BLE001
            sys.exit(f"ต่อ OCR server ไม่ได้ ({a.url}): {e}\n -> เปิด server ก่อน (ดู final/ocr/README.md)")
    print("OCR:", ocr.info())
    return ocr


def run_seg_out(a):
    """แบบ 1: seg_out/<ภาพ>/result.json + crops -> เติม text + cards.json"""
    import aucc_seg as S
    ocr = make_ocr(a)
    jsons = sorted(Path(a.seg_out).glob("*/result.json"))
    if not jsons:
        sys.exit(f"ไม่พบ */result.json ใน {a.seg_out} (รัน final/seg/aucc_seg.py ก่อน)")
    for jp in jsons:
        res = S.load_result(jp, load_crops=True)
        ocr_notes(res, ocr, workers=a.workers)
        S.save_json(res, jp)
        (jp.parent / "cards.json").write_text(json.dumps(S.to_cards(res), ensure_ascii=False, indent=1),
                                              encoding="utf-8")
        print(f"{jp.parent.name}: อ่าน {res['ocr']['n_read']} ใบ  error {res['ocr']['n_error']}  "
              f"{res['ocr']['total_ms'] / 1000:.1f} s")
    print("เสร็จ ->", Path(a.seg_out).resolve())


# ------------------------------------------------------------------ GT crops
def gt_notes(gt_dir):
    """data/<ชุด>/gt/*.json + images/ -> [(image_id, image_path, note_dict)]"""
    gt_dir = Path(gt_dir)
    out = []
    for jp in sorted((gt_dir / "gt").glob("*.json")):
        g = json.loads(jp.read_text(encoding="utf-8"))
        img = gt_dir / "images" / g.get("file", "")
        if not img.exists():
            cand = [p for p in (gt_dir / "images").glob(g["image_id"] + ".*") if p.suffix.lower() in IMG_EXT]
            if not cand:
                print("  ! ไม่พบภาพของ", jp.name)
                continue
            img = cand[0]
        for n in g["notes"]:
            out.append((g["image_id"], img, g.get("condition", ""), n))
    return out


def run_gt(a):
    """แบบ 2: crop จาก GT polygon (วิธีเดียวกับ aucc_seg) -> OCR -> ocr_pred.csv"""
    import aucc_seg as S
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    items = gt_notes(a.gt)
    if a.limit:
        items = items[:a.limit]                       # ลองกับไม่กี่ใบก่อน
    if not items:
        sys.exit(f"ไม่พบ GT ใน {a.gt}/gt")
    rows, cache = [], {}
    for image_id, img, cond, n in items:
        if img not in cache:
            cache.clear()
            cache[img] = S.load_rgb(img)
        rgb = cache[img]
        corners = np.asarray(n.get("corners") or S.corners_from_polygon(n["polygon"])[0], np.float64)
        crop = S.rectify(rgb, corners)
        rel = Path("crops") / f"{image_id}__{n['instance_id']}.png"
        S.imwrite(out / rel, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        rows.append({"image_id": image_id, "instance_id": n["instance_id"], "condition": cond,
                     "ink_color_gt": n.get("ink_color_gt"), "note_color": n.get("note_color"),
                     "gt_column": n.get("gt_column"), "crop_path": rel.as_posix(), "_crop": crop})
    print(f"{a.gt}: {len(rows)} ใบ จาก {len({r['image_id'] for r in rows})} ภาพ -> {out / 'crops'}")

    if a.transcribe_sheet:
        p = out / "transcribe.csv"
        if p.exists():
            sys.exit(f"มี {p} อยู่แล้ว (อาจพิมพ์ไปแล้ว) — ไม่เขียนทับ ลบหรือย้ายเองก่อนถ้าจะสร้างใหม่")
        write_csv(p, [{"image_id": r["image_id"], "instance_id": r["instance_id"], "crop_path": r["crop_path"],
                       "gt_column": r["gt_column"], "ink_color_gt": r["ink_color_gt"], "gt_text": ""}
                      for r in rows])
        print("สร้าง", p, "— เปิดภาพใน crops/ แล้วพิมพ์ข้อความจริงในคอลัมน์ gt_text (ขึ้นบรรทัดใหม่ใช้ \\n หรือเว้นวรรค)")
        return

    ocr = make_ocr(a)
    res = {"notes": [{"crop": r["_crop"], "quality_status": "passed", "_row": r} for r in rows]}
    ocr_notes(res, ocr, skip_failed=False, workers=a.workers)
    for n in res["notes"]:
        r = n["_row"]
        r.update({"pred_text": n["text"], "ms": n["ocr"].get("ms"), "error": n["ocr"].get("error"),
                  "raw": n["ocr"].get("raw")})
    for r in rows:
        r.pop("_crop", None)
    write_csv(out / "ocr_pred.csv", rows)
    (out / "ocr_config.json").write_text(json.dumps({**ocr.info(), "gt": str(a.gt), "n": len(rows),
                                                     "total_ms": res["ocr"]["total_ms"]},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"OCR {len(rows)} ใบ  error {res['ocr']['n_error']}  เฉลี่ย "
          f"{np.mean([r['ms'] or 0 for r in rows]):.0f} ms/ใบ -> {out / 'ocr_pred.csv'}")


# ------------------------------------------------------------------ วัดผล
def norm_text(s, keep_space=False):
    s = unicodedata.normalize("NFC", (s or "").replace("\\n", " ")).replace("ํา", "ำ")
    s = " ".join(s.split())
    return s if keep_space else s.replace(" ", "")


def levenshtein(a, b):
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_TOKENIZER = None


def words(s):
    """ตัดคำ: ไทยใช้ pythainlp (ถ้ามี) อังกฤษ/ตัวเลขแยกตามช่องว่าง — ใช้วิธีเดียวกันทั้ง GT และผลทาย"""
    global _TOKENIZER
    if _TOKENIZER is None:
        try:
            from pythainlp.tokenize import word_tokenize
            _TOKENIZER = lambda t: [w for w in word_tokenize(t, engine="newmm") if w.strip()]   # noqa: E731
        except ImportError:
            _TOKENIZER = lambda t: t.split()                                                    # noqa: E731
            print("  (ไม่มี pythainlp: WER ตัดคำตามช่องว่าง — pip install pythainlp เพื่อตัดคำไทย)")
    return _TOKENIZER(norm_text(s, keep_space=True))


def lang_of(s):
    th = any("฀" <= c <= "๿" for c in s)
    en = any(c.isascii() and c.isalpha() for c in s)
    return "mixed" if th and en else ("th" if th else ("en" if en else "none"))


def run_score(a):
    pred = {(r["image_id"], r["instance_id"]): r for r in read_csv(a.score)}
    gts = [r for r in read_csv(a.gt_text) if (r.get("gt_text") or "").strip() != ""]
    if not gts:
        sys.exit(f"{a.gt_text} ยังไม่มี gt_text ที่พิมพ์ไว้")
    rows = []
    for g in gts:
        p = pred.get((g["image_id"], g["instance_id"]))
        if p is None:
            continue
        gt = "" if g["gt_text"].strip() in ("-", "<blank>", "(ว่าง)") else g["gt_text"]
        gc, pc = norm_text(gt), norm_text(p.get("pred_text"))
        gw, pw = words(gt), words(p.get("pred_text"))
        rows.append({"image_id": g["image_id"], "instance_id": g["instance_id"], "lang": lang_of(gc),
                     "ink": p.get("ink_color_gt") or g.get("ink_color_gt"), "column": p.get("gt_column"),
                     "condition": p.get("condition") or "", "gt_text": gt, "pred_text": p.get("pred_text"),
                     "char_err": levenshtein(gc, pc), "n_char": len(gc),
                     "word_err": levenshtein(gw, pw), "n_word": len(gw), "exact": int(gc == pc),
                     "ms": float(p["ms"]) if p.get("ms") not in (None, "") else None})
    if not rows:
        sys.exit("จับคู่ ocr_pred กับ gt_text ไม่ได้เลย (ดู image_id / instance_id)")

    def agg(rs):
        txt = [r for r in rs if r["n_char"] > 0]                 # CER/WER นับเฉพาะใบที่มีข้อความจริง
        blank = [r for r in rs if r["n_char"] == 0]              # ใบว่าง: วัดว่าโมเดลตอบว่างไหม (ไม่แต่งข้อความ)
        nc, nw = sum(r["n_char"] for r in txt), sum(r["n_word"] for r in txt)
        ms = [r["ms"] for r in rs if r["ms"] is not None]
        return {"n": len(rs), "n_text": len(txt),
                "CER": round(sum(r["char_err"] for r in txt) / nc, 4) if nc else None,
                "WER": round(sum(r["word_err"] for r in txt) / nw, 4) if nw else None,
                "exact": round(float(np.mean([r["exact"] for r in txt])), 4) if txt else None,
                "n_blank": len(blank),
                "blank_ok": round(float(np.mean([r["exact"] for r in blank])), 4) if blank else None,
                "ms_per_note": round(float(np.mean(ms)), 1) if ms else None}

    table = [{"group": "all", "value": "all", **agg(rows)}]
    for key in ("lang", "ink", "column", "condition"):
        by = defaultdict(list)
        for r in rows:
            by[r[key] or "-"].append(r)
        if len(by) > 1 or key == "lang":
            table += [{"group": key, "value": k, **agg(v)} for k, v in sorted(by.items())]
    out = Path(a.score).parent
    write_csv(out / "ocr_scores.csv", table)
    write_csv(out / "ocr_per_note.csv", rows)
    f = lambda v, w=7, d=3: f"{v:{w}.{d}f}" if isinstance(v, float) else f"{'-' if v is None else v:>{w}}"  # noqa: E731
    print(f"{'group':10s} {'value':10s} {'n':>4s} {'CER':>7s} {'WER':>7s} {'exact':>6s} {'blank':>6s} {'ms':>7s}")
    for t in table:
        print(f"{t['group']:10s} {str(t['value']):10s} {t['n']:4d} {f(t['CER'])} {f(t['WER'])} "
              f"{f(t['exact'], 6, 2)} {f(t['blank_ok'], 6, 2)} {f(t['ms_per_note'], 7, 0)}")
    print("CER/WER/exact = เฉพาะใบที่มีข้อความ | blank = สัดส่วนใบว่างที่โมเดลตอบว่างถูก (gt_text = '-')")
    print("->", out / "ocr_scores.csv", "+", out / "ocr_per_note.csv")


# ------------------------------------------------------------------ IO
def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r if not k.startswith("_")))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig = เปิดใน Excel แล้วไทยไม่เพี้ยน
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main(argv=None):
    ap = argparse.ArgumentParser(description="AUCC: Typhoon OCR กับโน้ตที่แยกแล้ว + วัดผล")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--seg-out", help="โฟลเดอร์ผลของ aucc_seg.py (มี */result.json + crops/)")
    src.add_argument("--gt", help="ชุดทดสอบที่มี gt/*.json + images/ เช่น data/test_real")
    src.add_argument("--score", help="ocr_pred.csv ที่จะวัดผล (ใช้คู่กับ --gt-text)")
    ap.add_argument("--gt-text", help="transcribe.csv ที่พิมพ์ข้อความจริงแล้ว (คอลัมน์ gt_text)")
    ap.add_argument("--out", default=str(HERE / "ocr_out"), help="โฟลเดอร์ผล (แบบ --gt)")
    ap.add_argument("--transcribe-sheet", action="store_true", help="แบบ --gt: สร้าง crops + transcribe.csv อย่างเดียว")
    ap.add_argument("--backend", choices=["server", "transformers"], default="server")
    ap.add_argument("--url", default="http://localhost:8000/v1", help="base_url ของ vLLM / llama-server / Ollama")
    ap.add_argument("--model", default=None, help="server: served name (typhoon-ocr2) | transformers: HF id")
    ap.add_argument("--mode", choices=["note", "parse"], default="note")
    ap.add_argument("--workers", type=int, default=4, help="request พร้อมกัน (server)")
    ap.add_argument("--limit", type=int, default=0, help="แบบ --gt: อ่านแค่ N ใบแรก (ทดลอง) 0 = ทั้งหมด")
    ap.add_argument("--min-long", type=int, default=1600, help="ขยาย crop ให้ด้านยาว >= ค่านี้ (GPU 4 GB ใช้ 1024)")
    ap.add_argument("--max-pixels", type=int, default=16777216, help="transformers: เพดานพิกเซลภาพ (GPU 4 GB ใช้ 1100000)")
    ap.add_argument("--no-kernels", action="store_true",
                    help="transformers: ไม่ใช้ kernel จาก HF Hub (triton) — ใช้เมื่อขึ้น error gcc/Python.h หรือบน Windows")
    a = ap.parse_args(argv)
    if a.score:
        if not a.gt_text:
            ap.error("--score ต้องใช้คู่กับ --gt-text")
        run_score(a)
    elif a.seg_out:
        run_seg_out(a)
    else:
        run_gt(a)


if __name__ == "__main__":
    main()
