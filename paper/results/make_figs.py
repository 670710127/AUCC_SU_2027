# -*- coding: utf-8 -*-
"""สร้างรูปที่ 1 (ไปป์ไลน์) และรูปที่ 2 (การสร้างข้อมูลสังเคราะห์) จากข้อมูลจริงในเครื่อง"""
import csv, json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

A = Path(__file__).resolve().parents[2]   # repo root
S = Path("/tmp/claude-1000/s/871553669659/scratchpad")
R = sorted((S / "eval_real").glob("2026*"))[0]
OUTD = A / "paper/figures"
TH = "/usr/share/fonts/noto/NotoSansThai-Regular.ttf"
THB = "/usr/share/fonts/noto/NotoSansThai-SemiBold.ttf"
MONO = "/usr/share/fonts/noto/NotoSansMono-Regular.ttf" if Path("/usr/share/fonts/noto/NotoSansMono-Regular.ttf").exists() else TH


def font(p, s):
    return ImageFont.truetype(p, s, layout_engine=ImageFont.Layout.RAQM)



import re as _re
LAT = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
LATB = "/usr/share/fonts/noto/NotoSans-SemiBold.ttf" if Path("/usr/share/fonts/noto/NotoSans-SemiBold.ttf").exists() else "/usr/share/fonts/noto/NotoSans-Bold.ttf"
_FC = {}
def _f(path, size):
    k = (path, size)
    if k not in _FC:
        _FC[k] = font(path, size)
    return _FC[k]
def _segs(t):
    return [m.group(0) for m in _re.finditer(r"[\u0E00-\u0E7F]+(?:[ ]+[\u0E00-\u0E7F]+)*|[^\u0E00-\u0E7F]+", t)]
def _pair(f):
    bold = "SemiBold" in f.path or "Bold" in f.path
    return (THB if bold else TH), (LATB if bold else LAT), f.size
def tlen(d, t, f):
    th, la, sz = _pair(f)
    return sum(d.textlength(sg, font=_f(th if _re.match(r"[\u0E00-\u0E7F]", sg) else la, sz)) for sg in _segs(t))
def dtext(d, xy, t, f, fill):
    th, la, sz = _pair(f)
    x, y = xy
    for sg in _segs(t):
        isth = bool(_re.match(r"[\u0E00-\u0E7F]", sg))
        ff = _f(th if isth else la, sz)
        d.text((x, y + (0 if isth else sz * 0.08)), sg, font=ff, fill=fill)
        x += d.textlength(sg, font=ff)

F_LAB, F_STEP, F_SMALL = font(THB, 30), font(TH, 26), font(TH, 22)
INK, ACC, MUTED = (25, 25, 25), (26, 86, 166), (95, 99, 104)


def fit(im, w, h, bg=(255, 255, 255)):
    im = ImageOps.contain(im.convert("RGB"), (w, h))
    c = Image.new("RGB", (w, h), bg)
    c.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return c


def arrow(d, x0, x1, y):
    d.line([(x0, y), (x1 - 14, y)], fill=ACC, width=6)
    d.polygon([(x1, y), (x1 - 20, y - 13), (x1 - 20, y + 13)], fill=ACC)


def label(d, cx, y, num, text, sub=None):
    t = f"({num}) {text}"
    w = tlen(d, t, F_LAB)
    dtext(d, (cx - w / 2, y), t, F_LAB, INK)
    if sub:
        w2 = tlen(d, sub, F_SMALL)
        dtext(d, (cx - w2 / 2, y + 42), sub, F_SMALL, MUTED)


# ======================= รูปที่ 1 ไปป์ไลน์ =======================
iid = "test10_261225_normal_010"
board = Image.open(A / f"data/test_real/images/{iid}.png").convert("RGB")
pred = json.load(open(R / f"predictions/Mask R-CNN/{iid}.json", encoding="utf-8"))

seg = board.copy()
dd = ImageDraw.Draw(seg, "RGBA")
for k, n in enumerate(pred["instances"]):
    q = [tuple(map(float, p)) for p in n["corners"]]
    hue = [(230, 57, 70), (42, 157, 143), (233, 196, 106), (69, 123, 157), (155, 93, 229)][k % 5]
    dd.polygon(q, fill=hue + (90,), outline=hue + (255,))
    dd.line(q + [q[0]], fill=hue + (255,), width=4)

cols = Image.open(R / f"figures/columns/{iid}.jpg").convert("RGB")
texts = {}
for r in csv.DictReader(open(S / "bench/bench_v1/preds_gemma4-31b-4bit.csv", encoding="utf-8-sig")):
    if r["image"] == iid:
        texts[r["note_id"].split("__")[1]] = r["text"].replace("\n", " ")
show = ["NOTE_001", "NOTE_003", "NOTE_009"]
col_of = {n["instance_id"]: n["column"] for n in pred["instances"]}
gt = json.load(open(A / f"data/test_real/gt/{iid}.json", encoding="utf-8"))
def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
pred_text = {}
for n in pred["instances"]:
    g = max(gt["notes"], key=lambda g: _iou(n["bbox_xyxy"], g["bbox_xyxy"]))
    pred_text[n["instance_id"]] = texts.get(g["instance_id"], "")
texts = pred_text
crops = [Image.open(R / f"crops/Mask R-CNN/{iid}/{n}.png").convert("RGB") for n in show]

W, H = 2600, 520
PW, PH = 470, 360
fig = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(fig)
xs = [30, 560, 1090, 1620]
top = 40
fig.paste(fit(board, PW, PH), (xs[0], top))
fig.paste(fit(seg, PW, PH), (xs[1], top))
# ช่อง 3: crop 3 ใบ
cw = (PW - 20) // 3
for i, c in enumerate(crops):
    fig.paste(fit(c, cw, cw), (xs[2] + i * (cw + 10), top + (PH - cw) // 2))
fig.paste(fit(cols, PW, PH), (xs[3], top))
for x in xs:
    d.rectangle([x - 1, top - 1, x + PW, top + PH], outline=(210, 210, 210), width=2)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(d, a + PW + 8, b - 8, top + PH // 2)
# ช่อง 5: card list (JSON)
jx, jw = 2150, 420
arrow(d, xs[3] + PW + 8, jx - 8, top + PH // 2)
d.rounded_rectangle([jx, top, jx + jw, top + PH], radius=14, fill=(244, 246, 250), outline=(210, 210, 210), width=2)
fj = font(TH, 21)
yy = top + 14
dtext(d, (jx + 16, yy), "[", fj, INK); yy += 30
for n in show[:2]:
    for line in ["  {", f'   "column": "{col_of.get(n, "?")}",', f'   "text": "{texts.get(n, "")}"', "  },"]:
        dtext(d, (jx + 16, yy), line, fj, INK if '"' not in line else (30, 60, 120)); yy += 27
    if yy > top + PH - 60:
        break
dtext(d, (jx + 16, yy), "  ...]", fj, INK)

ly = top + PH + 30
cx = [x + PW // 2 for x in xs] + [jx + jw // 2]
label(d, cx[0], ly, 0, "ภาพกระดาน", "ภาพถ่ายจริง 1 ภาพ")
label(d, cx[1], ly, 1, "แบ่งส่วนโน้ต", "Mask R-CNN: mask รายใบ")
label(d, cx[2], ly, "2–3", "แก้เอียง + ตรวจคุณภาพ", "4 มุม + warpPerspective")
label(d, cx[3], ly, 4, "ระบุคอลัมน์", "หัวคอลัมน์ (OCR) + เส้นแบ่ง")
label(d, cx[4], ly, 5, "อ่านลายมือ เป็นการ์ด", "VLM ที่ดีที่สุดจาก E2")
fig.save(OUTD / "fig1_pipeline.jpg", quality=92)
print("fig1 ok", texts.get("NOTE_001"))

# ======================= รูปที่ 2 ข้อมูลสังเคราะห์ =======================
def yolo_bbox(lbl, W, H, pad=0.06):
    v = list(map(float, open(lbl).read().split()[1:]))
    xs_, ys_ = v[0::2], v[1::2]
    x0, x1, y0, y1 = min(xs_) * W, max(xs_) * W, min(ys_) * H, max(ys_) * H
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return (max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py))


base = "hijau_0000_jpg.rf.01c06d4454f1e73ff8b838853028b1a5"
orig_p = A / f"data/final/train/images/{base}.jpg"
orig = Image.open(orig_p).convert("RGB")
o_crop = orig.crop(yolo_bbox(A / f"data/final/train/labels/{base}.txt", *orig.size))
rec_p = A / f"data/final/train_recolor/images/{base}_col-pink.jpg"
rec = Image.open(rec_p).convert("RGB")
r_lbl = A / f"data/final/train_recolor/labels/{base}_col-pink.txt"
r_crop = rec.crop(yolo_bbox(r_lbl, *rec.size)) if r_lbl.exists() else rec

syn_id = "LINE_ALBUM_กระดาน_261210_1_mixed0003"
syn = Image.open(A / f"data/final/synthetic_mixed/images/{syn_id}.jpg").convert("RGB")
lines = open(A / f"data/final/synthetic_mixed/labels/{syn_id}.txt").read().strip().splitlines()
# เลือกโน้ตใบที่ใหญ่ที่สุดเป็นตัวอย่างโน้ตที่เขียนลายมือแล้ว
best = None
for ln in lines:
    v = list(map(float, ln.split()[1:]))
    xs_, ys_ = v[0::2], v[1::2]
    area = (max(xs_) - min(xs_)) * (max(ys_) - min(ys_))
    if best is None or area > best[0]:
        best = (area, ln)
tmp = S / "tmp_lbl.txt"; tmp.write_text(best[1])
hw_box = yolo_bbox(tmp, *syn.size, pad=0.1)
h_crop = syn.crop(hw_box)
syn_mark = syn.copy()
ImageDraw.Draw(syn_mark).rectangle(hw_box, outline=(230, 57, 70), width=6)

W2, H2 = 2400, 560
f2 = Image.new("RGB", (W2, H2), "white")
d2 = ImageDraw.Draw(f2)
P = 400
xs2 = [30, 520, 1010]
for x, im in zip(xs2, [o_crop, r_crop, h_crop]):
    f2.paste(fit(im, P, P), (x, 40))
    d2.rectangle([x - 1, 39, x + P, 40 + P], outline=(210, 210, 210), width=2)
bx, bw = 1500, 870
f2.paste(fit(syn_mark, bw, P), (bx, 40))
d2.rectangle([bx - 1, 39, bx + bw, 40 + P], outline=(210, 210, 210), width=2)
for a, b in [(xs2[0] + P, xs2[1]), (xs2[1] + P, xs2[2]), (xs2[2] + P, bx)]:
    arrow(d2, a + 8, b - 8, 40 + P // 2)
ly = 40 + P + 30
label(d2, xs2[0] + P // 2, ly, "a", "โน้ตจริง (พื้นขาว)", "ตัดตาม polygon")
label(d2, xs2[1] + P // 2, ly, "b", "เปลี่ยนสีกระดาษ", "คงรอยยับและเงาเดิม")
label(d2, xs2[2] + P // 2, ly, "c", "เขียนชื่องาน", "ฟอนต์ลายมือไทย/อังกฤษ")
label(d2, bx + bw // 2, ly, "d", "วางบนภาพกระดานจริง", "ในขอบเขตคอลัมน์ + ปรับแสง (กรอบแดง = ใบใน c)")
f2.save(OUTD / "fig2_synthetic.jpg", quality=92)
print("fig2 ok")
