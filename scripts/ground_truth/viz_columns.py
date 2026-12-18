r"""
วาดผล GT ช่องบนบอร์ด (gt_column) ทับภาพ เพื่อตรวจด้วยตาว่าโน้ตแต่ละใบได้ช่องถูกไหม
  กรอบเส้นบาง = พื้นที่ช่องที่ make_gt ใช้ (column_polygons)
  กรอบโน้ต   = สีของช่องที่ได้: แดง Backlog, ส้ม Todo, ม่วง Doing, เขียว Review, ฟ้า Done
  กรอบดำหนา  = unassigned / ambiguous (ต้องตรวจ)

รัน:  python scripts/ground_truth/viz_columns.py                 (ค่าเริ่มต้น data/test_real)
      python scripts/ground_truth/viz_columns.py data/test_real
ผลลัพธ์: <ชุด>/preview_columns/<image_id>.jpg + sheet_*.jpg (ภาพรวม 12 ภาพต่อแผ่น)
"""
import glob
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
ds = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "test_real"
out = ds / "preview_columns"
out.mkdir(exist_ok=True)

COL = {"Backlog": (230, 25, 75), "Todo": (245, 130, 48), "Doing": (200, 0, 200),
       "Review": (60, 180, 75), "Done": (0, 130, 200)}

files = []
for g in sorted(glob.glob(str(ds / "gt" / "*.json"))):
    d = json.load(open(g, encoding="utf-8"))
    im = Image.open(ds / "images" / d["file"]).convert("RGB")
    dr = ImageDraw.Draw(im)
    for k, p in (d.get("column_polygons") or {}).items():
        dr.polygon([tuple(x) for x in p], outline=COL.get(k, (0, 0, 0)), width=4)
    bad = 0
    for n in d["notes"]:
        c = n.get("gt_column")
        bad += c is None
        dr.polygon([tuple(x) for x in n["polygon"]], outline=COL.get(c, (0, 0, 0)), width=8 if c else 14)
    im = im.resize((im.width // 2, im.height // 2))
    f = out / f"{d['image_id']}.jpg"
    im.save(f, quality=85)
    files.append(f)
    print(f"{d['image_id']:40s} {d.get('condition', ''):10s} ไม่ได้ช่อง {bad} ใบ")

w, h = 460, 345
for s in range(0, len(files), 12):
    sheet = Image.new("RGB", (w * 3, h * 4), "white")
    dr = ImageDraw.Draw(sheet)
    for i, f in enumerate(files[s:s + 12]):
        x, y = (i % 3) * w, (i // 3) * h
        sheet.paste(Image.open(f).resize((w, h)), (x, y))
        dr.rectangle([x, y, x + 260, y + 14], fill="white")
        dr.text((x + 2, y + 1), f.stem, fill="black")
    sheet.save(out / f"sheet_{s // 12}.jpg", quality=85)
print(f"\nเปิดดู {out}")
