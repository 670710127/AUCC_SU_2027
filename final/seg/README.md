# AUCC Seg — หาโน้ตบนบอร์ด แล้วส่งตำแหน่งให้ OCR

สคริปต์นี้รับ **ภาพบอร์ด kanban** แล้วทำให้ครบในครั้งเดียว:

1. ใช้โมเดล **YOLO11m-seg (`best.pt`)** หา sticky note ทุกใบ
2. หาว่าโน้ตอยู่ช่องไหน: **Backlog / Todo / Doing / Review / Done** (อ่านหัวข้อด้วย EasyOCR + หาเส้นแบ่งช่อง)
3. **ตีกรอบ** ลงภาพไว้ดูด้วยตา
4. **ตัดโน้ตทีละใบให้ตั้งตรง** (crop) เป็นไฟล์ PNG
5. บันทึกตำแหน่งทั้งหมดเป็น **`result.json`** ให้สคริปต์ OCR อ่านต่อ

---

## ไฟล์ในโฟลเดอร์นี้

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| `aucc_seg.py` | ตัวหลัก (เรียกจาก command line หรือ `import` จากสคริปต์ OCR ก็ได้) |
| `column_assign.py` | ตัวหาช่อง (คัดลอกมาจาก `AUCC\scripts\pipeline\`) **ต้องอยู่โฟลเดอร์เดียวกับ `aucc_seg.py`** |
| `board_rectify.py` | (เพิ่ม 16 ธ.ค.) แก้ภาพทั้งบอร์ดให้หน้าตรงด้วย homography ก่อนหาโน้ต ใช้เดี่ยว ๆ หรือผ่าน `aucc_seg.py --rectify-board` ก็ได้ (ดูหัวข้อ "Rectify ทั้งบอร์ด") |
| `example_ocr_call.py` | ตัวอย่างสคริปต์ OCR ที่เรียกใช้ `aucc_seg.py` |
| `requirements.txt` | รายชื่อไลบรารีที่ต้องติดตั้ง |
| `weights\best.pt` | **ไฟล์โมเดล — ต้องคัดลอกมาวางเอง** (ดูขั้นที่ 2) |

---

## ขั้นที่ 1 — ติดตั้ง (ทำครั้งเดียว)

เปิด **Command Prompt** แล้วพิมพ์ทีละบรรทัด:

```bat
cd <path-to-repo>
venv\Scripts\activate
pip install -r final\seg\requirements.txt
```

- บรรทัดที่ 2 คือเปิด venv ของโปรเจกต์ (หน้าบรรทัดจะขึ้น `(venv)`)
- ครั้งแรกจะดาวน์โหลดนานหน่อย (PyTorch ใหญ่หลายร้อย MB)
- ถ้า `pip install` ขึ้น error เรื่องหาเวอร์ชัน torch ไม่เจอ แปลว่า Python ใหม่เกินไป → ติดตั้ง **Python 3.12** แล้วสร้าง venv ใหม่ด้วย `py -3.12 -m venv venv`

---

## ขั้นที่ 2 — เอาไฟล์โมเดล `best.pt` มาวาง

ไฟล์อยู่ใน Google Drive ที่:

```
MyDrive / AUCC / train_runs / weights / yolo11m-seg_<ชื่อการทดลอง> / best.pt
```

1. ดาวน์โหลด `best.pt` จาก Google Drive
2. สร้างโฟลเดอร์ `weights` ไว้ใน `Day3\AUCC\final\seg\`
3. วางไฟล์ให้เป็น `Day3\AUCC\final\seg\weights\best.pt`

> ถ้าติดตั้ง **Google Drive for desktop** ไว้ (ไดรฟ์ G:) ไม่ต้องคัดลอกก็ได้ สคริปต์จะหาเองที่
> `G:\My Drive\AUCC\train_runs\weights\yolo11m-seg*\best.pt`
>
> หรือบอก path เองด้วย `--weights "D:\ที่ไหนก็ได้\best.pt"`

ลำดับที่สคริปต์ใช้หาโมเดล: `--weights` → ตัวแปร `AUCC_WEIGHTS` → `seg\weights\best.pt` → `seg\best.pt` → `seg\weights\best.pth` → Google Drive (G:) → Colab

### ใช้ Mask R-CNN แทน YOLO (`best.pth`)

เทรนด้วย `AUCC\train\train_maskrcnn_colab.ipynb` แล้วไฟล์จะอยู่ที่
`MyDrive / AUCC / train_runs / weights / maskrcnn_r50fpnv2_aug_<ชื่อการทดลอง> /`

1. ดาวน์โหลด **`best.pth` และ `model_config.json`** (ต้องคู่กัน ไฟล์ config บอกขนาดภาพและ conf) วางไว้ที่ `seg\weights\`
2. รัน `python final\seg\aucc_seg.py --images ภาพ.jpg --weights final\seg\weights\best.pth`
   (สคริปต์ดูนามสกุล: `.pt` = YOLO, `.pth` = Mask R-CNN ใช้ torch/torchvision ที่ติดมากับ ultralytics แล้ว)
3. `conf` เริ่มต้นของ Mask R-CNN = `0.5` (YOLO = `0.25`) ผลลัพธ์ JSON / crops เหมือนเดิมทุกอย่าง มีช่อง `"model": "maskrcnn"` เพิ่ม
4. Mask R-CNN บน CPU ช้ากว่า YOLO หลายเท่า (ราว 2–5 วินาที/ภาพ) ถ้ามี GPU ใช้ `--device 0`

---

## ขั้นที่ 3 — ลองรันกับภาพ

```bat
cd <path-to-repo>
venv\Scripts\activate
python final\seg\aucc_seg.py --images test
```

- `--images` ใส่ได้ทั้ง **ไฟล์ภาพเดียว** (`--images test\test_01.png`) หรือ **ทั้งโฟลเดอร์** (`--images test`)
- ครั้งแรก EasyOCR จะดาวน์โหลดโมเดลอ่านตัวอักษร (ต้องต่อเน็ต) ครั้งต่อไปไม่ต้อง

จะเห็นผลประมาณนี้:

```
weights: ...\final\seg\weights\best.pt
test_01.png: โน้ต 20 ใบ (ใช้ได้ 20)  ช่อง=ok  Backlog:5 Todo:4 Doing:4 Review:3 Done:4  5300 ms
...
เสร็จ ->  C:\...\final\seg\seg_out
```

---

## ขั้นที่ 4 — ดูผล

ผลอยู่ใน `final\seg\seg_out\` แยกโฟลเดอร์ตามชื่อภาพ:

```
seg_out\
 ├─ summary.json             สรุปทุกภาพ (จำนวนโน้ตต่อช่อง)
 └─ test_01\
     ├─ annotated.jpg        ภาพตีกรอบ  ← เปิดดูก่อนเลย
     ├─ result.json          ตำแหน่งโน้ตทุกใบ  ← ส่งให้ OCR
     └─ crops\
         ├─ NOTE_001.png     โน้ตใบที่ 1 ตัดตั้งตรงแล้ว  ← ส่งให้ OCR
         ├─ NOTE_002.png
         └─ ...
```

**อ่านภาพ `annotated.jpg`:**
- กรอบใหญ่สีต่าง ๆ = ขอบเขตของแต่ละช่อง (ชื่อช่องอยู่มุมล่างซ้าย)
- กรอบโน้ตมีสีเดียวกับช่องที่มันอยู่ ป้ายบนโน้ตคือ `เลขโน้ต ชื่อช่อง ความมั่นใจ` เช่น `003 Todo 0.91`
- กรอบ **สีเทา** = ไม่รู้ช่อง (คาบเส้น `ambiguous` หรืออยู่นอกบอร์ด `unassigned`)
- กรอบ **สีแดงเข้ม** = ใบนี้ไม่ผ่าน (ซ้ำกับใบอื่น หรือเล็กเกินไป)

**ลำดับเลขโน้ต** (`NOTE_001`, `NOTE_002`, …) เรียงแบบอ่านบอร์ด: ช่องซ้าย → ขวา, ในช่องเดียวกันบน → ล่าง

---

## ขั้นที่ 5 — ให้สคริปต์ OCR เรียกใช้

### แบบ A: import แล้วเรียกฟังก์ชัน (แนะนำ)

วางสคริปต์ OCR ไว้ที่ไหนก็ได้ (เช่น `Day3\AUCC\final\ocr\`) แล้วเขียน:

```python
import sys
sys.path.insert(0, r"<path-to-repo>/final/seg")
from aucc_seg import NoteSegmenter

seg = NoteSegmenter()                  # โหลดโมเดลครั้งเดียว ใช้ได้หลายภาพ
res = seg.detect("board.jpg")          # ไม่เขียนไฟล์ ได้ผลเป็น dict

for n in res["notes"]:
    if n["quality_status"] == "failed":
        continue                       # ข้ามใบที่ซ้ำ/เล็กเกินไป
    crop = n["crop"]                   # ภาพโน้ต (numpy RGB) ส่งเข้า OCR ได้เลย
    print(n["instance_id"], n["column"], n["bbox_xyxy"])
```

- อยากได้ไฟล์ด้วย ให้ใช้ `res = seg.run("board.jpg", "seg_out")` แทน `detect`
- ใส่ path โมเดลเองได้: `NoteSegmenter(r"D:\models\best.pt")`
- ปิดการหาช่อง (เร็วขึ้นมาก ไม่ใช้ EasyOCR): `NoteSegmenter(columns=False)`
- ตัวอย่างเต็มดูที่ `example_ocr_call.py` (รัน `python final\seg\example_ocr_call.py test\test_01.png`)

### แบบ B: รัน seg ก่อน แล้ว OCR อ่านไฟล์ทีหลัง

```python
from aucc_seg import load_result
res = load_result(r"seg_out\test_01\result.json", load_crops=True)
for n in res["notes"]:
    crop = n["crop"]                   # โหลดจาก crops\NOTE_xxx.png ให้แล้ว
```

(หรือจะอ่าน `result.json` ด้วย `json.load` แล้วเปิดภาพจาก `crop_path` เองก็ได้ ไม่ต้องใช้ Python ตัวนี้)

---

## โครงสร้าง `result.json`

```json
{
  "image": "test\\test_01.png",
  "width": 1447, "height": 1087,
  "weights": "...\\best.pt",
  "columns": {
    "names": ["Backlog", "Todo", "Doing", "Review", "Done"],
    "status": "ok",
    "polygons": { "Backlog": [[115.6, 404.0], [406.1, 404.0], [416.4, 1086.0], [103.0, 1086.0]], "...": "..." }
  },
  "n_notes": 20, "n_usable": 20,
  "time_ms": { "segmentation": 50, "columns": 4500, "crop_quality": 15, "total": 4565 },
  "notes": [
    {
      "instance_id": "NOTE_001",
      "confidence": 0.93,
      "bbox_xyxy": [139.0, 412.0, 252.0, 524.0],
      "polygon": [[139.0, 430.0], [153.0, 524.0], "..."],
      "corners": [[139.0, 430.0], [237.0, 412.0], [252.0, 506.0], [153.0, 524.0]],
      "corners_method": "approxPolyDP",
      "center": [195.9, 468.0],
      "rotation_deg": -10.41,
      "column": "Backlog", "column_id": 0, "column_assignment_status": "assigned",
      "quality_status": "passed", "quality_reasons": [],
      "crop_size": [101, 95],
      "crop_path": "crops/NOTE_001.png"
    }
  ]
}
```

| ช่อง | ความหมาย |
|---|---|
| `bbox_xyxy` | กรอบสี่เหลี่ยมตรง `[x1, y1, x2, y2]` (พิกเซลในภาพต้นฉบับ) |
| `polygon` | ขอบโน้ตตามจริง (mask) เป็นจุด `[x, y]` |
| `corners` | 4 มุมของโน้ต เรียง ซ้ายบน, ขวาบน, ขวาล่าง, ซ้ายล่าง (ใช้ตัด crop) |
| `rotation_deg` | โน้ตเอียงกี่องศา |
| `column` / `column_id` | ชื่อช่อง / เลขช่อง 0–4 (`null` = ไม่รู้ช่อง) |
| `column_assignment_status` | `assigned` = อยู่ช่องเดียวชัดเจน, `ambiguous` = คาบเส้น, `unassigned` = อยู่นอกบอร์ด |
| `quality_status` | `passed` ใช้ได้, `warning` ใช้ได้แต่ควรระวัง (ดู `quality_reasons` เช่น `blurry`), `failed` ไม่ควรใช้ |
| `crop_path` | path ของภาพ crop (นับจากโฟลเดอร์ของ `result.json`) |
| `columns.status` | `ok` = เจอหัวข้อครบ 5 และเส้นแบ่งครบ, `partial` = บางเส้นประมาณเอา, `failed` = หาหัวข้อไม่ได้ (ทุกใบจะไม่มีช่อง), `skipped` = ปิดการหาช่อง |

---

## ตัวเลือกบน command line

| ตัวเลือก | ค่าเริ่มต้น | ความหมาย |
|---|---|---|
| `--images` | (ต้องใส่) | ไฟล์ภาพ หรือโฟลเดอร์ภาพ |
| `--weights` | หาเอง | path ของ `best.pt` (YOLO) หรือ `best.pth` (Mask R-CNN) |
| `--out` | `final\seg\seg_out` | โฟลเดอร์เก็บผล |
| `--conf` | `0.25` (Mask R-CNN `0.5`) | ความมั่นใจขั้นต่ำ — หลุดบางใบให้ลดเป็น `0.15`, เจอของที่ไม่ใช่โน้ตให้เพิ่มเป็น `0.4` |
| `--imgsz` | `640` | ขนาดภาพเข้าโมเดล (ต้องเท่าตอนเทรน) |
| `--device` | เลือกเอง | `cpu` หรือ `0` (GPU ตัวแรก) |
| `--pad` | `0` | ขยาย crop ออกนอกขอบโน้ต เช่น `0.03` ถ้าตัวหนังสือชิดขอบแล้วโดนตัด |
| `--no-columns` | ปิด | ไม่หาช่อง (เร็วขึ้นมาก) |
| `--rectify-board` | ปิด | แก้ภาพทั้งบอร์ดให้หน้าตรงก่อนหาโน้ต (ภาพถ่ายเฉียง) — พิกัดใน `result.json` จะเป็นของภาพที่แก้แล้ว |
| `--ocr server\|transformers` | ไม่ใช้ | (เพิ่ม 16 ธ.ค.) ส่ง crop ทุกใบให้ **Typhoon OCR** อ่านต่อทันที → `text` ใน `result.json` + `cards.json` (ดู `final\ocr\README.md`; มี `--ocr-url`, `--ocr-model`, `--ocr-mode`, `--ocr-workers`, `--ocr-min-long`, `--ocr-max-pixels`, `--ocr-no-kernels`) |
| `--board-coco` | ไม่ใช้ | `_annotations.coco.json` จาก Roboflow ที่มี class `board` — ใช้มุมที่ label แทนการหาเอง (คู่กับ `--rectify-board`) |

ตัวอย่าง: `python final\seg\aucc_seg.py --images test\test_01.png --conf 0.3 --pad 0.03 --out ผลลัพธ์`

---

## Rectify ทั้งบอร์ด (`board_rectify.py`, เพิ่ม 16 ธ.ค. 2026)

ภาพถ่ายเฉียง → หา 4 มุมของบอร์ด → homography `H` → `warpPerspective` → ภาพบอร์ดหน้าตรง (เส้นแบ่งช่องตั้งตรง โน้ตสเกลเท่ากันทั้งบอร์ด)
ไม่ต้องเทรน ใช้แค่ OpenCV + numpy

วิธีหา 4 มุม (`--method auto` ลองตามลำดับ):
1. `manual` — มุมที่ให้มาเอง: `--corners "x,y x,y x,y x,y"` หรือ **COCO จาก Roboflow** (ดูด้านล่าง)
2. `frame` — ขอบกรอบไวท์บอร์ด (สี่เหลี่ยมใหญ่สุด ≥ 25% ของภาพ และมุมทั้ง 4 ต้องอยู่ในภาพ)
3. `lines` — ไวท์บอร์ดล้นภาพ: ใช้เส้นแบ่งช่องซ้ายสุด/ขวาสุด × เส้นนอนบนสุด/ล่างสุด (ขอบกรอบ/เส้นใต้หัวข้อ); ไม่มีเส้นนอนพอ = `lines_v` (แก้เฉพาะการลู่ของเส้นตั้ง)
4. `none` — หาไม่ได้หรือผลผิดรูป → คืนภาพเดิม (H = identity) ระบบทำงานต่อได้ตามปกติ

```bat
python final\seg\board_rectify.py --images data\test_real\images --out rectify_out --debug
python final\seg\board_rectify.py --images data\test_real\images --selftest 6 --strength 0.15
python final\seg\aucc_seg.py --images ภาพ.jpg --rectify-board
```
**ตีมุมบอร์ดใน Roboflow (COCO):**
1. ในโปรเจกต์ Roboflow เพิ่ม class ชื่อ `board`
2. ใช้ **Polygon tool** คลิกมุมบอร์ด 4 มุม (ลำดับไหนก็ได้ สคริปต์เรียง TL→TR→BR→BL เอง; ถ้าคลิกเกิน 4 จุดจะลดรูปเป็น 4 มุมให้)
   — อย่าใช้ Bounding Box เพราะกล่องตั้งตรงไม่มีข้อมูล perspective (สคริปต์จะเตือน)
3. Export แบบ **COCO Segmentation** แล้วแตก zip — ได้ภาพ + `_annotations.coco.json`
4. รัน (ถ้า `_annotations.coco.json` อยู่ในโฟลเดอร์ภาพ สคริปต์หาเอง ไม่ต้องใส่ `--coco`):
```bat
python final\seg\board_rectify.py --images โฟลเดอร์ที่แตก --out rectify_out
python final\seg\board_rectify.py --images ภาพ --coco path\_annotations.coco.json --eval
python final\seg\aucc_seg.py --images ภาพ --rectify-board --board-coco path\_annotations.coco.json
```
- จับคู่ภาพกับ label จากชื่อไฟล์ ตัดส่วนท้ายของ Roboflow (`_png.rf.xxxx`) ให้เอง ใช้ได้ทั้งภาพที่ export มาและภาพต้นฉบับชื่อเดิม
- ถ้า Roboflow ย่อภาพตอน export (เช่น 640) สคริปต์ปรับสเกลมุมให้ตรงกับภาพที่รันเอง
- label `board` อยู่ใน export เดียวกับโน้ต (stickynote / ink_*) ได้ — สคริปต์อ่านเฉพาะ class `board`
- `--eval` = วัดว่าตัวหามุมอัตโนมัติคลาดจากมุมที่ label กี่ % ของด้านยาวภาพ (มีความหมายเมื่อ auto ได้ `frame`; ถ้าได้ `lines` มุมเป็นจุดตัดเส้นแบ่งช่อง ไม่ใช่มุมบอร์ดจริง)

ผล: `<ชื่อ>_rectified.jpg`, `<ชื่อ>_rectify.json` (`H`, `H_inv`, `corners`, `method`), `<ชื่อ>_debug.jpg`, `rectify_summary.csv`
ใน `result.json` ของ `aucc_seg.py` มีช่อง `board_rectify` (เป็น `null` ถ้าไม่ได้เปิด) แปลงพิกัดกลับภาพต้นฉบับด้วย
`board_rectify.warp_points(pts, res["board_rectify"]["H_inv"])`

ผลทดสอบ (16 ธ.ค., `--selftest` = บิดภาพด้วยมุมกล้องเฉียงจำลอง strength 0.15 แล้วแก้กลับ, ค่ามัธยฐานความเอียงของเส้นแบ่งจากแนวตั้ง):

| ชุด | ครั้ง | ภาพเดิม | หลังบิดเฉียง | หลัง rectify | หามุมได้ |
|---|---|---|---|---|---|
| test_real (7 ภาพ × 6) | 42 | 0.87° | 4.08° | **0.80°** | 42/42 (frame 9, lines 27, lines_v 6) |
| test_synth_cond (60 × 1) | 60 | 1.28° | 3.70° | **1.50°** | 31/60 (อีก 29 = none คืนภาพเดิม) |

ข้อจำกัด: ภาพบอร์ดพื้นหลังจริง (`data\boards`) ไวท์บอร์ดล้นภาพทั้งซ้าย-ขวา และเส้นแบ่งวาดมือเป็นเส้นโค้ง จึงหามุมไม่ได้บ่อยกว่า (ได้ `none`)
ยังไม่มี GT มุมบอร์ดจริง — ตี class `board` ใน Roboflow แล้วรัน `--eval` เพื่อวัดความคลาดของมุม

---

## ปัญหาที่เจอบ่อย

| อาการ | วิธีแก้ |
|---|---|
| `ไม่พบ best.pt` | ทำขั้นที่ 2 หรือใส่ `--weights "path\best.pt"` (ใส่เครื่องหมาย `"` ถ้า path มีช่องว่าง) |
| `No module named 'ultralytics'` (หรือ cv2, shapely, easyocr) | ยังไม่ได้เปิด venv (`venv\Scripts\activate`) หรือยังไม่ได้ทำขั้นที่ 1 |
| `No module named 'column_assign'` | `column_assign.py` ต้องอยู่โฟลเดอร์เดียวกับ `aucc_seg.py` |
| `ช่อง=failed` ทุกใบไม่มีช่อง | ภาพต้องเห็นหัวข้อ Backlog/Todo/Doing/Review/Done อย่างน้อย 2 คำ ถ่ายให้ติดแถวหัวข้อ |
| ช้า (หลายวินาทีต่อภาพ) | ส่วนใหญ่เป็นการหาช่อง (EasyOCR) บน CPU — ใช้ GPU หรือ `--no-columns` |
| ครั้งแรกค้างนาน | EasyOCR กำลังดาวน์โหลดโมเดล รอได้เลย (ครั้งเดียว) |
