# AUCC scripts

สคริปต์ชุดนี้คัดลอกมาจาก `Day3\TESA` แล้วปรับ path ให้อิงตำแหน่งโฟลเดอร์ `AUCC` เอง
(ย้ายโฟลเดอร์ AUCC ไปเครื่องไหนก็รันได้ ไม่ต้องแก้ path)

```
AUCC\
├─ scripts\
│   ├─ README.md                          ไฟล์นี้
│   ├─ data_pipeline\                     สร้างข้อมูลเทรน (รันตามลำดับ หรือรัน prepare_experiment.py ทีเดียว)
│   │   ├─ extract_and_augment_seeds.py   ตัดโน้ตตาม polygon เป็น PNG โปร่งใส + augment + เปลี่ยนสี + เขียนลายมือ
│   │   ├─ synthetic_overlap_seeds.py     วางโน้ตเป็นคอลัมน์บนบอร์ด kanban สร้างภาพ + label + metadata สังเคราะห์
│   │   └─ prepare_experiment.py          รันทั้งหมดในคำสั่งเดียว (แนะนำ)
│   ├─ ground_truth\                      (v2) ชุดทดสอบ / val ภาพบอร์ดจริง
│   │   ├─ LABELING_GUIDE.md              คู่มือถ่ายภาพ + ตี label ชุดทดสอบ 120 ภาพ
│   │   ├─ labelme_aucc.yaml              ตั้งค่า LabelMe (flag สภาพถ่าย สีหมึก คอลัมน์)
│   │   └─ make_gt.py                     แปลง label LabelMe -> test_real / real_val (mask, box, 4 มุม, สีหมึก, คอลัมน์)
│   (column_assign.py ย้ายไปอยู่ที่ final\seg\column_assign.py แล้ว — ไฟล์เดียวกัน)
├─ train\                                 notebook Colab (เทรน / predict / เทียบ Gemini)
└─ data\
    ├─ original\   ข้อมูลต้นฉบับ (train\images, train\labels, data.yaml) ไม่ถูกแก้ไข
    ├─ boards\     ภาพบอร์ดเปล่าจริง + <ชื่อภาพ>.json (LabelMe polygon ต่อช่อง) ภาพที่ไม่มี json ถูกข้าม ไม่มีเลยจะวาดบอร์ดจำลองให้
    ├─ fonts\      ฟอนต์ลายมือ .ttf/.otf สำหรับเขียนข้อความบนโน้ต (Itim, Sriracha, Mali ฯลฯ ใส่เพิ่มได้)
    ├─ real_handwritten\  (แบบเดิม) โน้ตจริงที่มีลายมือ ใช้เมื่อยังไม่มี test_real
    ├─ label_test\ label_val\   (v2) ภาพบอร์ดจริง + .json จาก LabelMe -> make_gt.py
    ├─ test_real\ real_val\     (v2) ผลจาก make_gt.py ใช้เป็น test / val
    ├─ ink_samples\  (v2, ไม่บังคับ) ภาพหมึกจริง blue\ red\ black\ ให้สคริปต์วัดสีหมึก
    └─ final\      ผลลัพธ์จาก prepare_experiment.py (MODE = "final"):
                   train, train_recolor, synthetic_same, synthetic_mixed, test_handwritten, exp_FINAL.yaml
```

## วิธีรัน (จากโฟลเดอร์ AUCC)
```
venv\Scripts\activate
pip install pillow numpy opencv-python pyyaml
python scripts\data_pipeline\prepare_experiment.py
python scripts\ground_truth\make_gt.py          (เมื่อมีภาพจริงที่ตี label แล้ว ดู ground_truth\LABELING_GUIDE.md)
```
- ตั้งค่า (MODE, จำนวนภาพ ฯลฯ) อยู่ในส่วน "ตั้งค่าการทำงาน" ด้านบนของแต่ละไฟล์
- MODE = "holdout" / "experiments" จะสร้างโฟลเดอร์ `data\holdout`, `data\square` ฯลฯ แทน `data\final`

## สิ่งที่เพิ่มจากเวอร์ชัน TESA
- **เปลี่ยนสี 6 สี** (`extract_and_augment_seeds.py`): `RECOLOR`, `NOTE_COLORS`, `AUG_PER_COLOR`, `COLOR_JITTER`, `HUE_JITTER`
- **kanban** (`synthetic_overlap_seeds.py`): `LAYOUT = "kanban"` (หรือ `"cluster"` = วิธีเดิม), `NOTE_SIZE`, `NUM_COLUMNS`,
  `NOTES_PER_IMAGE`, `OVERLAP_IMAGE_PROB`, `BOARD_DIR`; `same` = สีเดียวทั้งภาพ, `mixed` = คละสี
- **train_recolor / exp_E** (`prepare_experiment.py`): `ADD_RECOLOR`, `RECOLOR_GROW`, `RIM_GROW`
  - exp_A จริง, B +same, C +mixed, D จริง+recolor+same+mixed, E จริง+recolor; exp_FINAL = แบบ D

## ข้อความ/ลายมือบนโน้ต (เพิ่ม 2026-12-05)
- `extract_and_augment_seeds.py`: `ADD_TEXT`, `TEXT_DENSITY` (ว่าง 15% / ชื่องานสั้น 55% / ชื่องาน + บรรทัดเล็ก 30%), `TASKS_TH`, `TASKS_EN`, `TASK_ID_PROB`,
  ข้อความ = **ชื่องาน (task) สั้น ๆ แบบ kanban** เช่น "Task 01 - ทำหน้า Login" ไม่เขียนยาว (ผู้ใช้กำหนด 10 ธ.ค.)
  `INKS` (ดำ/น้ำเงิน/แดง/มาร์กเกอร์), `FONT_DIR`, `USE_SYSTEM_FONTS`, `THAI_RATIO`, `TEXT_TILT`, `OVERFLOW_PROB`
- ลำดับ: เปลี่ยนสี -> เขียนข้อความ -> หมุน/บิด (หมึกไม่ถูกเปลี่ยนสี, ตัวหนังสือไม่กลับด้าน, บิดตามกระดาษ)
- การเดาสีโน้ตทุกจุด (seed, synthetic, train_recolor, predict) ใช้เฉพาะพิกเซลกระดาษ ไม่นับหมึก
- ทดสอบด้วยโน้ตจริงลายมือ: ใส่ภาพ + label YOLO (คลาส stickynote) ใน `data\real_handwritten\images` และ `labels`
  (หรือวาง export จาก Roboflow ทั้งโฟลเดอร์ก็ได้) แล้วรัน `prepare_experiment.py`
  - ได้ `test_handwritten\` และบรรทัด `test:` ใน yaml; notebook เทรน cell 11 จะวัด mAP + นับโน้ตต่อภาพให้
  - `HANDWRITTEN_ROLE = "val"` ถ้าอยากใช้ชุดนี้เป็น val ระหว่างเทรนด้วย (ค่าเริ่มต้น "test")

## สเปก Track 1 v2 (เพิ่ม 2026-12-10)
งานเปลี่ยนเป็น **instance segmentation + ตัดภาพรายใบส่ง OCR** (ดู `AUCC_Track1_Sticky_Note_Pipeline_v2.html`) ส่วนข้อมูล/เทรนที่ปรับแล้ว:
- **หมึก**: เหลือปากกาสีน้ำตราม้า น้ำเงิน/แดง/ดำ (ตัด marker), `INK_MIXED_PROB` = โน้ตหลายสีหมึก (mixed),
  ชื่อไฟล์โน้ตมี `_ink-<สี>` และวัดสีจริงจาก `data\ink_samples` ได้ (`extract_and_augment_seeds.py`)
- **ไม่หมุนกลับหัว**: `ROTATE_90 = False`, `ROTATE_RANGE = (-15, 15)` (โน้ตติดทิศปกติ ข้อความไม่กลับด้าน)
- **บอร์ด**: `BOARD_COLUMNS = ["To Do", "Doing", "Done"]` (แก้ให้ตรงบอร์ดจริง), ~18–20 ใบ/บอร์ด (`NOTES_PER_IMAGE`, `NOTE_SIZE`)
- **สภาพถ่าย** (`CONDITIONS` ใน `synthetic_overlap_seeds.py`): normal / low_light / bright / uneven_shadow / tilted / combined
  (+ `BLUR_PROB`) สุ่มต่อภาพ ชื่อเดียวกับกลุ่มของชุดทดสอบ
- **metadata ต่อภาพ** `synthetic_*\meta\<ภาพ>.json` + `meta.csv`: condition, คอลัมน์, สีกระดาษ, สีหมึก, 4 มุม TL/TR/BR/BL
- **ชุดทดสอบ/val จริง**: ตี label ตาม `LABELING_GUIDE.md` -> `make_gt.py` -> `prepare_experiment.py`
  (val = `valid_real`, test = `test_real` + `cond_<สภาพ>.txt`, ตรวจภาพซ้ำข้ามชุดด้วย MD5)
- notebook เทรนใช้ `yolo11s-seg.pt` / `yolo26s-seg.pt` วัดผล box + mask และแยกตามสภาพ (ช่อง 11)

## สเปก REV 3 (ไฟล์ _v3, 2026-12-10)
- บอร์ดจริง 5 ช่อง **Backlog / Todo / Doing / Review / Done** (column_id 0–4) ความกว้างไม่เท่ากัน: `BOARD_COLUMNS` + `COLUMN_WIDTH_VAR`,
  metadata synthetic มี `column_id`; บอร์ดจริงใน `data\boards` ต้องมี json ขอบเขตช่อง (LabelMe polygon ต่อช่อง ใต้หัวข้อ ระหว่างเส้นแบ่ง)
  โน้ตถูกวางในช่องเดียวทั้งใบ ไม่ทับหัวข้อ (`COLUMN_MARGIN`), จงใจคาบเส้น ~3% = `ambiguous` (`STRADDLE_PROB`)
- `make_gt.py`: GT คอลัมน์ต่อโน้ต (`gt_column_id`, `gt_column`, `gt_column_status` assigned/ambiguous/unassigned)
  จาก `data\board_template.json` (LabelMe ของบอร์ดเปล่า) หรือ flag `col_*` ที่ติ๊กเอง

## ขั้น 05 Column Assignment (เพิ่ม 2026-12-11) `final\seg\column_assign.py`
ไม่ต้องเทรนเพิ่ม ใช้ mask โน้ตจาก YOLO11m-seg (best.pt)
1. EasyOCR อ่านหัวข้อ Backlog / Todo / Doing / Review / Done (fuzzy match เช่น "Revlerv" -> Review, ทาสีขาวทับโน้ตก่อน OCR) -> x ของแต่ละช่อง
2. หาเส้นแบ่งแนวตั้ง: black-hat (เส้นหมึกบาง) -> morphology แนวตั้ง -> HoughLinesP -> เส้น x = a*y + b (บอร์ดเอียงได้)
   เส้นแบ่งระหว่างหัวข้อ i กับ i+1 = เส้นที่ใกล้จุดกึ่งกลางสุด, ไม่เจอเส้น -> ใช้จุดกึ่งกลางหัวข้อ (fallback), ขอบนอกไม่มีเส้น = ขอบภาพ
3. โน้ตแต่ละใบ: สัดส่วนพื้นที่ mask ในช่อง >= 0.70 -> assigned, คาบเส้น -> ambiguous, อยู่นอกช่อง > 70% -> unassigned
```
pip install easyocr opencv-python shapely ultralytics
python final\seg\column_assign.py --images data\test_synth\images --weights best.pt --out column_out
```
ได้ `column_out\<ภาพ>.json` (ขอบช่อง, เส้นแบ่ง, ช่องของโน้ต) + `<ภาพ>_columns.jpg` ไว้ตรวจด้วยตา
ประเมินผล (Column Accuracy + confusion matrix) อยู่ใน `train\evaluate_E1_E4_colab.ipynb` ช่อง 13 (ฝังโค้ดไฟล์นี้ไว้แล้ว)
ทดสอบ test_synth 15 ภาพ (mask GT): Column Accuracy 306/306, เส้นแบ่งคลาด 0.4% ของความกว้างภาพ, ~5 วินาที/ภาพบน CPU
