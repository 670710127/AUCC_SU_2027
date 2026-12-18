# คู่มือถ่ายภาพและตี Ground Truth ชุดทดสอบ (AUCC Track 1 สเปก v2 / REV 3)

เป้าหมาย: ชุดทดสอบภาพบอร์ดจริง **120 ภาพ (6 สภาพ x 20 ภาพ)** ที่มี mask, box, 4 มุม และสีหมึกของโน้ตทุกใบ
และชุด validation ภาพจริงอีก **20–30 ภาพ** (ถ่ายคนละรอบกับชุดทดสอบ) ไว้เลือก best.pt / ตั้ง threshold ก่อนแตะชุดทดสอบ

---

## 1. ถ่ายภาพ

| กลุ่ม (ชื่อ flag) | ความหมาย | จำนวน |
|---|---|---|
| `normal` | แสงปกติ ไม่มีเงา โน้ตติดตรง | 20 |
| `low_light` | แสงน้อย (ปิดไฟบางดวง ช่วงเย็น) | 20 |
| `bright` | แสงมาก / แสงสะท้อน (เปิดไฟเต็ม แดดเข้า) | 20 |
| `uneven_shadow` | แสงไม่สม่ำเสมอ หรือมีเงาพาดบอร์ด (คนยืนบัง ไฟข้างเดียว) | 20 |
| `tilted` | โน้ตติดเอียงหลายใบ (10–30 องศา) แสงปกติ | 20 |
| `combined` | หลายปัจจัยรวมกัน เช่น แสงน้อย + เอียง, เงา + เอียง | 20 |

- **ถ่ายหน้าตรง** กล้องขนานกับบอร์ด เห็นบอร์ดทั้งแผ่น (สเปก v2 ไม่เน้นมุมเฉียง)
- **บอร์ดเดียวกับที่ใช้จริง** (known board) 5 ช่อง เรียงซ้ายไปขวา **Backlog → Todo → Doing → Review → Done** (column_id 0–4) ~20 ใบต่อบอร์ด
- **กล้องตั้งที่เดิม** ทุกภาพ (ขาตั้ง/จุดยืนเดิม) เพราะขอบเขตคอลัมน์อิงพิกัดของภาพบอร์ดเปล่า
- ถ่าย **ภาพบอร์ดเปล่า 1 ภาพ** จากตำแหน่งกล้องเดียวกัน (ไว้ทำ board_template ข้อ 3.5 และใส่ `data\boards` สำหรับ synthetic)
- ให้มีโน้ตที่ติด **ใกล้/คาบเส้นแบ่งช่อง** บ้าง (สเปก REV 3 ให้รายงานกรณีนี้แยก)
- **โน้ตติดทิศปกติ** ข้อความไม่กลับหัว (ข้อจำกัดในสเปก: กรอบสี่เหลี่ยมไม่บอก orientation)
- เขียนด้วย **ปากกาสีน้ำตราม้า** น้ำเงิน / แดง / ดำ เท่านั้น ให้มีครบทั้ง 3 สีในทุกกลุ่มและทุกสีกระดาษ มีบางใบเขียน 2 สี (= mixed)
- **จัดวางบอร์ดหลายแบบ** (ย้ายโน้ต สลับคอลัมน์) แล้วตั้งชื่อไฟล์ขึ้นต้นด้วยรหัสการจัดวาง เช่น `board01_normal_003.jpg`, `board02_lowlight_011.jpg`
  เพื่อให้วิเคราะห์ได้ว่าผลต่างกันเพราะสภาพแสง ไม่ใช่เพราะการจัดวาง
- **ห้ามใช้ภาพจากรอบถ่ายเดียวกันข้ามชุด** (train / val / test) และห้ามเอาภาพทดสอบไปแต่ง/ครอปแล้วใส่ชุดเทรน
- ใช้ภาพต้นฉบับจากกล้อง ไม่ต้องย่อ ไม่ต้องแต่งสี

(ไม่บังคับ) **ตัวอย่างหมึกจริง**: ถ่ายโน้ตที่เขียนด้วยหมึกสีเดียวใกล้ ๆ สีละ 3–5 ภาพ ใส่ใน
`AUCC\data\ink_samples\blue\`, `\red\`, `\black\` แล้ว `data_pipeline\extract_and_augment_seeds.py` จะวัดสีหมึกจริงไปใช้สร้างข้อมูลสังเคราะห์ให้เอง

## 2. วางไฟล์

```
AUCC\data\
├─ label_test\   ภาพชุดทดสอบ 120 ภาพ (ไฟล์ .json จาก LabelMe จะถูกบันทึกคู่กับภาพ)
└─ label_val\    ภาพ validation 20–30 ภาพ (ถ่ายคนละรอบกับ label_test)
```

## 3. ตี label ด้วย LabelMe

ติดตั้งครั้งเดียว: `pip install labelme`
เปิด (จากโฟลเดอร์ AUCC):

```
labelme data\label_test --config scripts\ground_truth\labelme_aucc.yaml
```

ทุกภาพทำ 3 อย่าง:

1. **ติ๊ก flag ของภาพ** (กล่อง Flags ด้านขวา) เลือกสภาพถ่าย **1 อย่าง** จาก normal / low_light / bright / uneven_shadow / tilted / combined
   ภาพเบลอให้ติ๊ก `blur` เพิ่ม
2. **วาด polygon รอบโน้ตทุกใบ** (Create Polygons, ปุ่ม Ctrl+N) label = `stickynote`
   - ตามขอบกระดาษจริงทั้งแผ่น **รวมบริเวณลายมือ** ห้ามเว้นตัวอักษรออก
   - คลิกที่มุมกระดาษทั้ง 4 มุมเสมอ แล้วเพิ่มจุดตามขอบที่โค้ง/ยับ (ปกติ 4–8 จุดพอ)
   - โน้ตที่ถูกโน้ตอื่นทับ: วาดเฉพาะส่วนที่มองเห็น (เหมือนข้อมูลเทรน)
   - ในหน้าต่างใส่ชื่อ label ติ๊ก **สีหมึก**: `ink_blue` / `ink_red` / `ink_black` (ใช้ 2 สีขึ้นไปให้ติ๊กทุกสีที่มี = mixed)
     ติ๊กสีกระดาษ `color_*` ด้วยก็ได้ (ไม่ติ๊ก = สคริปต์เดาจากสีให้)
   - (ไม่บังคับ) ช่องของโน้ต `col_backlog` / `col_todo` / `col_doing` / `col_review` / `col_done`
     ใบที่คาบเส้นจนตัดสินไม่ได้ติ๊ก `col_ambiguous` ถ้าไม่ติ๊กอะไร สคริปต์หาช่องจาก board_template ให้ (ข้อ 3.5)
3. (ไม่บังคับ แต่แนะนำสำหรับการทดลอง E4 Geometry) **4 มุมจริง**: วาด polygon 4 จุด label = `corners`
   คลิกตามลำดับ **บนซ้าย → บนขวา → ล่างขวา → ล่างซ้าย** ของกระดาษ (มุมตามทิศข้อความ)
   แล้วใส่ **Group ID** ให้เท่ากับ Group ID ของ `stickynote` ใบนั้น (ใส่ตัวเลขใน Group ID ของทั้งสอง shape)
   ถ้าไม่ทำ สคริปต์หา 4 มุมจาก polygon ให้ (`corners_source = auto_*`) ซึ่งพอใช้เมื่อคลิกมุมครบ แต่ไม่ใช่ GT อิสระ

### 3.5 ขอบเขตคอลัมน์จากบอร์ดจริง (board_template)

สเปก REV 3 ห้ามแบ่งภาพเป็น 5 ส่วนเท่ากัน ต้องใช้ขอบเขตจากบอร์ดจริง:
1. เปิดภาพบอร์ดเปล่าใน LabelMe: `labelme data\boards\<ภาพบอร์ดเปล่า>.jpg`
2. วาด polygon (หรือ rectangle) ครอบแต่ละช่องตามเส้นแบ่งจริง ตั้ง label เป็น `Backlog`, `Todo`, `Doing`, `Review`, `Done`
3. File > Save As เป็น `data\board_template.json`

`make_gt.py` ใช้ไฟล์นี้หาช่อง GT ของโน้ตแต่ละใบจากสัดส่วนพื้นที่ mask ในแต่ละช่อง (อยู่ในช่องเดียว ≥ 70% = assigned, น้อยกว่า = ambiguous)
ใบที่ติ๊ก `col_*` เองจะใช้ค่าที่ติ๊กแทน (เปิด preview ดูชื่อช่องที่เขียนไว้ข้างโน้ตทุกใบ)
ภาพบอร์ดเปล่าใน `data\boards` ที่ใช้ทำ synthetic ต้องมีไฟล์ LabelMe ชื่อเดียวกับภาพ (`<ชื่อภาพ>.json`) วาด polygon 4 จุดต่อช่อง
ขอบบน = **ใต้ตัวหัวข้อ** ซ้าย/ขวา = เส้นแบ่ง ขอบล่าง = เหนือรางปากกา (โน้ต synthetic จะอยู่ในกรอบนี้เท่านั้น) ภาพที่ไม่มี json ถูกข้าม

ทำ `label_val` เหมือนกันทุกอย่าง:  `labelme data\label_val --config scripts\ground_truth\labelme_aucc.yaml`

> ใช้ Roboflow แทนได้: export แบบ **YOLOv8 Segmentation** (polygon) วางใน `label_test` และเพิ่ม `conditions.csv`
> (คอลัมน์ `image,condition`) แต่จะไม่มีสีหมึก (`unknown`) จึงวิเคราะห์แยกสีหมึกไม่ได้ แนะนำ LabelMe

### 3.6 ทางเลือก: ตี label ใน Roboflow แทน LabelMe

ใช้ Roboflow ได้ครับ ได้ GT ครบเหมือนกัน (mask, กรอบ, 4 มุม, สีหมึก, ช่องบนบอร์ด) เลือกอย่างใดอย่างหนึ่งพอ

1. **ตั้งชื่อไฟล์ภาพก่อนอัปโหลด** ให้มีสภาพถ่ายอยู่ในชื่อ เช่น `board01_normal_003.jpg`, `board01_lowlight_011.jpg`,
   `board02_shadow_005.jpg`, `board02_bright_002.jpg`, `board03_tilted_014.jpg`, `board03_combined_020.jpg`
   ภาพเบลอให้เติม `_blur` เช่น `board01_normal_blur_007.jpg`
   (หรือจะทำไฟล์ `conditions.csv` คอลัมน์ `image,condition` ใส่ไว้ใน `label_test\` แทนก็ได้)
2. สร้างโปรเจกต์แบบ **Instance Segmentation** แล้วสร้าง class 4 ชื่อ (ชื่อ class = สีหมึกบนโน้ตใบนั้น):
   `ink_blue`, `ink_red`, `ink_black`, `ink_mixed` (เขียนหลายสีในใบเดียว) ถ้ามีโน้ตว่างไม่มีตัวหนังสือ ใช้ `ink_none`
3. วาด **polygon** รอบกระดาษโน้ตทั้งแผ่นทีละใบ (ใช้ Smart Polygon ช่วยได้ แต่ต้องตรวจว่าขอบตรงกระดาษ ไม่กินบอร์ด)
   แล้วเลือก class ตามสีหมึก ไม่ต้องตี 4 มุม สคริปต์หาให้
   **ตีช่องบนบอร์ดทุกภาพ (ภาพถ่ายจริง)**: เพิ่ม class อีก 5 ชื่อ `col_backlog`, `col_todo`, `col_doing`, `col_review`, `col_done`
   แล้ววาดกล่อง/polygon 1 อันต่อช่อง ครอบพื้นที่ใต้หัวข้อระหว่างเส้นแบ่ง (ภาพละ 5 อัน ไม่ถึงนาที)
   เพราะกล้องขยับทุกภาพ กรอบช่องจากภาพบอร์ดเปล่าจึงใช้ตรง ๆ ไม่ได้ ถ้าเส้นแบ่งเอียง ใช้ polygon 4 จุดตามเส้น
   (ไม่ต้องตีก็ได้เฉพาะภาพที่ซ้อนโน้ตบนรูปบอร์ดเปล่า ชื่อ `..._bg<N>_...` หรือกล้องตั้งนิ่งจุดเดียวกับภาพบอร์ดเปล่า + board_template.json)
4. Generate version: **ไม่ใส่ Augmentation**, Preprocessing ให้เหลือแค่ Auto-Orient (**ปิด Resize**) เพื่อให้ได้ภาพขนาดเดิม
   ใส่ทุกภาพไว้ split เดียวก็ได้ (train/valid/test ของ Roboflow ไม่มีผล สคริปต์อ่านทุกโฟลเดอร์)
5. Export เป็น **COCO Segmentation** (ไม่ใช่ YOLO เพราะสคริปต์อ่านสีหมึกจาก COCO เท่านั้น) แล้วแตก zip ไว้ใน
   `AUCC\data\label_test\` (ชุด validation แตกไว้ใน `AUCC\data\label_val\`) แล้วไปข้อ 4 ได้เลย

ลำดับที่สคริปต์ใช้หาช่อง: (1) กรอบ `col_*` ที่ตีในภาพนั้น (2) ภาพชื่อ `bg<N>` ใช้ `data\boards\*_<N>.json` (3) `data\board_template.json` ข้อ 3.5
ภาพที่ตีช่องไม่ครบ 5 ช่องจะถูกแจ้งให้ตรวจ
สคริปต์จะตัดท้ายชื่อที่ Roboflow เติม (`_jpg.rf.xxxx`) ออกให้ ได้ชื่อภาพเดิม เช่น `board01_normal_003`

## 4. สร้าง GT แล้วตรวจ

```
python scripts\ground_truth\make_gt.py
```

- ได้ `data\test_real\` และ `data\real_val\` (images, labels polygon, gt\*.json, notes_gt.csv, test_meta.csv, preview\)
- สคริปต์พิมพ์จำนวนภาพต่อสภาพ สีหมึก และรายการที่ต้องแก้ (ภาพไม่มี flag, เลือกหลายสภาพ, label เป็นกรอบแทน polygon)
- **เปิด `preview\` ดูทุกภาพ**: เส้นเขียว = mask, กรอบแดง = 4 มุม, จุดแดง = มุมบนซ้าย (TL) ต้องอยู่มุมบนซ้ายตามข้อความ
  ถ้าไม่ตรงให้กลับไปแก้ใน LabelMe แล้วรัน make_gt.py ใหม่

## 5. สร้างชุดเทรนแล้วอัปโหลด

```
python scripts\data_pipeline\prepare_experiment.py
```

- `exp_FINAL.yaml` จะใช้ `valid_real` เป็น val (แทน val = train แบบเดิม) และ `test_real` เป็น test
- `test_real\cond_<สภาพ>.txt` ใช้วัดผลแยกสภาพใน notebook เทรน (ช่อง 11)
- สคริปต์ตรวจภาพซ้ำข้ามชุด (MD5) ให้ ถ้าเตือนต้องเอาภาพซ้ำออกก่อนเทรน
- บีบอัด `data\final` เป็น zip อัปโหลด Drive แล้วรัน `train_yolo11s_colab.ipynb` (MODEL = `yolo11s-seg.pt`)

## ไฟล์ GT ที่ได้ (สำหรับ evaluator ขั้นต่อไป)

`gt\<image_id>.json` (พิกัดภาพต้นฉบับ):

```json
{"image_id": "board01_normal_003", "condition": "normal", "blur": false, "board": "board01",
 "pen_brand": "Horse", "allowed_ink_colors": ["blue", "red", "black"],
 "notes": [{"instance_id": "NOTE_001", "bbox_xyxy": [120, 250, 320, 450],
            "corners": [[120,265],[305,250],[320,435],[135,450]], "corners_source": "manual",
            "rotation_deg": -4.6, "note_color": "yellow", "ink_color_gt": "blue",
            "gt_column_id": 2, "gt_column": "Doing", "gt_column_status": "assigned", "gt_column_source": "template",
            "polygon": [[...]], "mask_type": "polygon"}]}
```
