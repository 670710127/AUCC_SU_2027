# สคริปต์เติมผลที่บทความยังขาด

| ช่องที่ขาดในบทความ | สคริปต์ | ต้องมี |
|---|---|---|
| ตาราง 5, 8: YOLO11m-seg และ GDINO + SAM 2 บนภาพจริง 23 ภาพ | `eval_test_real.py` | GPU, `best.pt` ของ YOLO (อยู่ใน Drive) |
| ผลระดับการ์ด (ตำแหน่ง + คอลัมน์ + ข้อความ) | `eval_card_e2e.py` | GPU, server OCR (Gemma 4 31B), `gt_text.csv` |
| เทียบกับส่งภาพทั้งกระดานให้ VLM อ่าน | `eval_vlm_board.py` | server VLM ตัวเดียวกัน, `gt_text.csv` |
| ข้อความจริงของโน้ต (ใช้กับสองข้อบน) | `make_gt_text_sheet.py` | พิมพ์ข้อความเอง |

ทุกคำสั่งรันจากโฟลเดอร์ `AUCC/` ผลออกที่ `paper/results/<ชื่อ>/<วันเวลา>/` (ตาราง .csv/.md + config + ผลรายใบ)

## 1. YOLO + GDINO/SAM 2 บนภาพจริง (Colab T4) — รันเฉพาะโมเดลที่ยังไม่มีผล

Mask R-CNN กับ OpenCV บนภาพจริงมีผลแล้ว (paper/results/seg_test_real_local_20261217) จึงรันแค่สองตัวที่ขาด:
```
!pip install -q -U ultralytics pycocotools shapely transformers psutil easyocr tabulate
%cd /content/drive/MyDrive/AUCC
!python paper/scripts/eval_test_real.py --test data/test_real \
   --train-dir /content/drive/MyDrive/AUCC/train_runs \
   --models yolo,gdino_sam2 --out paper/results/eval_runs
```
แล้วรวมกับผลเดิม (ต่อแถวตาราง + Wilcoxon เทียบ Mask R-CNN จาก F1 รายภาพ):
```
!python paper/scripts/merge_real_results.py paper/results/eval_runs/<โฟลเดอร์ที่เพิ่งได้>
```
ข้อควรระวัง: เวลา (ms) ของรอบใหม่วัดบน T4 ส่วนรอบเดิมวัดบน GTX 1650 SUPER เทียบกันตรง ๆ ไม่ได้ ในบทความต้องแยกบอก

ระหว่างนี้เช็คด้วยว่า weights ในเครื่องกับใน Drive เป็นไฟล์เดียวกันไหม: `md5sum final/seg/weights/best.pth` เทียบกับ `!md5sum .../final.pth` บน Colab

## 2. ข้อความจริงของโน้ต

```
python3 paper/scripts/make_gt_text_sheet.py
```
ได้ `data/test_real/gt_text.csv` (461 ใบ เติมให้แล้ว 20 ใบจาก OCR benchmark) กับภาพโน้ตใน `data/test_real/gt_text_crops/`
พิมพ์คอลัมน์ `gt_text` (โน้ตว่างพิมพ์ `<blank>`) ภาพไหนครบทุกใบจะถูกใช้วัดผลทันที แนะนำอย่างน้อย normal / bright / low_light อย่างละ 1–2 ภาพ

## 3. ไปป์ไลน์ระดับการ์ด และ 4. VLM ทั้งกระดาน (Colab L4 + vLLM)

เปิด server Gemma 4 31B แบบเดียวกับตอนทำ OCR benchmark แล้ว:
```
python paper/scripts/eval_card_e2e.py  --url http://localhost:8000/v1 --model <ชื่อโมเดลบน server>
python paper/scripts/eval_vlm_board.py --url http://localhost:8000/v1 --model <ชื่อโมเดลบน server>
```
ทั้งสองใช้เกณฑ์ระดับการ์ด 4 ระดับเดียวกัน (พบ / + คอลัมน์ถูก / + CER ≤ 0.1 / + ตรงทุกตัว) จาก `card_metrics.py`
ข้อต่าง: ไปป์ไลน์จับคู่ด้วย mask IoU ≥ 0.5 ส่วน VLM ไม่มีตำแหน่ง จึงจับคู่ด้วยข้อความ (1 − CER ≥ 0.5)
การ normalize ข้อความเหมือน `final/ocr/run_ocr.py` (ตรวจแล้ว: ได้ CER ของ Gemma 4 31B บน 20 ใบ = 3.72% ตรงกับ benchmark)

## 5. เลือก threshold ของ Mask R-CNN จากภาพ validation (รันในเครื่องได้ ไม่ต้องใช้ Colab)

1. ถ่ายภาพกระดานจริงใหม่ 5–10 ภาพ (ห้ามใช้ภาพจากชุดทดสอบ 23 ภาพ) ใส่ไว้ใน `data/val_real/images/`
2. `python paper/scripts/val_threshold.py detect` -> ดูภาพใน `paper/results/val_threshold/review/` แล้วใส่ `x` ในคอลัมน์ `ghost` ของ `detections.csv` ให้กรอบที่ไม่ใช่โน้ต
   (ถ้ามีโน้ตจริงที่ไม่มีกรอบ ใส่จำนวนใน `missed.csv`)
3. `python paper/scripts/val_threshold.py pick` -> `threshold.json`
4. `python paper/scripts/rescore_threshold.py` -> ผลชุดทดสอบภาพจริงที่ threshold ใหม่ (ไม่ต้องรันโมเดลซ้ำ)
