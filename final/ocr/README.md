# AUCC OCR — อ่านลายมือบนโน้ตด้วย Typhoon OCR (รันเอง ไม่ใช้ API)

ขั้นต่อจาก `final\seg\aucc_seg.py`: seg แยกโน้ต → ตัดทีละใบให้ตั้งตรง → **Typhoon OCR อ่านทีละใบ** → `text` ในแต่ละโน้ต + `cards.json`

Typhoon OCR เป็น **VLM** (LLM ที่ดูภาพได้) ของ typhoon-ai (SCB 10X) เปิด weights บน Hugging Face (Apache-2.0 + [OpenTyphoon Terms](https://opentyphoon.ai/tac))
มัน **แยกโน้ตเองไม่ได้** (ไม่คืนพิกัดของแต่ละใบ) จึงต้องส่ง crop ทีละใบที่ seg ตัดมาให้

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| `typhoon_ocr.py` | ตัวอ่าน (`TyphoonOCR`) + `ocr_notes()` ต่อกับผลของ seg |
| `run_ocr.py` | รัน OCR กับ `seg_out` ที่มีแล้ว / กับ crop จาก GT ของชุดทดสอบ / วัด CER-WER |

## เลือกโมเดล

| โมเดล (Hugging Face) | ขนาด | ใช้เมื่อ |
|---|---|---|
| `typhoon-ai/typhoon-ocr2-2b` | 2.2B | **ค่าเริ่มต้น** — GPU ≥ 6–8 GB (Colab T4 ได้) |
| `typhoon-ai/typhoon-ocr2-0.8b` | 0.85B | GPU 4 GB (เช่น GTX 1650) หรืออยากเร็ว |
| `typhoon-ai/typhoon-ocr2-2b-GGUF` | Q8_0 ~2.3 GB | llama.cpp (`llama-server`) / CPU |
| รุ่นเก่า `typhoon-ocr1.5-2b`, `typhoon-ocr-3b`, `typhoon-ocr-7b` | | ใช้เทียบได้ |

## วิธีรัน 1: เปิด server ก่อน แล้วให้ seg ส่งให้อ่าน (แนะนำ เร็วสุด)

เปิด server ในหน้าต่างหนึ่ง (ทางใดทางหนึ่ง):
```bash
# vLLM (Linux/WSL/Colab, GPU)
pip install "vllm>=0.30.0"
vllm serve typhoon-ai/typhoon-ocr2-2b --served-model-name typhoon-ocr2 --max-model-len 40960 \
  --limit-mm-per-prompt '{"image": 1}' --mm-processor-kwargs '{"min_pixels": 2048, "max_pixels": 16777216}' \
  --default-chat-template-kwargs '{"enable_thinking": false}'

# หรือ llama.cpp (Windows ได้ / GPU เล็ก / CPU) -> พอร์ต 8080
llama-server -hf typhoon-ai/typhoon-ocr2-2b-GGUF:Q8_0 --jinja --reasoning off -c 40960 --image-max-tokens 16384 -ngl 999 --port 8080
```
แล้วรัน seg + OCR ในคำสั่งเดียว:
```bat
python final\seg\aucc_seg.py --images ภาพ.jpg --ocr server
python final\seg\aucc_seg.py --images ภาพ.jpg --ocr server --ocr-url http://localhost:8080/v1   (llama-server)
python final\seg\aucc_seg.py --images ภาพ.jpg --rectify-board --ocr server                      (+ rectify บอร์ด)
```

## วิธีรัน 2: ไม่เปิด server โหลดโมเดลเข้า Python ตรง ๆ

```bat
pip install torch transformers accelerate pillow
python final\seg\aucc_seg.py --images ภาพ.jpg --ocr transformers
:: GPU 4 GB:
python final\seg\aucc_seg.py --images ภาพ.jpg --ocr transformers --ocr-model typhoon-ai/typhoon-ocr2-0.8b ^
       --ocr-min-long 1024 --ocr-max-pixels 1100000 --ocr-no-kernels
```
- `--ocr-no-kernels` = ไม่ใช้ kernel สำเร็จรูป (triton) จาก Hub ใช้เมื่อขึ้น error `gcc` / `Python.h` หรือบน Windows — ถูกต้องเท่าเดิมแต่ช้ากว่า
- โมเดลต้องใช้ `transformers` รุ่นใหม่ (รู้จัก `qwen3_5`, ทดสอบกับ 5.27)

## จากโค้ด (import)

```python
import sys
sys.path.insert(0, r"...\AUCC\final\seg"); sys.path.insert(0, r"...\AUCC\final\ocr")
from aucc_seg import NoteSegmenter, to_cards
from typhoon_ocr import TyphoonOCR, ocr_notes

seg = NoteSegmenter(rectify_board=True)
ocr = TyphoonOCR(backend="server", base_url="http://localhost:8000/v1")      # หรือ backend="transformers"
res = seg.detect("board.jpg")
ocr_notes(res, ocr)                       # เติม n["text"] ทุกใบ (ใบ failed ข้าม)
for n in res["notes"]:
    print(n["instance_id"], n["column"], n.get("text"))
cards = to_cards(res)                     # รายการการ์ดแบบย่อ
# หรือ seg.run("board.jpg", "seg_out", ocr=ocr)  -> result.json (มี text) + cards.json + crops
```

## ผลลัพธ์

ใน `seg_out\<ภาพ>\`:
- `result.json` — ทุกโน้ตมี `"text"` (ข้อความ, ขึ้นบรรทัดใหม่เป็น `\n`) และ `"ocr": {"ms", "error", "raw"}`; ใบ `failed` ได้ `text: null`
- `cards.json` — **ร่าง** card list: `id, column, column_id, column_status, text, confidence, bbox_xyxy, quality, crop_path`
  (ยังไม่มีสีกระดาษ / schema ยังไม่ final)

## prompt (`--ocr-mode`)

- `note` (ค่าเริ่มต้น) ถามแบบคำถาม ตามตัวอย่างลายมือใน model card: *"ข้อความที่เขียนด้วยมือบนกระดาษโน้ตในภาพนี้คืออะไร ตอบเฉพาะข้อความตามภาพตรง ๆ …"* → ข้อความล้วน
- `parse` ใช้ prompt แยก layout ของเอกสารที่โมเดลถูกฝึกมา แล้วรวม `text` ของทุก element (ไว้เทียบใน paper)

crop ทุกใบถูกเติมขอบสีกระดาษ 4% และขยายให้ด้านยาว ≥ 1600 px ก่อนส่ง (model card บังคับ: ภาพเล็กอ่านไทยแย่ลงมาก)

## วัดผล OCR (สำหรับ paper — ไม่ต้องมี weights ของ YOLO)

```bat
:: 1) ตัด crop จาก GT polygon + สร้างไฟล์ให้พิมพ์ข้อความจริง (ทำครั้งเดียว ไม่เขียนทับถ้ามีแล้ว)
python final\ocr\run_ocr.py --gt data\test_real --out ocr_eval\test_real --transcribe-sheet
::    เปิด ocr_eval\test_real\transcribe.csv ใน Excel พิมพ์คอลัมน์ gt_text (โน้ตว่างใส่ -)
:: 2) ให้ Typhoon อ่านทุกใบ -> ocr_pred.csv
python final\ocr\run_ocr.py --gt data\test_real --out ocr_eval\test_real --backend server
::    ลองแค่ 10 ใบก่อน: เพิ่ม --limit 10
:: 3) วัดผล -> ocr_scores.csv (CER / WER / exact / blank_ok / ms ต่อใบ แยกภาษา th-en-mixed / สีหมึก / คอลัมน์ / สภาพถ่าย)
python final\ocr\run_ocr.py --score ocr_eval\test_real\ocr_pred.csv --gt-text ocr_eval\test_real\transcribe.csv
```
- อ่านต่อจาก seg ที่รันไว้แล้ว: `python final\ocr\run_ocr.py --seg-out final\seg\seg_out`
- WER ตัดคำไทยด้วย `pythainlp` ถ้าติดตั้งไว้ (`pip install pythainlp`) ไม่งั้นตัดตามช่องว่าง
- เทียบหลายโมเดล: รันข้อ 2 ซ้ำโดยเปลี่ยน `--model` / `--mode` และ `--out` คนละโฟลเดอร์

## ข้อควรระวัง

- VLM อาจ **แต่งข้อความ** เมื่ออ่านไม่ออก (ไม่เหมือน OCR แบบเดิมที่ได้ตัวอักษรเพี้ยน) — ดูคอลัมน์ `blank_ok` และตรวจ `raw`
- โน้ตที่ซ้อนกัน: crop ยังไม่ลบพิกเซลนอก mask ข้อความของใบที่ทับอยู่อาจติดมา
- ใบที่ OCR พัง (`error`) ไม่ทำให้ทั้งภาพพัง: ได้ `text: ""` และ error เก็บไว้ใน `ocr.error`

## ค่าความมั่นใจ (เพิ่ม 16 ธ.ค.)

`ocr.read()` คืน `confidence` 0–1 = ค่าเฉลี่ยเรขาคณิตของความน่าจะเป็นของ token ที่โมเดลเลือก (`exp(mean(logprob))`) ใน `result.json` อยู่ที่ `notes[i].ocr.confidence`
backend `server` ขอ `logprobs` จาก server ถ้า server ไม่ส่งมา ค่าเป็น `null` ใช้เรียงใบที่น่าสงสัย ยังไม่ได้ calibrate
ส่งต่อเป็น card-list.json ได้ด้วย `handoff/track3/tools/export_card_list.py` (ดู `handoff/track3/README.md`)
