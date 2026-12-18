# -*- coding: utf-8 -*-
"""
ตัวอย่างสคริปต์ OCR ที่เรียกใช้ aucc_seg.py  (แก้ฟังก์ชัน read_text() ให้เป็น OCR ของคุณ)

    python example_ocr_call.py ภาพบอร์ด.jpg
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # ให้ import aucc_seg ได้แม้รันจากโฟลเดอร์อื่น
from aucc_seg import NoteSegmenter                              # noqa: E402


def read_text(crop_rgb):
    """ใส่ OCR ของคุณตรงนี้: รับภาพโน้ต (numpy RGB) -> คืนข้อความ"""
    h, w = crop_rgb.shape[:2]
    return f"<ยังไม่ได้ใส่ OCR: ภาพ {w}x{h}>"


def main():
    image = sys.argv[1] if len(sys.argv) > 1 else "board.jpg"
    seg = NoteSegmenter()                  # โหลด best.pt ครั้งเดียว (ใส่ path ได้: NoteSegmenter("weights/best.pt"))
    res = seg.detect(image)                # ไม่เขียนไฟล์ ; ถ้าอยากได้ไฟล์ใช้ seg.run(image, "seg_out")
    print(f"เจอโน้ต {res['n_notes']} ใบ, หาช่อง: {res['columns']['status']}")
    for n in res["notes"]:
        if n["quality_status"] == "failed":            # ใบที่ซ้ำ/เล็กเกินไป ข้ามได้
            continue
        text = read_text(n["crop"])
        print(n["instance_id"], n["column"], n["bbox_xyxy"], "->", text)


if __name__ == "__main__":
    main()
