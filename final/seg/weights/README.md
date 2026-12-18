# วางไฟล์ weight ของ Mask R-CNN ที่นี่

ต้องมี 2 ไฟล์คู่กัน (จาก Google Drive `AUCC/train_runs/weights/maskrcnn_r50fpnv2_aug_<ชื่อการทดลอง>/`):

```
final/seg/weights/
 ├─ best.pth            ← weight ของ Mask R-CNN (ไม่ต้องเปลี่ยนชื่อหรือนามสกุล)
 └─ model_config.json   ← ขนาดภาพและ conf ที่ใช้ตอนเทรน
```

- `.pth` ใช้ได้ทุกเครื่อง (Windows / Linux / Colab, มี GPU หรือไม่มีก็ได้) สคริปต์โหลดด้วย `map_location="cpu"` แล้วค่อยย้ายไป GPU ถ้ามี
- สคริปต์ดูจากนามสกุล: `.pth` = Mask R-CNN, `.pt` = YOLO ถ้าเปลี่ยนนามสกุล สคริปต์จะโหลดผิดชนิด
- ไฟล์ใหญ่ (~180 MB) ไม่ควร commit ขึ้น git
