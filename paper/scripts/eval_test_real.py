# -*- coding: utf-8 -*-
"""ประเมิน E1/E3/E5 บนชุดทดสอบภาพจริง (test_real) ด้วยโค้ดเดียวกับ train/evaluate_E1_E4_colab.ipynb

สคริปต์นี้ดึงช่องโค้ดจาก notebook ประเมินเดิมมารันตรง ๆ (ไม่เขียน evaluator ใหม่) แค่เปลี่ยน path / รายชื่อโมเดล
ตัวเลขที่ได้จึงเทียบกับผลเดิมใน paper/results/ ได้ทันที

ใช้เติมช่องที่ยังขาดในบทความ (ตารางที่ 5 และ 8):
  - GDINO+SAM2 (zero-shot) บนภาพจริง        -> --models maskrcnn,gdino_sam2,opencv
  - YOLO11m-seg บนภาพจริง (ต้องมี best.pt)   -> --models maskrcnn,yolo,gdino_sam2,opencv --yolo .../best.pt
ใส่ Mask R-CNN ไว้ทุกครั้ง: ตาราง Wilcoxon ใช้ Mask R-CNN เป็นตัวอ้างอิง และเวลาของทุกโมเดลจะวัดบน GPU เดียวกัน

ตัวอย่าง (Colab, GPU T4):
  !pip install -q -U ultralytics pycocotools shapely transformers psutil easyocr
  !python /content/drive/MyDrive/AUCC/paper/scripts/eval_test_real.py \
      --notebook /content/drive/MyDrive/AUCC/train/evaluate_E1_E4_colab.ipynb \
      --test /content/drive/MyDrive/AUCC/test_real.zip \
      --train-dir /content/drive/MyDrive/AUCC/train_runs \
      --models maskrcnn,yolo,gdino_sam2,opencv \
      --out /content/drive/MyDrive/AUCC/eval_E1_E4

ตัวอย่าง (เครื่องนี้, GTX 1650 4 GB — GDINO-tiny + SAM2.1-b ใช้ราว 2.6 GB บน T4 น่าจะพอ):
  python paper/scripts/eval_test_real.py --models maskrcnn,gdino_sam2,opencv

ครั้งแรกจะดาวน์โหลด IDEA-Research/grounding-dino-tiny (Hugging Face) และ sam2.1_b.pt (ultralytics) ให้เอง
ผลออกที่ <out>/<YYYYmmdd_HHMM>_test_real/ : tables/*.csv|md|tex, figures/, image_results.csv, note_results.csv, experiment_config.json
"""
import argparse, json, re, sys, tempfile
from pathlib import Path

AUCC = Path(__file__).resolve().parents[2]          # .../AUCC
KINDS = {"maskrcnn": ("Mask R-CNN", "maskrcnn"), "yolo": ("YOLO11m-seg", "yolo"),
         "gdino_sam2": ("GDINO+SAM2", "gdino_sam2"), "opencv": ("OpenCV", "opencv")}

ap = argparse.ArgumentParser()
ap.add_argument("--notebook", default=str(AUCC / "train/evaluate_E1_E4_colab.ipynb"))
ap.add_argument("--test", default=str(AUCC / "data/test_real"), help="โฟลเดอร์หรือ zip ที่มี images/ + gt/*.json")
ap.add_argument("--name", default="test_real")
ap.add_argument("--models", default="maskrcnn,gdino_sam2,opencv")
ap.add_argument("--maskrcnn", default=None, help="final.pth/best.pth ของ Mask R-CNN (ไม่ใส่ = ใช้ final/seg/weights/best.pth ถ้ามี ไม่งั้นให้ notebook หาเองใน --train-dir)")
ap.add_argument("--yolo", default=None, help="best.pt ของ YOLO11m-seg (ไม่ใส่ = ให้ notebook หาเองใน --train-dir)")
ap.add_argument("--train-dir", default=None, help="โฟลเดอร์ train_runs ใน Drive (ให้ notebook หา weights YOLO เอง)")
ap.add_argument("--out", default=str(AUCC / "paper/results/eval_runs"))
ap.add_argument("--work", default=None, help="โฟลเดอร์ชั่วคราว (แตก zip / column_assign.py)")
ap.add_argument("--dry", action="store_true", help="สร้างไฟล์ .py ที่จะรันอย่างเดียว ไม่รัน")
a = ap.parse_args()

models = [m.strip() for m in a.models.split(",") if m.strip()]
bad = [m for m in models if m not in KINDS]
assert not bad, f"ไม่รู้จักโมเดล {bad} (ใช้ได้: {', '.join(KINDS)})"
if "yolo" in models:
    assert (a.yolo and Path(a.yolo).exists()) or a.train_dir, "ใส่ --yolo (best.pt ของ YOLO11m-seg) หรือ --train-dir"
if a.maskrcnn is None and not a.train_dir and (AUCC / "final/seg/weights/best.pth").exists():
    a.maskrcnn = str(AUCC / "final/seg/weights/best.pth")
if "maskrcnn" in models:
    assert (a.maskrcnn and Path(a.maskrcnn).exists()) or a.train_dir, f"ไม่พบ weights Mask R-CNN ({a.maskrcnn}) ใส่ --maskrcnn หรือ --train-dir"
assert Path(a.test).exists(), f"ไม่พบชุดทดสอบ {a.test}"

work = Path(a.work or tempfile.mkdtemp(prefix="aucc_eval_"))
(work / "ca").mkdir(parents=True, exist_ok=True)
(work / "train_runs" / "weights").mkdir(parents=True, exist_ok=True)
Path(a.out).mkdir(parents=True, exist_ok=True)

model_dict = "{" + ", ".join(
    f'"{KINDS[m][0]}": ("{KINDS[m][1]}", ' + ((f'Path(r"{a.yolo}")' if a.yolo else 'find_weights("yolo11m-seg")') if m == "yolo" else "None") + ")" for m in models) + "}"

nb = json.load(open(a.notebook, encoding="utf-8"))
need = {"# 2) ตั้งค่า": 2, "# 3) โหลดชุดทดสอบ": 3, "# 4) Model Adapter": 4, "# 4b) Mask R-CNN": 5, "# 5) Pipeline": 6,
        "# 6) Evaluator": 7, "# 7) รัน E1": 8, "# 8) ตาราง E1": 9, "# 9) E2 robustness": 10, "# 11) E4 geometry": 12,
        "# 13) Column Assignment": 14}
idx = {}
for i, c in enumerate(nb["cells"]):
    s = "".join(c["source"]).lstrip()
    for k in need:
        if s.startswith(k):
            idx[k] = i
missing = [k for k in need if k not in idx]
assert not missing, f"notebook ไม่มีช่อง {missing} (เวอร์ชันไม่ตรงกับที่สคริปต์นี้เขียนไว้)"
if "yolo" in models:   # E3 (CLAHE/gamma) ใช้เฉพาะ YOLO
    for i, c in enumerate(nb["cells"]):
        if "".join(c["source"]).lstrip().startswith("# 10) E3"):
            idx["# 10) E3"] = i

code = ["import matplotlib; matplotlib.use('Agg')\ndisplay = print\n"]
for key in sorted(idx, key=lambda k: idx[k]):
    s = "".join(nb["cells"][idx[key]]["source"])
    s = "\n".join(l for l in s.split("\n") if not l.lstrip().startswith("!"))
    if key.startswith("# 2)"):
        s = re.sub(r'^TEST_ZIP = .*$', f'TEST_ZIP = Path(r"{a.test}")', s, count=1, flags=re.M)
        s = re.sub(r'^TEST_DIR = .*$', 'TEST_DIR = None', s, count=1, flags=re.M)
        s = re.sub(r'^DATASET_NAME = .*$', f'DATASET_NAME = "{a.name}"', s, count=1, flags=re.M)
        s = re.sub(r'^TRAIN_DIR = .*$', f'TRAIN_DIR = Path(r"{a.train_dir or work / "train_runs"}")', s, count=1, flags=re.M)
        s = re.sub(r'^EVAL_DIR  = .*$', f'EVAL_DIR  = Path(r"{a.out}")', s, count=1, flags=re.M)
        s, n = re.subn(r'^MODELS = \{.*?\n\}', f'MODELS = {model_dict}', s, count=1, flags=re.S | re.M)
        assert n == 1, "หา MODELS ในช่อง 2 ไม่เจอ"
        if a.maskrcnn:
            s, n = re.subn(r'^MRCNN_WEIGHTS = \(', f'MRCNN_WEIGHTS = Path(r"{a.maskrcnn}") if True else (', s, count=1, flags=re.M)
            assert n == 1, "หา MRCNN_WEIGHTS ในช่อง 2 ไม่เจอ"
    if key.startswith("# 3)"):
        s = re.sub(r'^FALLBACK_TEST = .*$', 'FALLBACK_TEST = TEST_ZIP', s, count=1, flags=re.M)
        s = s.replace('Path("/content/_test")', f'Path(r"{work / "_test"}")')
    s = s.replace('"/content/column_assign.py"', f'r"{work / "ca" / "column_assign.py"}"')
    s = s.replace('sys.path.insert(0, "/content")', f'sys.path.insert(0, r"{work / "ca"}")')
    code.append(f"print('===== {key}', flush=True)\n" + s)

run_py = work / "eval_generated.py"
run_py.write_text("\n\n".join(code), encoding="utf-8")
print("โมเดล:", ", ".join(KINDS[m][0] for m in models))
print("ชุดทดสอบ:", a.test)
print("โค้ดที่จะรัน:", run_py)
if a.dry:
    sys.exit(0)
g = {"__name__": "__main__", "__file__": str(run_py)}
exec(compile(run_py.read_text(encoding="utf-8"), str(run_py), "exec"), g)
run_dir = g.get("RUN_DIR")
if run_dir:
    (Path(run_dir) / "eval_generated.py").write_text(run_py.read_text(encoding="utf-8"), encoding="utf-8")
    print("\nเสร็จ ผลอยู่ที่", run_dir)
    print("ตารางที่ใช้ในบทความ: tables/E1_model_comparison.md, E1_wilcoxon.md, E2_by_condition.md (=E5), column_end_to_end.md, E4_corners_quality.md")
