import json, re, sys
NB = "/home/first/DATA/Day3/AUCC/train/evaluate_E1_E4_colab.ipynb"
OUT = sys.argv[1]
S = "/tmp/claude-1000/s/871553669659/scratchpad"
nb = json.load(open(NB, encoding="utf-8"))
cells = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14]
src = ["import matplotlib; matplotlib.use('Agg')\ndisplay = print\n"]
for i in cells:
    s = "".join(nb["cells"][i]["source"])
    s = "\n".join(l for l in s.split("\n") if not l.lstrip().startswith("!"))
    if i == 2:
        s = s.replace('TEST_ZIP = Path("/content/drive/MyDrive/AUCC/test_synth.zip")', 'TEST_ZIP = Path("/home/first/DATA/Day3/AUCC/data/test_real")')
        s = s.replace('DATASET_NAME = "test_synth"', 'DATASET_NAME = "test_real"')
        s = s.replace('TRAIN_DIR = Path("/content/drive/MyDrive/AUCC/train_runs")', f'TRAIN_DIR = Path("{S}/fake_train_runs")')
        s = s.replace('EVAL_DIR  = Path("/content/drive/MyDrive/AUCC/eval_E1_E4")', f'EVAL_DIR  = Path("{S}/eval_real")')
        s = re.sub(r'MODELS = \{.*?\n\}', 'MODELS = {"Mask R-CNN": ("maskrcnn", None), "OpenCV": ("opencv", None)}', s, flags=re.S)
        s = s.replace("MRCNN_WEIGHTS = (max(", 'MRCNN_WEIGHTS = Path("/home/first/DATA/Day3/AUCC/final/seg/weights/best.pth") if True else (max(')
    if i == 3:
        s = s.replace('FALLBACK_TEST = Path("/content/drive/MyDrive/AUCC/test_synth.zip")', 'FALLBACK_TEST = TEST_ZIP')
        s = s.replace('Path("/content/_test")', f'Path("{S}/_test")')
    s = s.replace('"/content/column_assign.py"', f'"{S}/content_ca/column_assign.py"').replace('sys.path.insert(0, "/content")', f'sys.path.insert(0, "{S}/content_ca")')
    src.append(f"print('===== cell {i}', flush=True)\n" + s)
open(OUT, "w", encoding="utf-8").write("\n\n".join(src))
print("ok")
