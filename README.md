# Wall-to-Digital Kanban — Track 1 (Perception)

Code, data and results for the AUCC 2027 paper on turning a photo of a physical
sticky-note Kanban board into a digital card list. The Track 1 pipeline:

1. **Note segmentation** — instance segmentation of every sticky note
   (Mask R-CNN R50-FPN v2, the system model; YOLO11m-seg, GroundingDINO + SAM 2
   and an OpenCV HSV/contour baseline are compared).
2. **Column assignment** — maps each note to a board column from the column
   headers (EasyOCR) and note geometry.
3. **Per-note crop + deskew**, then **OCR** of the handwritten Thai/English text
   with a VLM served through an OpenAI-compatible endpoint (vLLM / llama.cpp).

All text written on the real boards in this dataset was made up for the
experiment; it contains no personal or project data.

## Repository layout

| Path | Contents |
|---|---|
| `final/seg/` | Inference: `aucc_seg.py` (detect → column → crop → `result.json` / `cards.json`), `column_assign.py`, `board_rectify.py` |
| `final/seg/weights/` | `model_config.json` (input size, **confidence threshold 0.9268**). Put `best.pth` here (see *Weights*) |
| `final/ocr/` | `typhoon_ocr.py` (OCR client), `run_ocr.py` (run OCR, CER/WER scoring) |
| `scripts/data_pipeline/` | Synthetic training-data generator (`prepare_experiment.py` runs everything) |
| `scripts/ground_truth/` | `make_gt.py` (LabelMe/COCO labels → test-set GT), labeling guide |
| `train/` | Colab notebooks: train Mask R-CNN, train YOLO11m-seg, evaluation E1–E4 |
| `paper/scripts/` | Scripts that produced the paper's tables (see below) |
| `paper/results/` | Raw outputs behind every number in the paper (per-note CSVs, tables, configs) |
| `config/threshold.json` | Threshold selection record (chosen on `data/val_real`, never on test) |
| `data/test_real/` | Real test set: 23 board photos, 461 notes, 3 lighting conditions |
| `data/test_synth_cond/` | Synthetic test set: 60 images, 929 notes, 6 conditions (built from the warna seed notes, see *Third-party data*) |
| `data/final/train/` | 42 seed sticky-note photos + polygon labels from the third-party [warna](https://universe.roboflow.com/cybersecurity-7fbyz/warna-ur1dj-5ibkv) dataset (CC BY 4.0) |
| `data/final/train_recolor/` | 210 recoloured versions of those 42 photos (modified, CC BY 4.0) |
| `data/val_real/` | Real validation set: 11 photos (used only to choose the threshold) |
| `data/boards/` | Empty board photos + column polygons used by the synthetic generator |
| `data/fonts/` | Thai handwriting fonts (SIL OFL 1.1, see `data/fonts/OFL.txt`) |

Each test set has `images/`, `gt/<image>.json` (per-note polygon mask, box,
4 corners, column, ink colour, condition), `labels/` (YOLO-seg format),
`notes_gt.csv` (one row per note) and `test_meta.csv` (one row per image).

Most inline comments and the sub-folder READMEs are in Thai.

## Installation

Python 3.10–3.12.

```bash
git clone https://github.com/670710127/AUCC_SU_2027.git
cd AUCC_SU_2027
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU, install the matching `torch`/`torchvision` build from pytorch.org first.
`paper/scripts/rescore_threshold.py` needs only the Python standard library.

## Weights

The Mask R-CNN weights (`best.pth`, 184 MB) are larger than GitHub's 100 MB file
limit and are distributed separately:

- **Download:** [best.pth.zip (release v1.0)](https://github.com/670710127/AUCC_SU_2027/releases/download/v1.0/best.pth.zip) (zip of `best.pth`)
- `best.pth` (after unzip): 183,895,165 bytes
- MD5 `5ea783fe94f71ae09dda41ea8cab5b69`
- SHA-256 `010eb7c03145a5039d123407d41143e6ff88b4a721b40199c0f58ad821a8160f`

Place the file at `final/seg/weights/best.pth`, e.g.

```bash
curl -L -o best.pth.zip https://github.com/670710127/AUCC_SU_2027/releases/download/v1.0/best.pth.zip
unzip best.pth.zip -d final/seg/weights/
```

It is read together with `final/seg/weights/model_config.json`.

## Quick start (inference)

```bash
python final/seg/aucc_seg.py --images data/test_real/images --out final/seg/seg_out
# with OCR, after starting an OpenAI-compatible VLM server (see final/ocr/README.md)
python final/seg/aucc_seg.py --images path/to/board.jpg --ocr server --ocr-url http://localhost:8000/v1 --ocr-model <served-name>
```

The default confidence threshold for Mask R-CNN is 0.9268 (from `model_config.json`).

## Reproducing the paper

Run every command from the repository root. Each run writes to
`paper/results/<name>/<timestamp>/`; the folders already in `paper/results/`
are the runs reported in the paper.

| Paper | What | Command | Reported run |
|---|---|---|---|
| Table 1 | Dataset summary | counts from `data/*/test_meta.csv`, `notes_gt.csv` | — |
| Table 2 | Synthetic data parameters | `python scripts/data_pipeline/prepare_experiment.py` (settings at the top of the file) | — |
| Table 4 | E1 segmentation, synthetic test (60 img / 929 notes) | `python paper/scripts/eval_test_real.py --test data/test_synth_cond --name test_synth --maskrcnn final/seg/weights/best.pth --yolo <best.pt> --models maskrcnn,yolo,gdino_sam2,opencv` | `seg_synth_cond_20261213`, `seg_synth_rerun_bestweights_20261218` (same accuracy, L4 timings) |
| Table 5 | E1 segmentation, real test (23 img / 461 notes) | `python paper/scripts/eval_test_real.py --test data/test_real --models maskrcnn,opencv` then `--models yolo,gdino_sam2`, merged with `python paper/scripts/merge_real_results.py <run>` | `seg_test_real_local_20261217`, `seg_test_real_colab_20261218` |
| Table 5 (threshold row) | Mask R-CNN at 0.9268 | `python paper/scripts/rescore_threshold.py` (no GPU, re-scores `note_results.csv`) | `val_threshold/rescore_0.9268.md` |
| Threshold | Choose threshold on validation | `python paper/scripts/val_threshold.py detect` → mark ghosts in `detections.csv` → `python paper/scripts/val_threshold.py pick` | `val_threshold/threshold.json` |
| Tables 6–7 | E2 OCR (20 real notes; by language) | `python final/ocr/run_ocr.py --score <ocr_pred.csv> --gt-text <gt_text.csv>` per model | `ocr_bench_v1/tables/E2_ocr_*.csv`, per-note `ocr_per_note.csv` |
| Table 8 | E5 real test by lighting | produced by the Table 5 runs | `seg_test_real_*/tables/E2_by_condition.*` |
| Figures | Paper figures | `python paper/results/make_figs.py` (needs the generated training data in `data/final/`) | — |

Notes:

- `eval_test_real.py` runs the cells of `train/evaluate_E1_E4_colab.ipynb`
  as a script, so the notebook and the script compute identical metrics.
- YOLO11m-seg weights (`best.pt`) are needed only for the YOLO comparison rows.
- Timings depend on the GPU; the reported runs used a GTX 1650 SUPER (local) and
  Colab T4/L4, as recorded in each run's `experiment_config.json`.
- `paper/scripts/eval_card_e2e.py` and `eval_vlm_board.py` (card-level pipeline
  vs. whole-board VLM baseline) are included; see `paper/scripts/README.md`.

## Training

1. Generate the synthetic training set:
   `python scripts/data_pipeline/prepare_experiment.py` → `data/final/`.
   This needs a folder of seed sticky-note photos with polygon labels in
   `data/original/train/{images,labels}` (YOLO-seg format). The 42 seed photos
   used in the paper are included in `data/final/train/` (from the warna
   dataset, see *Third-party data*); copy them to `data/original/train/` to
   regenerate. The 400 synthetic training boards are not in the repository;
   the generator recreates them.
2. Zip `data/final`, upload to Google Drive and run
   `train/train_maskrcnn_colab.ipynb` (and `train/train_yolo11s_colab.ipynb`).

## Licence

- **Code:** MIT (see `LICENSE`). The MIT licence covers the code only, not the images.
- **Our own images and annotations** (`data/test_real/`, `data/val_real/`, `data/boards/`): CC BY 4.0.
- **Third-party images** (`data/final/train/`, `data/final/train_recolor/`, `data/test_synth_cond/`): CC BY 4.0 from the original authors, see below.
- **Fonts** in `data/fonts/`: SIL Open Font License 1.1 (`data/fonts/OFL.txt`).

## Third-party data

The 42 seed sticky-note photos and their polygon labels come from the
**warna** dataset by the *CyberSecurity* workspace on Roboflow Universe:
https://universe.roboflow.com/cybersecurity-7fbyz/warna-ur1dj-5ibkv ,
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Path | Relation to the original |
|---|---|
| `data/final/train/` | Original photos and labels, unchanged (file names as exported by Roboflow) |
| `data/final/train_recolor/` | **Modified:** note colour changed (5 colours per photo) by the generator in `scripts/data_pipeline/` |
| `data/test_synth_cond/` | **Modified:** notes cut from the photos, augmented and composited onto our own board photos by the generator in `scripts/data_pipeline/` |

The original authors do not endorse this work. Redistribution of these files
must keep this attribution and the CC BY 4.0 licence.

## Citation

```
TODO: add the AUCC 2027 citation after acceptance.
```
