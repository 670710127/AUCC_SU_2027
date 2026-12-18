# 10) เลือก weights สุดท้าย: เทียบ best.pth กับ last.pth (และ Mask R-CNN เดิมของ E1 ถ้ามี) บนชุด test
#     ใช้เมื่อ val อิ่มตัว (~1.0) จน best.pth ไปติดที่ epoch แรก ๆ | รันหลังเทรนเสร็จ ไม่เทรนใหม่
#     ต้องรันช่อง 1–6 ก่อน (หรือ Run all: ช่อง 8 จะข้ามการเทรนเพราะมี DONE แล้ว)
#     ตัดสินจากชุด "ภาพจริง" ก่อน (ตัวแรกในรายการที่มี) ถ้าไม่มีภาพจริงเลยค่อยใช้ภาพสังเคราะห์
#     คะแนน = box mAP50-95 + mask mAP50-95 (เท่ากันให้ดู F1 แล้วค่อยเลือกตัวที่เทรนนานกว่า)
# ---- ตั้งค่าของช่องนี้ ----
EXTRA_TESTS = [            # (ชื่อ, zip หรือโฟลเดอร์บน Drive ที่มี images/ + labels/ จาก make_gt.py, เป็นภาพจริงไหม) ไม่มีไฟล์ = ข้าม
    ("test_real",  Path("/content/drive/MyDrive/AUCC/test_real.zip"),  True),
    ("test_synth", Path("/content/drive/MyDrive/AUCC/test_synth.zip"), False),
]
TEST_IN_ZIP_IS_REAL = True # ชุด test ที่อยู่ใน zip เทรน (cfg["test"]) เป็นภาพจริงไหม (prepare_experiment: test_real = จริง)
OLD_E1 = OUT_DIR / "weights" / "maskrcnn_r50fpnv2" / "best.pth"   # ตัวที่ E1 เทรนไว้ (ไว้เทียบ ไม่ถูกเลือกเป็นตัวสุดท้าย)
# --------------------------------------------------------------------------------
dev = "cuda" if torch.cuda.is_available() else "cpu"

def _test_dir(name, src):
    """zip / โฟลเดอร์ -> รายการภาพที่มี label (หาโฟลเดอร์ images ที่มี labels อยู่ข้าง ๆ)"""
    src = Path(src)
    if not src.exists():
        return []
    root = src
    if src.suffix.lower() == ".zip":
        root = Path("/content/_sel") / name; shutil.rmtree(root, ignore_errors=True)
        with zipfile.ZipFile(src) as z:
            z.extractall(root)
    for d in sorted(root.rglob("images")):
        fs = [p for p in list_imgs(d) if lbl_of(p).exists()]
        if fs:
            return fs
    return []

SETS = []
if HAS_TEST:
    SETS.append((f"{Path(cfg['test']).parent.name} (ใน zip เทรน)", TEST_FILES, TEST_IN_ZIP_IS_REAL))
for name, src, real in EXTRA_TESTS:
    fs = _test_dir(name, src)
    if fs and not (HAS_TEST and {p.name for p in fs} == {p.name for p in TEST_FILES}):   # ข้ามถ้าซ้ำกับชุดใน zip
        SETS.append((name, fs, real))
    print(f"{name}: {len(fs)} ภาพ" if fs else f"{name}: ไม่พบ {src} (ข้าม)")
assert SETS, "ไม่มีชุด test เลย: ใส่ path ใน EXTRA_TESTS (zip ของ AUCC\\data\\test_real หรือ test_synth)"
SETS.sort(key=lambda s: not s[2])                     # ภาพจริงก่อน
DECIDE = SETS[0][0]
print("ตัดสินด้วย:", DECIDE, "(ภาพจริง)" if SETS[0][2] else "(!! ไม่มีชุดภาพจริง ใช้ภาพสังเคราะห์แทน)")

def _load_sd(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model" in ck and "state" in ck:      # last.pth = checkpoint เทรนต่อ
        return ck["model"], ck["state"].get("epoch")
    return ck, None

last_state = torch.load(W_DIR / "last.pth", map_location="cpu", weights_only=False)["state"] if (W_DIR / "last.pth").exists() else {}
CANDS = [("best.pth", W_DIR / "best.pth", last_state.get("best_ep")), ("last.pth", W_DIR / "last.pth", last_state.get("epoch"))]
if OLD_E1.exists():
    CANDS.append(("E1 เดิม (อ้างอิง)", OLD_E1, None))

rows = []
for cname, path, ep in CANDS:
    if not path.exists():
        print("ไม่พบ", path); continue
    sd, ep2 = _load_sd(path)
    m = build_model(pretrained=False); m.load_state_dict(sd); m.to(dev).eval()
    for sname, fs, real in SETS:
        r = evaluate(m, fs, dev)
        rows.append({"weights": cname, "epoch": ep2 or ep, "test set": sname, "จริง": real,
                     **{k: r[k] for k in ["box mAP50-95", "mask mAP50-95", "box mAP50", "mask mAP50", "P", "R", "F1",
                                          "Count MAE", "นับถูก %"]}, "score": r["box mAP50-95"] + r["mask mAP50-95"]})
    del m; gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None
SEL = pd.DataFrame(rows)
print(SEL.round(3).to_string(index=False))
SEL.round(4).to_csv(W_DIR / "select_best_vs_last.csv", index=False)

d = SEL[(SEL["test set"] == DECIDE) & ~SEL.weights.str.startswith("E1")].copy()
d["ep"] = d.epoch.fillna(0)
d = d.sort_values(["score", "F1", "ep"], ascending=False)
top = d.iloc[0]
if len(d) > 1 and abs(d.iloc[0].score - d.iloc[1].score) <= 2e-3 and abs(d.iloc[0].F1 - d.iloc[1].F1) <= 2e-3:
    top = d.sort_values("ep", ascending=False).iloc[0]   # เสมอกันจริง -> ตัวที่เทรนนานกว่า
WIN = top.weights
print(f"\nเลือก: {WIN} (epoch {top.epoch}) | {DECIDE}: box+mask mAP50-95 = {top.score:.3f}, F1 {top.F1:.3f}")
for _, o in d.iterrows():
    if o.weights != WIN:
        print(f"  เทียบ {o.weights} (epoch {o.epoch}): {o.score:.3f}, F1 {o.F1:.3f}  ต่าง {top.score - o.score:+.3f}")

# บันทึกตัวที่ชนะเป็น final.pth (state_dict ล้วน) + zip พร้อมใช้: ข้างในชื่อ best.pth วางใน AUCC\final\seg\weights\ ได้เลย
sd, _ = _load_sd(dict((c, p) for c, p, _ in CANDS)[WIN])
torch.save(sd, W_DIR / "final.pth")
(W_DIR / "final_choice.json").write_text(json.dumps({"chosen": WIN, "epoch": None if pd.isna(top.epoch) else int(top.epoch),
    "decided_on": DECIDE, "score_box_mask_mAP50_95": float(top.score), "table": "select_best_vs_last.csv"},
    ensure_ascii=False, indent=1), encoding="utf-8")
FINAL_ZIP = OUT_DIR / f"weights_{RUN_NAME}_final.zip"
with zipfile.ZipFile(FINAL_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(W_DIR / "final.pth", "best.pth")
    for f in ["model_config.json", "final_choice.json", "select_best_vs_last.csv", "train_info.json"]:
        if (W_DIR / f).exists():
            z.write(W_DIR / f, f)
print(f"\nบันทึก {W_DIR / 'final.pth'} และ {FINAL_ZIP}")
print("ใช้ต่อ: แตก zip ไว้ที่ AUCC\\final\\seg\\weights\\ (ได้ best.pth + model_config.json) "
      f"| E1: MODELS[\"Mask R-CNN\"] = (\"maskrcnn\", Path(\"{W_DIR / 'final.pth'}\"))")
