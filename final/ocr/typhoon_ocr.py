# -*- coding: utf-8 -*-
"""
typhoon_ocr.py  —  ขั้น OCR ของ AUCC Track 1: อ่านลายมือบนโน้ตแต่ละใบด้วย Typhoon OCR (รันเอง ไม่ใช้ API ของ Typhoon)

Typhoon OCR เป็น VLM (LLM ที่ดูภาพได้) ของ SCB 10X / typhoon-ai เปิด weights บน Hugging Face (Apache-2.0
+ OpenTyphoon Terms) — ไม่ได้แยกโน้ตเอง จึงรับ "crop ทีละใบ" ที่ final/seg/aucc_seg.py ตัดมาให้

โมเดลที่แนะนำ (ธ.ค. 2026):
    typhoon-ai/typhoon-ocr2-2b        2.2B  (ค่าเริ่มต้น)   GPU >= 6 GB (bf16/fp16) หรือ GGUF Q8_0 ~2.3 GB
    typhoon-ai/typhoon-ocr2-0.8b      0.85B เร็ว/เล็ก        GPU 4 GB ได้
    typhoon-ai/typhoon-ocr2-2b-GGUF   สำหรับ llama.cpp (llama-server) / CPU
    (รุ่นเก่า: typhoon-ocr1.5-2b, typhoon-ocr-3b, typhoon-ocr-7b)

2 วิธีรัน (backend):
  "server"        เรียก OpenAI-compatible server ที่รันเองในเครื่อง/Colab: vLLM, llama-server (llama.cpp), Ollama
                  (ไม่ต้องติดตั้งอะไรเพิ่มฝั่ง client — ใช้ urllib)  ค่าเริ่มต้น http://localhost:8000/v1
  "transformers"  โหลดโมเดลเข้า Python ตรง ๆ (ต้องมี torch + transformers + pillow, ใช้ GPU)

prompt (mode):
  "note"   (ค่าเริ่มต้น) ถามแบบ VQA ตามตัวอย่างลายมือใน model card -> ได้ข้อความล้วน เหมาะกับโน้ตสั้น
  "parse"  prompt แยก layout ของเอกสาร (doc2json) ตามที่ฝึกมา -> รวม text ของทุก element

ใช้แบบ import:
    from typhoon_ocr import TyphoonOCR
    ocr = TyphoonOCR(backend="server", base_url="http://localhost:8000/v1", model="typhoon-ocr2")
    r = ocr.read(crop_rgb)          # {"text": ..., "raw": ..., "ms": ..., "error": None}

ต่อกับ seg:  python final/seg/aucc_seg.py --images ภาพ --ocr server        (ดู final/ocr/README.md)
"""
import base64
import json
import re
import time
import unicodedata
import urllib.error
import urllib.request

import cv2
import numpy as np

# ============================== ค่าตั้งต้น (แก้ได้) ==============================
DEFAULT_MODEL_ID = "typhoon-ai/typhoon-ocr2-2b"     # สำหรับ backend transformers
DEFAULT_SERVED_NAME = "typhoon-ocr2"                 # --served-model-name ของ vLLM / ชื่อโมเดลใน server
DEFAULT_BASE_URL = "http://localhost:8000/v1"        # vLLM = 8000, llama-server มักใช้ 8080, Ollama = 11434/v1
MIN_LONG_SIDE = 1600        # model card: "ภาพที่ด้านยาว < 1600 px ต้องขยายก่อน" (โน้ต crop เล็กกว่านี้เกือบทุกใบ)
PAD_FRAC = 0.04             # เติมขอบสีกระดาษรอบ crop กันตัวอักษรชิดขอบ
MAX_TOKENS_NOTE = 256       # โน้ตสั้น ไม่ต้องยาว (กัน repetition loop)
MAX_TOKENS_PARSE = 2048
TIMEOUT_S = 180

PROMPT_NOTE = ("ข้อความที่เขียนด้วยมือบนกระดาษโน้ตในภาพนี้คืออะไร "
               "ตอบเฉพาะข้อความตามภาพตรง ๆ อย่างกระชับ โดยไม่ใส่คำอธิบายเพิ่มเติม "
               "ถ้าไม่มีข้อความให้ตอบว่า \"\"")
# prompt แยก layout ที่โมเดลถูกฝึกมา (จาก model card ของ typhoon-ocr2-2b ใช้ตามนี้ทุกตัวอักษร)
PROMPT_PARSE = """- Extract layout information from the provided PDF image.
- For each layout element, output its bbox, category, and the text content within the bbox.
- Bbox format: [x1, y1, x2, y2].
- Allowed layout categories: ['header', 'title', 'text', 'figure', 'table', 'formula', 'figure_caption', 'table_caption', 'formula_caption', 'figure_footnote', 'table_footnote', 'page_footnote', 'footer'].
- Text extraction and formatting:
  1) For 'figure', the text field must be an empty string.
  2) For 'formula', format text as LaTeX.
  3) For 'table', format text as HTML.
  4) For all other categories (e.g., text, title), format text as Markdown.
- The output text must be exactly the original text from the image, with no translation or rewriting.
- Sort all layout elements in human reading order.
- Final output must be a single JSON object."""
# ==================================================================================


# ------------------------------------------------------------------ เตรียมภาพ
def prepare_image(rgb, min_long=MIN_LONG_SIDE, pad=PAD_FRAC):
    """crop โน้ต (numpy RGB) -> เติมขอบสีกระดาษ + ขยายให้ด้านยาว >= min_long (ตามที่ model card กำหนด)"""
    rgb = np.ascontiguousarray(rgb[..., :3])
    h, w = rgb.shape[:2]
    if pad and min(h, w) >= 4:
        p = max(1, int(round(pad * max(h, w))))
        paper = np.median(rgb.reshape(-1, 3), axis=0).astype(np.uint8).tolist()
        rgb = cv2.copyMakeBorder(rgb, p, p, p, p, cv2.BORDER_CONSTANT, value=paper)
        h, w = rgb.shape[:2]
    s = min_long / max(h, w)
    if s > 1:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_LANCZOS4)
    return rgb


def to_data_url(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("encode PNG ไม่ได้")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


# ------------------------------------------------------------------ จัดรูปคำตอบ
_EMPTY_ANSWERS = {"", '""', "''", "ไม่มีข้อความ", "ไม่มี", "none", "null", "-", "(ว่าง)", "ว่าง"}


def parse_elements(raw):
    """ผลของ prompt parse: JSON list ใน ```json ... ``` (ตัด element สุดท้ายที่ขาดถ้าโดนตัดที่ token limit)"""
    m = re.search(r"```json\s*\n(.*?)(?:\n```|$)", raw, re.DOTALL)
    text = (m.group(1) if m else raw).strip()
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        cut = text.rfind('{"bbox":')
        try:
            out = json.loads(text[:cut].rstrip().rstrip(",") + "]") if cut > 0 else []
        except json.JSONDecodeError:
            return None
    if isinstance(out, dict):
        out = out.get("elements") or out.get("layout") or [out]
    return out if isinstance(out, list) else None


def clean_text(s):
    """ข้อความดิบจากโมเดล -> ข้อความโน้ต: ตัด code fence / markdown / เครื่องหมายคำพูดรอบข้อความ, รวมช่องว่าง, NFC
    เก็บการขึ้นบรรทัดใหม่ไว้เป็น '\\n' (โน้ตมักเขียนหลายบรรทัด) ส่วนการรวมเป็นบรรทัดเดียวให้ทำตอนใช้งาน"""
    if s is None:
        return ""
    s = s.strip()
    s = re.sub(r"^```[a-zA-Z]*\s*\n?|\n?```$", "", s).strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    s = re.sub(r"^\s{0,3}(#{1,6}\s+|[-*+]\s+|>\s+)", "", s, flags=re.MULTILINE)   # หัวข้อ/bullet ของ markdown
    s = s.replace("**", "").replace("__", "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.splitlines()]
    s = "\n".join(ln for ln in lines if ln)
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'“”":
        s = s[1:-1].strip()
    s = unicodedata.normalize("NFC", s).replace("ํา", "ำ")   # สระอำที่ประกอบจาก ํ + า -> ำ
    return "" if s.lower() in _EMPTY_ANSWERS else s


def text_from_raw(raw, mode):
    if mode == "parse":
        els = parse_elements(raw)
        if els is not None:
            return clean_text("\n".join(str(e.get("text", "")) for e in els
                                        if isinstance(e, dict) and e.get("category") != "figure"))
    return clean_text(raw)


def token_confidence(logprobs):
    """ค่าความมั่นใจรวมของข้อความ 0–1 = ค่าเฉลี่ยเรขาคณิตของความน่าจะเป็นของ token ที่เลือก = exp(mean(logprob))
    (VLM ไม่มีค่า confidence ตรง ๆ แบบ OCR ทั่วไป ค่านี้ใช้เรียงว่าใบไหนน่าสงสัย ไม่ใช่ความแม่นยำที่ calibrate แล้ว)
    ไม่มี logprob (server ไม่รองรับ) -> None"""
    if not logprobs:
        return None
    import math
    return round(math.exp(sum(logprobs) / len(logprobs)), 4)


# ------------------------------------------------------------------ ตัวหลัก
class TyphoonOCR:
    """อ่านข้อความบน crop โน้ต — backend "server" (vLLM / llama-server / Ollama) หรือ "transformers" """

    def __init__(self, backend="server", base_url=DEFAULT_BASE_URL, model=None, mode="note",
                 api_key="EMPTY", max_tokens=None, device_map="auto", dtype=None, timeout=TIMEOUT_S,
                 min_long=MIN_LONG_SIDE, max_pixels=16777216, use_kernels=None):
        if mode not in ("note", "parse"):
            raise ValueError("mode ต้องเป็น note หรือ parse")
        self.backend, self.mode = backend, mode
        self.prompt = PROMPT_NOTE if mode == "note" else PROMPT_PARSE
        self.max_tokens = max_tokens or (MAX_TOKENS_NOTE if mode == "note" else MAX_TOKENS_PARSE)
        self.min_long, self.timeout = min_long, timeout
        if backend == "server":
            self.base_url = base_url.rstrip("/")
            self.model = model or DEFAULT_SERVED_NAME
            self.api_key = api_key
        elif backend == "transformers":
            self._load_transformers(model or DEFAULT_MODEL_ID, device_map, dtype, max_pixels, use_kernels)
        else:
            raise ValueError("backend ต้องเป็น server หรือ transformers")

    # ---- backend: transformers ----
    def _load_transformers(self, model_id, device_map, dtype, max_pixels, use_kernels=None):
        """use_kernels=False: ปิด kernel สำเร็จรูปจาก Hugging Face Hub (ใช้ triton) -> ใช้โค้ด PyTorch ล้วน
        จำเป็นบนเครื่องที่ triton คอมไพล์ไม่ได้ (Windows, Python ไม่มี header) — ช้ากว่าเล็กน้อย"""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if dtype is None:   # GPU รุ่นเก่า (compute < 8.0 เช่น T4, GTX 16xx) ไม่มี bf16 ในตัว -> fp16
            if torch.cuda.is_available():
                dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            else:
                dtype = torch.float32
        self.model = model_id
        self._torch = torch
        kw = {} if use_kernels is None else {"use_kernels": use_kernels}
        self._m = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, device_map=device_map, **kw)
        self._p = AutoProcessor.from_pretrained(model_id)
        self._max_pixels = max_pixels

    def _gen_transformers(self, rgb):
        from PIL import Image
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(rgb)},
                                              {"type": "text", "text": self.prompt}]}]
        kw = dict(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        try:
            inputs = self._p.apply_chat_template(
                msgs, enable_thinking=False,
                processor_kwargs={"images_kwargs": {"min_pixels": 2048, "max_pixels": self._max_pixels}}, **kw)
        except TypeError:   # transformers / โมเดลรุ่นเก่าที่ไม่รับ argument พวกนี้
            inputs = self._p.apply_chat_template(msgs, **kw)
        inputs = inputs.to(self._m.device)
        with self._torch.inference_mode():
            out = self._m.generate(**inputs, max_new_tokens=self.max_tokens, do_sample=False,
                                   output_scores=True, return_dict_in_generate=True)
        gen = out.sequences[0][inputs["input_ids"].shape[1]:]
        # ความมั่นใจ: log-prob ของ token ที่โมเดลเลือก (greedy) ทีละ token -> token_confidence()
        lps = []
        for step, tok in zip(out.scores, gen):
            lp = self._torch.log_softmax(step[0].float(), dim=-1)[tok]
            lps.append(float(lp))
        special = set(getattr(self._p.tokenizer, "all_special_ids", []) or [])
        lps = [lp for lp, tok in zip(lps, gen.tolist()) if tok not in special]
        return self._p.decode(gen, skip_special_tokens=True), lps

    # ---- backend: OpenAI-compatible server ----
    def _gen_server(self, rgb):
        body = {"model": self.model, "temperature": 0.0, "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": to_data_url(rgb)}},
                    {"type": "text", "text": self.prompt}]}],
                "chat_template_kwargs": {"enable_thinking": False}, "logprobs": True}
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                d = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"ต่อ server ไม่ได้ ({self.base_url}): {e.reason} — เปิด vllm serve / llama-server ก่อน") from None
        ch = d["choices"][0]
        lps = [t.get("logprob") for t in ((ch.get("logprobs") or {}).get("content") or [])]
        lps = [float(v) for v in lps if v is not None]           # server บางตัวไม่ส่ง logprobs -> [] (confidence = None)
        return ch["message"].get("content") or "", lps

    def check(self):
        """ทดสอบว่า server พร้อม (backend server) -> รายชื่อโมเดลที่ server มี"""
        if self.backend != "server":
            return [self.model]
        req = urllib.request.Request(self.base_url + "/models", headers={"Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return [m.get("id") for m in json.loads(r.read().decode("utf-8")).get("data", [])]

    def read(self, crop_rgb):
        """crop โน้ต (numpy RGB) -> {"text", "raw", "ms", "error"}"""
        t0 = time.perf_counter()
        if crop_rgb is None or min(crop_rgb.shape[:2]) < 4:
            return {"text": "", "raw": "", "ms": 0.0, "error": "empty_crop", "confidence": None}
        img = prepare_image(crop_rgb, self.min_long)
        try:
            raw, lps = self._gen_server(img) if self.backend == "server" else self._gen_transformers(img)
            err = None
        except Exception as e:                                   # noqa: BLE001 — ใบเดียวพังไม่ให้ทั้ง batch พัง
            raw, lps, err = "", [], f"{type(e).__name__}: {e}"
        return {"text": text_from_raw(raw, self.mode), "raw": raw,
                "ms": round((time.perf_counter() - t0) * 1e3, 1), "error": err,
                "confidence": token_confidence(lps)}

    def info(self):
        return {"engine": "typhoon-ocr", "backend": self.backend, "model": self.model, "mode": self.mode,
                "base_url": getattr(self, "base_url", None), "max_tokens": self.max_tokens,
                "min_long_side": self.min_long}


# ------------------------------------------------------------------ ต่อกับผลของ aucc_seg
def ocr_notes(res, ocr, skip_failed=True, workers=1, progress=True):
    """เติมผล OCR ลงใน res ของ NoteSegmenter.detect()/run() (แก้ dict เดิม):
    n["text"], n["ocr"] = {"ms", "error", "raw"} ; ใบ quality_status = failed -> text None (ไม่อ่าน)"""
    todo = []
    for n in res["notes"]:
        if skip_failed and n.get("quality_status") == "failed":
            n["text"], n["ocr"] = None, {"skipped": "quality_failed"}
        elif n.get("crop") is None:
            n["text"], n["ocr"] = None, {"skipped": "no_crop"}
        else:
            todo.append(n)

    def one(n):
        r = ocr.read(n["crop"])
        n["text"] = r["text"]
        n["ocr"] = {"ms": r["ms"], "error": r["error"], "raw": r["raw"], "confidence": r.get("confidence")}
        return n

    t0 = time.perf_counter()
    if workers > 1 and ocr.backend == "server":           # server (vLLM) รับหลาย request พร้อมกันได้
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))
    else:
        for i, n in enumerate(todo, 1):
            one(n)
            if progress:
                print(f"\r  OCR {i}/{len(todo)}", end="", flush=True)
        if progress and todo:
            print()
    res["ocr"] = {**ocr.info(), "n_read": len(todo),
                  "n_error": sum(1 for n in todo if n["ocr"]["error"]),
                  "total_ms": round((time.perf_counter() - t0) * 1e3, 1)}
    res.setdefault("time_ms", {})["ocr"] = res["ocr"]["total_ms"]
    return res
