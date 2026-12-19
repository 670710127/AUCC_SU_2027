# -*- coding: utf-8 -*-
"""
grid_ocr.py  —  ขั้นอ่านของระบบแบบ "ตาราง": ต่อภาพโน้ตหลายใบเป็นภาพเดียวแล้วให้ VLM อ่านครั้งเดียว

ภาพโน้ตตั้งตรง (crop จาก final/seg/aucc_seg.py) -> ตารางภาพละไม่เกิน K ใบ (ค่าระบบ K = 6)
  แต่ละใบย่อให้ด้านยาว = tile px (448) และมีหมายเลขสีแดงเหนือโน้ต
-> VLM ตอบ JSON [{"id": n, "text": "..."}] -> ข้อความกลับไปผูกกับโน้ตใบเดิม (ตำแหน่ง/คอลัมน์ยังอยู่ครบ)

เหตุผล (บทความ E4, ตารางที่ 9): ใช้ token ขาเข้าน้อยกว่าอ่านทีละใบ ~4.8 เท่า และโน้ตใบอื่นในภาพเดียวกัน
เป็นบริบทช่วยอ่านลายมือที่กำกวม (Gemma 4 31B 4-bit, งบภาพ 560 soft tokens ต่อภาพตาราง)

ใช้:
    from grid_ocr import ocr_notes_grid
    res = seg.detect("board.jpg")
    ocr_notes_grid(res, generate)          # generate(rgb, prompt, max_tokens) -> ข้อความดิบจากโมเดล
    # Gemma 4 31B 4-bit ในเครื่อง (ตั้งค่าเดียวกับบทความ, GPU >= 20 GB):
    #     reader = GemmaGridReader();  ocr_notes_grid(res, reader.generate, clean=gemma_clean)
    # Gemini API (ไม่ต้องมี GPU, ตั้ง GEMINI_API_KEY):
    #     ocr_notes_grid(res, GeminiGridClient().generate, clean=gemma_clean)
    # server แบบ OpenAI-compatible (เช่น vLLM ที่เสิร์ฟ Gemma 4 31B):
    #     ocr_notes_grid(res, server_generate("http://localhost:8000/v1", "gemma4-31b"), clean=gemma_clean)
"""
import json
import math
import re
import time

import cv2
import numpy as np

GRID_K = 6            # โน้ตสูงสุดต่อภาพตาราง
GRID_TILE = 448       # ด้านยาวของโน้ตแต่ละใบในตาราง (px)
GRID_SOFT_TOKENS = 560
GRID_PROMPT = ("ภาพนี้มีกระดาษโน้ตหลายใบ แต่ละใบมีหมายเลขสีแดงอยู่ด้านบน อ่านข้อความที่เขียนด้วยลายมือบนโน้ตแต่ละใบ "
               "ตอบเป็น JSON array เท่านั้น เช่น [{\"id\": 1, \"text\": \"ข้อความ\"}] ให้ครบทุกหมายเลข "
               "ข้อความต้องตรงตามที่เขียนจริงทุกตัวอักษร (ไทยและ/หรืออังกฤษ) ห้ามแปล ห้ามแก้คำ ห้ามอธิบาย ถ้าโน้ตไม่มีข้อความให้ใส่ข้อความว่าง")


def max_tokens_for(n):
    """งบ token คำตอบของภาพตารางที่มี n ใบ"""
    return 64 + 48 * n


def make_grids(crops, k=GRID_K, tile=GRID_TILE):
    """crops (RGB) -> [(ภาพตาราง RGB, [หมายเลขในภาพนี้])]; หมายเลข 1.. ตามลำดับ crops"""
    out = []
    for s in range(0, len(crops), k):
        part = list(enumerate(crops[s:s + k], s + 1))
        cols = math.ceil(math.sqrt(len(part)))
        rows = math.ceil(len(part) / cols)
        lab = int(tile * 0.18)
        cell_w, cell_h = tile + 16, tile + lab + 16
        canvas = np.full((rows * cell_h, cols * cell_w, 3), 255, np.uint8)
        for q, (num, c) in enumerate(part):
            h, w = c.shape[:2]
            f = tile / max(h, w)
            c2 = cv2.resize(c, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            r_, k_ = divmod(q, cols)
            x0, y0 = k_ * cell_w + 8, r_ * cell_h + 8
            cv2.putText(canvas, str(num), (x0, y0 + lab - 10), cv2.FONT_HERSHEY_SIMPLEX, lab / 32, (220, 0, 0), max(2, lab // 14))
            canvas[y0 + lab:y0 + lab + c2.shape[0], x0:x0 + c2.shape[1]] = c2
        out.append((canvas, [n for n, _ in part]))
    return out


def parse_grid(raw, clean=lambda s: s):
    """คำตอบดิบ -> ({หมายเลข: ข้อความ}, parse ได้หรือไม่)"""
    s = re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.M).strip()
    i, j = s.find("["), s.rfind("]")
    try:
        arr = json.loads(s[i:j + 1]) if 0 <= i < j else []
    except json.JSONDecodeError:
        arr = []
    d = {}
    for x in arr:
        if isinstance(x, dict):
            try:
                d[int(x.get("id"))] = clean(str(x.get("text") or ""))
            except (TypeError, ValueError):
                pass
    return d, bool(arr)


def ocr_notes_grid(res, generate, k=GRID_K, tile=GRID_TILE, clean=None, skip_failed=True):
    """เติม n["text"] ให้โน้ตใน res ของ NoteSegmenter.detect() ด้วยการอ่านแบบตาราง (แก้ dict เดิม)
    ใบที่ quality_status = failed -> text None (ไม่อ่าน) เหมือน typhoon_ocr.ocr_notes"""
    if clean is None:
        from typhoon_ocr import clean_text as clean
    todo = []
    for n in res["notes"]:
        if (skip_failed and n.get("quality_status") == "failed") or n.get("crop") is None:
            n["text"], n["ocr"] = None, {"skipped": "quality_failed" if n.get("crop") is not None else "no_crop"}
        else:
            todo.append(n)
    t0 = time.perf_counter()
    n_fail = 0
    for img, nums in make_grids([n["crop"] for n in todo], k, tile):
        raw = generate(img, GRID_PROMPT, max_tokens_for(len(nums)))
        d, ok = parse_grid(raw, clean)
        n_fail += not ok
        for num in nums:
            todo[num - 1]["text"] = d.get(num, "")
            todo[num - 1]["ocr"] = {"mode": "grid", "grid_id": num, "parse_ok": ok}
    res["ocr"] = {"mode": "grid", "k": k, "tile": tile, "n_read": len(todo), "parse_fail": n_fail,
                  "ms": round((time.perf_counter() - t0) * 1e3, 1)}
    return res


_PREAMBLE = re.compile(r"^(ข้อความ(ที่เขียน)?(ในภาพ|บนโน้ต)?(คือ)?|text( on the note)?( is)?|the (handwritten )?text (reads|is))\s*[:：]?\s*",
                       re.IGNORECASE)


def gemma_clean(raw):
    """ทำความสะอาดข้อความจาก Gemma เหมือนการทดลอง (ตัดคำนำ แล้วใช้ typhoon_ocr.clean_text)"""
    from typhoon_ocr import clean_text
    s = (raw or "").strip()
    s = re.sub(r"<\|?channel\|?>.*?<\|?channel\|?>", "", s, flags=re.DOTALL)
    s = _PREAMBLE.sub("", s, count=1)
    return clean_text(s)


class GemmaGridReader:
    """Gemma 4 31B แบบโหลดในเครื่อง (transformers + bitsandbytes 4-bit nf4, compute fp16) งบภาพ 560 soft tokens
    = ตั้งค่าเดียวกับการทดลองในบทความ ใช้ GPU ราว 20 GB"""

    def __init__(self, model="google/gemma-4-31B-it", quant="4bit", soft_tokens=GRID_SOFT_TOKENS, device_map="auto"):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        self._torch, self.model, self.quant, self.soft_tokens = torch, model, quant, soft_tokens
        self._p = AutoProcessor.from_pretrained(model)
        self._p.image_processor.max_soft_tokens = soft_tokens
        kw = {"device_map": device_map}
        if quant in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = (BitsAndBytesConfig(load_in_8bit=True) if quant == "8bit" else
                                         BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                            bnb_4bit_compute_dtype=torch.float16))
            kw["dtype"] = torch.float16
        else:
            kw["dtype"] = torch.bfloat16 if quant == "bf16" else torch.float16
        self._m = AutoModelForMultimodalLM.from_pretrained(model, **kw).eval()

    def generate(self, rgb, prompt, max_tokens):
        from PIL import Image
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(rgb)}, {"type": "text", "text": prompt}]}]
        inputs = self._p.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                             add_generation_prompt=True, enable_thinking=False).to(self._m.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self._m.dtype)
        n = inputs["input_ids"].shape[-1]
        with self._torch.inference_mode():
            out = self._m.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        return self._p.decode(out[0][n:], skip_special_tokens=True)

    def info(self):
        return {"engine": "gemma4-grid", "backend": "transformers", "model": self.model, "quant": self.quant,
                "soft_tokens": self.soft_tokens, "mode": f"grid{GRID_K}", "tile": GRID_TILE}


def server_generate(base_url, model, api_key="EMPTY", timeout=600):
    """generate() สำหรับ server แบบ OpenAI-compatible (vLLM ฯลฯ) — งบภาพตั้งที่ฝั่ง server"""
    import base64
    import urllib.request

    def gen(rgb, prompt, max_tokens):
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
        body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                          {"type": "text", "text": prompt}]}],
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())["choices"][0]["message"]["content"] or ""
    return gen


# ------------------------------------------------------------------ Gemini API (ไม่ต้องมี GPU)
class QuotaExhausted(RuntimeError):
    """โควตาของ Gemini API หมด (เช่น ครบจำนวนครั้งต่อวัน) หรือเรียกซ้ำแล้วยังไม่สำเร็จ"""


class GeminiGridClient:
    """เรียก Gemma 4 31B ผ่าน Gemini API (Google AI Studio) สำหรับอ่านแบบตาราง — ไม่ต้องมี GPU

    ไม่จำประวัติ: ทุกครั้งส่งเพียงภาพตาราง 1 ภาพกับ prompt คงที่ เป็นคำขอใหม่ที่ไม่มีข้อความหรือคำตอบของตาราง/กระดานก่อนหน้า
    ไม่ cache ผล ไม่เขียนภาพหรือคำตอบลงดิสก์ ค่าที่เก็บในตัว object มีแค่เวลาและจำนวน token ของ 60 วินาทีล่าสุด (ไว้คุมโควตา)

    API key อ่านจาก environment variable GEMINI_API_KEY (หรือ GOOGLE_API_KEY) ห้ามใส่ key ลงในโค้ดหรือ commit
    คุมอัตราให้อยู่ในโควตาฟรี (ค่าเริ่มต้น 30 ครั้ง/นาที, 16,000 token/นาที, 14,400 ครั้ง/วัน):
      - เว้นระยะระหว่างครั้ง >= 60/rpm วินาที และรอเมื่อ token ใน 60 วินาทีล่าสุดจะเกิน tpm
      - เจอ 429/500/503 -> รอตาม retryDelay ที่ API บอก (หรือ backoff 2, 4, 8, ... วินาที) แล้วลองใหม่ สูงสุด max_retries ครั้ง
      - เกินจำนวนครั้งต่อวัน หรือลองครบแล้วยังไม่ได้ -> raise QuotaExhausted (หยุดพร้อมข้อความบอกสาเหตุ ไม่สลับไปโมเดลอื่น)
    หมายเหตุ: งบภาพ (soft tokens) ฝั่ง API ตั้งเองไม่ได้ ผลจึงอาจต่างจากการทดลองในบทความ (Gemma ในเครื่อง 4-bit, 560 token)"""

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model="gemma-4-31b-it", api_key=None, rpm=30, tpm=16000, rpd=14400,
                 max_retries=6, timeout=180, verbose=True, thinking_level="minimal", media_resolution=None):
        import os
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError("ไม่พบ API key: ตั้ง environment variable GEMINI_API_KEY ก่อน (ดู อ่านก่อน.md)")
        self.model, self.rpm, self.tpm, self.rpd = model, rpm, tpm, rpd
        self.max_retries, self.timeout, self.verbose = max_retries, timeout, verbose
        # Gemma 4 บน API "คิด" ก่อนตอบโดยค่าเริ่มต้น ซึ่งกินงบ token คำตอบจนได้ข้อความว่างและช้ามาก (วัดจริง ~175 s/ครั้ง)
        # จึงตั้ง thinkingLevel = "minimal" (thinkingBudget และ "low" ใช้กับโมเดลนี้ไม่ได้)
        self.thinking_level, self.media_resolution = thinking_level, media_resolution
        self._last = 0.0
        self._hist = []                   # [(เวลา, token)] ใน 60 วินาทีล่าสุด
        self._est = 1500                  # token ที่คาดต่อครั้ง (ปรับตามที่ใช้จริง)
        self.n_calls, self.tokens_in, self.tokens_out = 0, 0, 0

    def _wait_rate(self):
        gap = 60.0 / self.rpm + 0.1
        while True:
            now = time.time()
            self._hist = [(t, k) for t, k in self._hist if now - t < 60]
            used = sum(k for _, k in self._hist)
            wait = max(self._last + gap - now, 0.0)
            if used + self._est > self.tpm and self._hist:
                wait = max(wait, self._hist[0][0] + 60 - now + 0.1)
            if wait <= 0:
                return
            if self.verbose and wait > 3:
                print(f"  [gemini] รอโควตา {wait:.0f} วินาที", flush=True)
            time.sleep(wait)

    def generate(self, rgb, prompt, max_tokens):
        import base64
        import urllib.error
        import urllib.request
        if self.n_calls >= self.rpd:
            raise QuotaExhausted(f"ครบ {self.rpd} ครั้งต่อวันแล้ว")
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        body = {"contents": [{"role": "user", "parts": [
                    {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(buf.tobytes()).decode()}},
                    {"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": int(max_tokens)}}
        if self.thinking_level:
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        if self.media_resolution:                      # เช่น "MEDIA_RESOLUTION_HIGH"
            body["generationConfig"]["mediaResolution"] = self.media_resolution
        data = json.dumps(body).encode()
        for attempt in range(self.max_retries + 1):
            self._wait_rate()
            self._last = time.time()
            req = urllib.request.Request(self.URL.format(model=self.model), data=data,
                                         headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")
                self._hist.append((time.time(), self._est))
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    if e.code == 429 and ("PerDay" in msg or "per day" in msg.lower()):
                        raise QuotaExhausted("โควตาต่อวันของ Gemini API หมด") from None
                    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', msg)
                    delay = float(m.group(1)) + 1 if m else 2.0 ** (attempt + 1)
                    if self.verbose:
                        print(f"  [gemini] HTTP {e.code} ลองใหม่ใน {delay:.0f} วินาที ({attempt + 1}/{self.max_retries})", flush=True)
                    time.sleep(delay)
                    continue
                if e.code == 429:
                    raise QuotaExhausted(f"Gemini API ปฏิเสธ (429) หลังลอง {attempt + 1} ครั้ง") from None
                raise RuntimeError(f"Gemini API HTTP {e.code}: {msg[:300]}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < self.max_retries:
                    time.sleep(2.0 ** (attempt + 1))
                    continue
                raise QuotaExhausted(f"ต่อ Gemini API ไม่ได้: {e}") from None
            u = out.get("usageMetadata", {})
            tin, tout = int(u.get("promptTokenCount", 0)), int(u.get("candidatesTokenCount", 0))
            self.n_calls += 1
            self.tokens_in += tin
            self.tokens_out += tout
            used = int(u.get("totalTokenCount", tin + tout)) or self._est
            self._hist.append((time.time(), used))
            self._est = max(self._est, used)
            cand = (out.get("candidates") or [{}])[0]
            parts = (cand.get("content") or {}).get("parts") or []
            if self.verbose and cand.get("finishReason") not in (None, "STOP"):
                print(f"  [gemini] คำเตือน: finishReason={cand.get('finishReason')}", flush=True)
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
        raise QuotaExhausted("เรียก Gemini API ไม่สำเร็จ")

    def info(self):
        return {"engine": "gemma4-grid", "backend": "gemini-api", "model": self.model, "mode": f"grid{GRID_K}",
                "thinking_level": self.thinking_level, "media_resolution": self.media_resolution,
                "tile": GRID_TILE, "rpm": self.rpm, "tpm": self.tpm, "rpd": self.rpd,
                "calls": self.n_calls, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out}
