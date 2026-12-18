# -*- coding: utf-8 -*-
"""client เล็ก ๆ สำหรับ server แบบ OpenAI-compatible (vLLM / llama-server / Ollama) ใช้ใน eval_vlm_board.py
รูปแบบ request เหมือน final/ocr/typhoon_ocr.py (temperature 0, ปิด thinking)"""
import base64, json, time, urllib.request

import cv2


def data_url(rgb, max_long=None, quality=92):
    if max_long and max(rgb.shape[:2]) > max_long:
        s = max_long / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, (round(rgb.shape[1] * s), round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def chat(base_url, model, rgb, prompt, max_tokens=4096, timeout=600, api_key="EMPTY", max_long=None):
    body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url(rgb, max_long)}},
                {"type": "text", "text": prompt}]}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    ms = (time.perf_counter() - t0) * 1e3
    return out["choices"][0]["message"]["content"] or "", ms, out.get("usage", {})


def list_models(base_url, api_key="EMPTY", timeout=10):
    req = urllib.request.Request(base_url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return [m["id"] for m in json.loads(r.read().decode()).get("data", [])]
