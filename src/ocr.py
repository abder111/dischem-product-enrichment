"""Pack-text transcription of every product image with GLM-OCR (via Ollama), cached per image.

GLM-OCR tends to repeat its transcription until the token limit, so we stream the output and stop as soon as
the text starts repeating.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

from .llm import encode_image


def _repeat_cut(text):
    """Return the text truncated at the first repetition of its opening, or None if no repetition yet."""
    body = text.lstrip()
    if len(body) < 40:
        return None
    sig = body[:40]
    k = body.find(sig, 20)
    if k > 0:
        return body[:k]
    # tail repetition: the last 80 chars were already produced earlier -> repetition began 80 chars ago
    if len(body) > 160:
        tail = body[-80:]
        k = body.find(tail)
        if 0 <= k < len(body) - 80:
            return body[:len(body) - 80]
    return None


def clean_ocr(text):
    text = re.sub(r"```(?:markdown|html|text)?", "", text)
    text = re.sub(r"<[^>]+>", " ", text)  # occasional html tables
    lines, seen = [], set()
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        key = s.lower()
        if key in seen and len(s) > 12:
            continue
        seen.add(key)
        lines.append(s)
    return "\n".join(lines)


def ocr_image(path, base_url="http://localhost:11434", model="glm-ocr", side=1200, max_tokens=900, timeout=300):
    img = encode_image(path, side)
    body = {"model": model, "stream": True, "keep_alive": "60m",
            "options": {"temperature": 0, "seed": 42, "num_predict": max_tokens},
            "messages": [{"role": "user", "content": "Text Recognition:", "images": [img]}]}
    req = urllib.request.Request(base_url + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = ""
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            if not line.strip():
                continue
            chunk = json.loads(line)
            out += chunk.get("message", {}).get("content", "")
            cut = _repeat_cut(out)
            if cut is not None:
                out = cut
                break
            if chunk.get("done"):
                break
    return clean_ocr(out)


def ocr_cached(path, cache_dir, **kw):
    os.makedirs(cache_dir, exist_ok=True)
    cp = os.path.join(cache_dir, os.path.basename(path) + ".txt")
    if os.path.exists(cp):
        with open(cp) as f:
            return f.read()
    last = None
    for _ in range(2):  # one retry
        try:
            txt = ocr_image(path, **kw)
            with open(cp, "w") as f:
                f.write(txt)
            return txt
        except urllib.error.HTTPError as e:
            # Ollama aborts generation when one token repeats from the start: happens on images with no text
            if b"repeat limit" in e.read():
                with open(cp, "w") as f:
                    f.write("")
                return ""
            last = e
            time.sleep(2)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2)
    print(f"[ocr fail] {path}: {last}")
    return ""
