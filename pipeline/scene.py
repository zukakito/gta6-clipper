"""Let the text-only judges "see" a moment: one vision call describes what is on screen in the window.

The clip judge and the quick check run on Groq text models, which ignore images, so until 29 Nov they judged only
the transcript and OCR. Moments that are mostly visual (crash, chase, shootout, police) with little talking were
rated "nothing happens". Now 6 frames from the window are tiled into ONE image (one image = the cheapest vision
call) and a vision model writes a short factual description that both judges read next to the transcript.

Order: Groq vision model(s) from settings -> Gemini (also sees images) -> "" (fail open: judges work as before).
"""
from __future__ import annotations

import base64
import os
import re
import subprocess
from pathlib import Path

import requests

from . import llm
from .common import log

GROQ_CHAT = "https://api.groq.com/openai/v1/chat/completions"
_spent: set[str] = set()   # vision models whose quota is used up this run

PROMPT = """These are {n} frames from a {dur:.0f}-second window of {streamer}'s GTA 6 livestream, in order
left-to-right, top-to-bottom (about every {step:.0f} s). The streamer's webcam may be in a corner.
Describe only what you can actually see, factually and briefly. Do not guess at story or dialogue.
Return JSON only: {{"gameplay": true or false (is this GTA 6 gameplay, not a menu/map/phone/loading/cutscene/other
game), "setting": "max 8 words", "events": ["concrete visible things that happen or change across the frames, e.g.
'car crashes into a truck', 'police car chasing', 'player shooting at a van', 'player falls from a building'; empty
list if nothing notable"], "action": 0-3 (0 calm/idle, 1 normal driving/walking, 2 something notable, 3 intense
action), "summary": "one sentence, max 30 words"}}"""


def _grid(src: Path, start: float, end: float, n: int = 6) -> bytes | None:
    dur = max(1.0, end - start)
    cols = 2
    rows = (n + cols - 1) // cols
    vf = f"fps={n}/{dur:.3f},scale=480:-2,tile={cols}x{rows}"
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(src),
                            "-vf", vf, "-frames:v", "1", "-f", "image2", "-c:v", "mjpeg", "-q:v", "5", "-"],
                           capture_output=True, timeout=120)
    except Exception as e:  # noqa: BLE001
        log.warning("scene: frame grid failed: %s", e)
        return None
    return r.stdout if r.returncode == 0 and r.stdout else None


def _groq(model: str, prompt: str, img: bytes) -> dict | None:
    key = os.environ.get("GROQ_API_KEY")
    if not key or model in _spent:
        return None
    content = [{"type": "text", "text": prompt},
               {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(img).decode()}}]
    try:
        r = requests.post(GROQ_CHAT, headers={"Authorization": f"Bearer {key}"}, timeout=60, json={
            "model": model, "temperature": 0.1, "max_completion_tokens": 600,
            "messages": [{"role": "user", "content": content}]})
    except requests.RequestException as e:
        log.warning("scene: %s request failed: %s", model, str(e)[:200])
        return None
    if r.status_code == 429 and ("per day" in r.text or "TPD" in r.text or "RPD" in r.text):
        log.warning("scene: %s daily quota used up", model)
        _spent.add(model)
        return None
    if r.status_code != 200:
        log.warning("scene: %s returned %s %s", model, r.status_code, r.text[:200])
        return None
    text = re.sub(r"<think>.*?</think>", "", r.json()["choices"][0]["message"].get("content") or "", flags=re.S)
    res = llm._json(text)
    return res if isinstance(res, dict) else None


def describe(src: Path, start: float, end: float, streamer: str, cfg: dict) -> dict:
    """{"text": prompt-ready description or "", plus the raw fields}. Never raises."""
    scfg = cfg.get("scene") or {}
    if not scfg.get("enabled", True):
        return {"text": ""}
    n = int(scfg.get("frames", 6))
    img = _grid(src, start, end, n)
    if not img:
        return {"text": ""}
    dur = end - start
    prompt = PROMPT.format(n=n, dur=dur, streamer=streamer, step=dur / n)
    res, used = None, ""
    for model in scfg.get("models") or ["qwen/qwen3.8-27b"]:
        res = _groq(model, prompt, img)
        if res:
            used = model
            break
    if not res and scfg.get("gemini_fallback", True):
        try:
            out = llm.ask(prompt, want_json=True, temperature=0.1, images=[img], retries=1, providers=["gemini"])
            if isinstance(out, dict):
                res, used = out, "gemini"
        except Exception as e:  # noqa: BLE001
            log.warning("scene: gemini fallback failed: %s", str(e)[:200])
    if not res:
        log.info("scene: no vision model answered - judges stay transcript-only for this moment")
        return {"text": ""}
    events = [str(e)[:80] for e in (res.get("events") or []) if str(e).strip()][:6]
    text = (f"What a vision model saw in {n} frames of this window (approximate - it sees stills, not motion or sound):\n"
            f"- GTA 6 gameplay on screen: {'yes' if res.get('gameplay', True) else 'NO'}\n"
            f"- setting: {str(res.get('setting') or '?')[:80]}\n"
            f"- visible events: {'; '.join(events) or 'nothing notable'}\n"
            f"- action level (0 calm - 3 intense): {res.get('action', '?')}\n"
            f"- summary: {str(res.get('summary') or '')[:220]}")
    log.info("scene (%s): action %s, events: %s", used, res.get("action"), "; ".join(events)[:200])
    return {"text": text, "model": used, **{k: res.get(k) for k in ("gameplay", "action", "events", "summary")}}
