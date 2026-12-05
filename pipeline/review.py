"""Final reviewer: a vision model looks at frames of the RENDERED Short (hook and captions burned in) and checks
that the hook/title match what is actually on screen. This catches the mistakes a text-only judge can't see:
hooks about things that never appear, map/menu/loading stretches, dark or unreadable footage, non-GTA games.

Uses a vision model on Groq (same GROQ_API_KEY), then the OpenRouter models in settings `review.openrouter_models`
(OPENROUTER_API_KEY) when Groq errors or is out of quota. Groq's qwen takes at most 3 images, so more frames are
tiled side by side into one image (3 Dec: 5 separate frames got a 400 and every clip went out unreviewed). Fails open: if the model is unavailable or out of quota the
clip is kept and marked "unreviewed", because every clip is still checked by hand before publishing.
"""
from __future__ import annotations

import base64
import os
import re
import subprocess
import tempfile
from pathlib import Path

import requests

from .common import log
from .llm import _json

GROQ_CHAT = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_CHAT = "https://openrouter.ai/api/v1/chat/completions"
MAX_IMAGES = 3   # Groq vision models refuse more than 3 images per request

SYSTEM = """You are the final quality reviewer for a YouTube Shorts channel that posts authorised GTA 6 livestream
clips for paid clipping campaigns. You see frames from the finished vertical Short (the hook text and captions are
burned in). Campaign reviewers reject misleading or weak clips, so be strict and honest."""

PROMPT = """Streamer: {streamer}
Hook shown on screen: {hook}
Title: {title}
What the editor says happens: {what}
Transcript of the cut: {transcript}

{frames_note}
Check:
1. Does what you see support the hook and title? (e.g. a hook about a tank, a heist, an explosion or a win needs
   that to be visible or clearly happening; walking or driving around does not support it.)
2. Is it gameplay (not a map, menu, inventory/weapon wheel, phone screen, loading or black screen)? If 2 or more
   frames show such a screen, gta_gameplay is false; if 1 does, lower the score by 2. The footage comes from the
   campaign's own GTA 6 stream or video, so do not judge which GTA game it looks like: never reject or mark down a
   clip because it "looks like GTA V / GTA Online / RP".
3. Is the picture clear enough to follow on a phone (not too dark, tiny or blurry)?
4. Anything unsafe for advertisers (nudity, graphic gore or blood pools, drug references, hitting or insulting
   someone as the punchline)? Does it reveal a story character's death (a spoiler)? Either makes brand_safe false.
   Ordinary game outfits (tank tops, bare arms or back, shorts) are not nudity.
5. Would a stranger scrolling Shorts understand and enjoy it? Score 1-10.

Return JSON only: {{"hook_matches": bool, "gta_gameplay": bool, "clear_picture": bool, "brand_safe": bool,
"score": number, "verdict": "keep" | "reject", "reason": str}}
Use verdict "reject" if any check fails or the score is below {min_score}."""


def _frames(path: Path, n: int) -> tuple[list[bytes], list[float]]:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    dur = float(r.stdout.strip() or 0)
    times = [dur * (i + 1) / (n + 1) for i in range(n)]
    out = []
    for t in times:
        p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
                            "-vf", "scale=432:-2", "-f", "image2", "-c:v", "mjpeg", "-q:v", "5", "-"],
                           capture_output=True, timeout=60)
        if p.returncode == 0 and p.stdout:
            out.append(p.stdout)
    return out, times


def _tile(imgs: list[bytes]) -> bytes | None:
    """Put the frames side by side (left to right = earliest to latest) in one JPEG."""
    with tempfile.TemporaryDirectory() as d:
        ins = []
        for i, b in enumerate(imgs):
            p = Path(d) / f"f{i}.jpg"
            p.write_bytes(b)
            ins += ["-i", str(p)]
        chains = "".join(f"[{i}:v]scale=288:-2,setsar=1[v{i}];" for i in range(len(imgs)))
        fc = chains + "".join(f"[v{i}]" for i in range(len(imgs))) + f"hstack=inputs={len(imgs)}[out]"
        r = subprocess.run(["ffmpeg", "-v", "error", *ins, "-filter_complex", fc, "-map", "[out]", "-frames:v", "1",
                            "-f", "image2", "-c:v", "mjpeg", "-q:v", "4", "-"], capture_output=True, timeout=60)
        return r.stdout if r.returncode == 0 and r.stdout else None


def _words_text(words: list[dict], start: float, end: float) -> str:
    return " ".join(w["w"] for w in words if start - 0.5 <= w["s"] <= end + 0.5)[:1500] or "(no speech)"


def review_clip(out: Path, meta: dict, words: list[dict], streamer: str, rcfg: dict) -> dict:
    """Returns {"verdict": "keep"|"reject"|"unreviewed", "reason": str, ...}."""
    if not rcfg.get("enabled", True):
        return {"verdict": "unreviewed", "reason": "review disabled"}
    key = os.environ.get("GROQ_API_KEY")
    if not key and not os.environ.get("OPENROUTER_API_KEY"):
        return {"verdict": "unreviewed", "reason": "no GROQ_API_KEY or OPENROUTER_API_KEY"}
    n = int(rcfg.get("frames", 3))
    min_score = float(rcfg.get("min_score", 6))
    imgs, times = _frames(out, n)
    if not imgs:
        return {"verdict": "unreviewed", "reason": "could not grab frames"}
    total = times[-1] * (n + 1) / n if times else 0
    when = ", ".join(f"{t:.0f}s" for t in times) + (f" (of {total:.0f}s)" if total else "")
    if len(imgs) > MAX_IMAGES:
        tiled = _tile(imgs)
        if tiled:
            note = (f"The attached image shows {len(imgs)} frames side by side, left to right, taken at {when} of the "
                    "Short. Judge each panel separately.")
            imgs = [tiled]
        else:   # tiling failed: send 3 evenly spread frames rather than none
            keep = [round(i * (len(imgs) - 1) / (MAX_IMAGES - 1)) for i in range(MAX_IMAGES)]
            imgs, times = [imgs[i] for i in keep], [times[i] for i in keep]
            when = ", ".join(f"{t:.0f}s" for t in times) + (f" (of {total:.0f}s)" if total else "")
            note = f"The {len(imgs)} attached frames are taken at {when} of the Short."
    else:
        note = f"The {len(imgs)} attached frames are taken at {when} of the Short."
    prompt = PROMPT.format(streamer=streamer, hook=meta.get("hook", ""), title=meta.get("title", ""),
                           what=meta.get("what_happens") or "(not given)",
                           transcript=_words_text(words, meta.get("start", 0), meta.get("end", 1e9)),
                           frames_note=note, min_score=f"{min_score:g}")
    # 4 Dec audit: 5 stills missed fast events (a man falling from the sky, a character on fire) and the reviewer
    # rejected true hooks. A video model watches the whole finished Short first; the stills are the fallback.
    vmodels = rcfg.get("video_models") or []
    if vmodels:
        try:
            from .vscout import _ask_video, _encode
            vid = _encode(out, 0, total or 60, fps=2, width=360)
            vprompt = SYSTEM + "\n\n" + prompt.replace(note, "The finished Short is attached as a video (picture and "
                                                         "audio, 2 frames per second): watch all of it.").replace(
                "If 2 or more frames show such a screen", "If such a screen fills a third of the Short or more").replace(
                "if 1 does, lower the score by 2", "if it is brief, lower the score by 2")
            for vm in vmodels:
                res = _ask_video(vm, vprompt, vid, timeout=180)
                if isinstance(res, dict) and "verdict" in res:
                    return _finish(res, f"video:{vm}", meta, min_score)
                log.warning("review: video model %s gave no usable answer - using stills", vm)
        except Exception as e:  # noqa: BLE001
            log.warning("review: video review failed (%s) - using stills", str(e)[:200])
    content = [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
        for b in imgs]
    targets = [] if not key else [(GROQ_CHAT, key, m) for m in (rcfg.get("models") or ["qwen/qwen3.8-27b"])]
    or_key = os.environ.get("OPENROUTER_API_KEY")
    if or_key:
        targets += [(OPENROUTER_CHAT, or_key, m) for m in (rcfg.get("openrouter_models") or [])]
    for url, api_key, model in targets:
        try:
            r = requests.post(url, headers={"Authorization": f"Bearer {api_key}", "X-Title": "gta6-clipper"}, timeout=90,
                              json={"model": model, "temperature": 0.2, "max_tokens": 1500,
                                    "messages": [{"role": "system", "content": SYSTEM},
                                                 {"role": "user", "content": content}]})
        except requests.RequestException as e:
            log.warning("review: %s request failed: %s", model, str(e)[:200])
            continue
        if r.status_code != 200:
            log.warning("review: %s returned %s %s", model, r.status_code, r.text[:300])
            continue
        text = r.json()["choices"][0]["message"].get("content") or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        res = _json(text)
        if not isinstance(res, dict) or "verdict" not in res:
            log.warning("review: %s gave no usable JSON: %s", model, text[:200])
            continue
        return _finish(res, model, meta, min_score)
    return {"verdict": "unreviewed", "reason": "vision model unavailable"}


def _finish(res: dict, model: str, meta: dict, min_score: float) -> dict:
    try:
        score = float(res.get("score"))
    except (TypeError, ValueError):
        score = 0.0
    failed = [k for k in ("hook_matches", "gta_gameplay", "clear_picture", "brand_safe") if res.get(k) is False]
    if failed or score < min_score:
        res["verdict"] = "reject"
        res["reason"] = (res.get("reason") or "") + (f" [failed: {', '.join(failed)}]" if failed else "") + \
            (f" [score {score:g} < {min_score:g}]" if score < min_score else "")
    res["model"] = model
    log.info("review: %s -> %s (score %s): %s", meta.get("title"), res["verdict"], res.get("score"),
             str(res.get("reason"))[:200])
    return res
