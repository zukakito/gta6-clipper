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

# 7 Dec owner decision: the weapon wheel / inventory / game HUD is allowed when it is brief (<= 3 frames at 2 fps,
# ~1.5 s), not in the first 2 s (cold open + hook) and not over the payoff. Swearing, gore and every other check stay
# as strict as before. The model only reports where the HUD is; _hud_rule() decides.
HUD_ASK_VIDEO = ('list every stretch where one is on screen as "hud_spans": [[start_sec, end_sec], ...] in seconds '
                 'of the Short ([] if never; a single glimpse is [t, t]). Set "payoff_at" to the second of the Short '
                 'where the key moment the hook promises happens.')
HUD_JSON_VIDEO = ('"hud_spans": [[number, number]], "payoff_at": number, "screen_spans": [[number, number]] '
                  '(16 Dec: every stretch, in seconds of the Short, showing a map, menu, phone, loading or black '
                  'screen instead of gameplay; [] if none. Report only - it does not change your verdict)')
HUD_ASK_STILLS = ('list the frames (1 = first/left-most) that show one as "hud_frames" ([] if none).')
HUD_JSON_STILLS = '"hud_frames": [number]'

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
   The main action named in the hook and in the title must be SEEN inside this Short. If it only happened before the
   Short starts (e.g. "crashed his Ferrari" when the car is already crashed in the first frame), or is only talked
   about, set hook_matches false and say which word is not shown. Background facts are fine when they are not the
   main action (e.g. "his stolen Lambo").
2. Is it gameplay (not a map, menu, phone screen, loading or black screen)? If 2 or more
   frames show such a screen, gta_gameplay is false; if 1 does, lower the score by 2. The weapon wheel, inventory
   wheel and other game HUD overlays on top of gameplay are NOT such screens: do not fail or mark down the clip for
   them here, report them in check 6 instead. The footage comes from the
   campaign's own GTA 6 stream or video, so do not judge which GTA game it looks like: never reject or mark down a
   clip because it "looks like GTA V / GTA Online / RP".
3. Is the picture clear enough to follow on a phone (not too dark, tiny or blurry)?
4. Anything unsafe for advertisers (nudity, graphic gore or blood pools, drug references, hitting or insulting
   someone as the punchline)? Does it reveal a story character's death (a spoiler)? Does the WORDING of the hook,
   headline bar or title joke about consent (e.g. "no means...", "won't take no", "no means try harder")?
   Any of these makes brand_safe false. Judge only the wording for this last point: a funny moment where an NPC
   pesters a character who tells it to leave is fine when the text just describes what happens.
   Ordinary game outfits (tank tops, bare arms or back, shorts) are not nudity.
5. Would a stranger scrolling Shorts understand and enjoy it? Score 1-10.
6. Weapon wheel, inventory wheel or other game HUD overlay: {hud_ask} (Owner, 16 Dec: short game pop-up messages
   that are part of the moment - "Engine damaged", "Engine destroyed", "Wasted", "Busted", mission/challenge text,
   wanted stars - are NOT HUD for this check; do not list them. The weapon wheel, inventory, phone and full-screen
   menus/maps still count.) Set "hud_covers_payoff" true if it hides or
   sits on top of the key moment the hook promises. Do not change the verdict or score for it (the pipeline applies
   the rule).

Return JSON only: {{"hook_matches": bool, "gta_gameplay": bool, "clear_picture": bool, "brand_safe": bool,
"score": number, "verdict": "keep" | "reject", "reason": str, {hud_json}, "hud_covers_payoff": bool}}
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
                           frames_note=note, min_score=f"{min_score:g}", hud_ask="{hud_ask}",
                           hud_json="{hud_json}")
    stills_prompt = prompt.replace("{hud_ask}", HUD_ASK_STILLS).replace("{hud_json}", HUD_JSON_STILLS)
    hcfg = rcfg.get("hud") or {}
    # 4 Dec audit: 5 stills missed fast events (a man falling from the sky, a character on fire) and the reviewer
    # rejected true hooks. A video model watches the whole finished Short first; the stills are the fallback.
    vmodels = rcfg.get("video_models") or []
    if vmodels:
        try:
            from .vscout import _ask_video, _encode
            vid = _encode(out, 0, total or 60, fps=2, width=360)
            vprompt = SYSTEM + "\n\n" + prompt.replace("{hud_ask}", HUD_ASK_VIDEO).replace(
                "{hud_json}", HUD_JSON_VIDEO).replace(note, "The finished Short is attached as a video (picture and "
                                                         "audio, 2 frames per second): watch all of it.").replace(
                "If 2 or more frames show such a screen", "If such a screen fills a third of the Short or more").replace(
                "if 1 does, lower the score by 2", "if it is brief, lower the score by 2")
            for vm in vmodels:
                res = _ask_video(vm, vprompt, vid, timeout=180)
                if isinstance(res, dict) and "verdict" in res:
                    out = _finish(res, f"video:{vm}", meta, min_score, _hud_rule(res, "video", [], hcfg))
                    sp = [[round(_num(a), 2), round(_num(b), 2)] for a, b in
                          (x for x in (res.get("screen_spans") or []) if isinstance(x, (list, tuple)) and len(x) == 2)
                          if _num(a) is not None and _num(b) is not None]
                    if sp:
                        out["screen_spans"] = [sorted(x) for x in sp]
                        out.setdefault("payoff_at", _num(res.get("payoff_at")))
                    return out
                log.warning("review: video model %s gave no usable answer - using stills", vm)
        except Exception as e:  # noqa: BLE001
            log.warning("review: video review failed (%s) - using stills", str(e)[:200])
    content = [{"type": "text", "text": stills_prompt}] + [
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
        return _finish(res, model, meta, min_score, _hud_rule(res, "stills", times, hcfg))
    return {"verdict": "unreviewed", "reason": "vision model unavailable"}


def _num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _hud_rule(res: dict, mode: str, times: list[float], cfg: dict) -> dict:
    """Applies the 7 Dec weapon-wheel / HUD rule to what the model reported. Returns {} when no HUD was seen, else
    {"hud_allowed": bool, "hud_reason": str, "hud_seconds"|"hud_frames": ..., "hud_spans"/"payoff_at" (video)}."""
    max_sec = float(cfg.get("max_seconds", 1.5))        # 3 frames at 2 fps
    first = float(cfg.get("first_seconds", 2.0))        # cold open + hook must be clean
    max_stills = int(cfg.get("max_still_frames", 1))    # stills are sparse: 1 frame can hide a longer stretch
    covers = res.get("hud_covers_payoff") is True
    if mode == "video":
        spans = []
        for sp in res.get("hud_spans") or []:
            if isinstance(sp, (list, tuple)) and len(sp) == 2 and _num(sp[0]) is not None and _num(sp[1]) is not None:
                a, b = sorted((max(0.0, _num(sp[0])), max(0.0, _num(sp[1]))))
                spans.append([round(a, 2), round(b, 2)])
        if not spans:
            return {}
        secs = sum(max(b - a, 0.5) for a, b in spans)   # a single glimpse counts as one 2 fps frame
        pay = _num(res.get("payoff_at"))
        if pay is not None and any(a - 0.5 <= pay <= b + 0.5 for a, b in spans):
            covers = True
        info = {"hud_seconds": round(secs, 2), "hud_spans": spans, "payoff_at": pay}
        if any(a < first for a, _ in spans):
            why = f"HUD/weapon wheel in the first {first:g} s"
        elif covers:
            why = "HUD/weapon wheel covers the payoff"
        elif secs > max_sec:
            why = f"HUD/weapon wheel on screen {secs:.1f} s (> {max_sec:g} s)"
        else:
            return {**info, "hud_allowed": True, "hud_reason": f"HUD/weapon wheel {secs:.1f} s, allowed"}
        return {**info, "hud_allowed": False, "hud_reason": why}
    frames = sorted({int(_num(f)) for f in (res.get("hud_frames") or []) if _num(f) is not None
                     and 1 <= int(_num(f)) <= len(times)})
    if not frames:
        return {}
    info = {"hud_frames": frames}
    if any(times[f - 1] < first for f in frames):
        why = f"HUD/weapon wheel in the first {first:g} s"
    elif covers:
        why = "HUD/weapon wheel covers the payoff"
    elif len(frames) > max_stills:
        why = f"HUD/weapon wheel in {len(frames)} review frames (> {max_stills})"
    else:
        return {**info, "hud_allowed": True, "hud_reason": f"HUD/weapon wheel in {len(frames)} frame, allowed"}
    return {**info, "hud_allowed": False, "hud_reason": why}


def _finish(res: dict, model: str, meta: dict, min_score: float, hud: dict | None = None) -> dict:
    score = _num(res.get("score"), 0.0)
    failed = [k for k in ("hook_matches", "gta_gameplay", "clear_picture", "brand_safe") if res.get(k) is False]
    if hud:
        res.update(hud)
        if not hud["hud_allowed"]:
            failed.append("hud")
            res["reason"] = (res.get("reason") or "") + f" [{hud['hud_reason']}]"
    if failed or score < min_score:
        res["verdict"] = "reject"
        res["reason"] = (res.get("reason") or "") + (f" [failed: {', '.join(failed)}]" if failed else "") + \
            (f" [score {score:g} < {min_score:g}]" if score < min_score else "")
    res["model"] = model
    log.info("review: %s -> %s (score %s): %s", meta.get("title"), res["verdict"], res.get("score"),
             str(res.get("reason"))[:200])
    return res
