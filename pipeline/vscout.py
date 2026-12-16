"""Visual scout (4 Dec): find moments from what HAPPENS ON SCREEN, not only from what the streamer says.

Owner, 4 Dec: the transcript scout's picks (a radio joke, "why am I diving") were weak - "not good detection of
moments (real video moments, not only based on what streamer says)". Two detectors, tested side by side by
`vbench` on a stretch with known competitor hits before one of them goes into the pipeline:

A. cheap: free on-screen signals from a low-res copy of the stream (sudden motion / camera shake, the grey WASTED
   screen, loudness spikes) pick ~6 spots per 30 min; a cheap video model watches a 40 s clip of each spot.
B. watcher: a video model (Gemini via OpenRouter) watches the whole stretch in 5-minute pieces (1 fps + audio) and
   lists the moments a top clipper would cut.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import requests

from .common import WORK, log
from .llm import _json

OPENROUTER_CHAT = "https://openrouter.ai/api/v1/chat/completions"

WATCH_PROMPT = """You are the best clipper on a team that cuts {streamer}'s GTA 6 livestream into YouTube Shorts.
This video is {mins:.0f} minutes of the stream (the stream picture with {streamer}'s webcam, and his audio).
Watch it the way a clipper does and list the moments that would make a Short people watch to the end and share.

What wins (other clippers' most-viewed Shorts of this stream): something absurd or crazy HAPPENING ON SCREEN - a
vehicle flying off a broken bridge, getting taken out by a dog, an alligator attack, a wild crash or ragdoll, a weird
NPC, a physics glitch, a heist going wrong - or a funny situation (the game only sells pork sandwiches, he tries to
put a sandwich down and punches a grandma instead), with {streamer}'s genuine reaction.
What does NOT win: driving with small talk, chatting with chat, menus/maps, cutscenes, slow walking, explaining.

Short challenges and attempts count too (he tries to flip a car 5 times, a challenge list item that goes wrong):
list each one that has a payoff, even when several are close together.

Return JSON only: {{"moments": [{{"start": <second in THIS video where the setup starts>, "peak": <second of the
PAYOFF itself (the crash, the shot, the reveal - not where the sequence begins)>, "end": <second his reaction to the
payoff finishes>, "what": "<what happens on screen, concretely>", "why": "<why a stranger would care>",
"score": <1-10>}}]}}
At most 6, best first. Score 8+ only for moments you'd bet on; most 5-minute stretches have none ({{"moments": []}})."""

SPOT_PROMPT = """This is a {dur:.0f}-second clip of {streamer}'s GTA 6 livestream (stream picture + webcam + audio).
Does something a stranger would find funny, crazy or absurd HAPPEN ON SCREEN or between {streamer} and the game here
(a crash, ragdoll, explosion, a weird NPC or animal, a glitch, a plan going wrong, a big genuine reaction)?
Driving, walking, menus, maps, cutscenes and chatting with chat don't count.
Return JSON only: {{"what": "<what happens, concretely>", "peak": <second of the payoff in this clip>,
"score": <1-10, 8+ = you'd bet it makes a great Short>}}"""


def download_lowres(url: str, start: float, end: float, name: str) -> Path:
    """360p copy of [start, end] (small enough to scan a long stretch)."""
    out = WORK / f"{name}.mp4"
    if out.exists():
        out.unlink()
    from . import localsrc
    if localsrc.cut(url, start, end, out, height=360):   # 5 Dec: owner-uploaded Drive copy
        return out
    fmt = ("b[height<=360]/bv*[height<=360]+ba/b[height<=480]/worst" if "youtube.com/" in url or "youtu.be/" in url
           else "360p30/360p/480p30/worst")   # Twitch names its formats "360p30"; YouTube needs a height filter
    subprocess.run(["yt-dlp", "-q", "--no-warnings", "-f", fmt, "--download-sections",
                    f"*{int(start)}-{int(end)}", "-o", str(out), url], check=True, timeout=1800)
    return out


def _encode(src: Path, a: float, dur: float, fps: float = 1.0, width: int = 480) -> bytes:
    """A small mp4 of [a, a+dur] for a video model: low fps, low res, mono speech-quality audio."""
    import uuid
    tmp = WORK / f"vs_{uuid.uuid4().hex[:8]}_{int(a)}_{int(dur)}.mp4"   # unique: scans of several hours run in parallel
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.2f}", "-t", f"{dur:.2f}", "-i", str(src),
                    "-vf", f"fps={fps},scale={width}:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "33",
                    "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "32k", "-movflags", "+faststart", str(tmp)],
                   check=True, timeout=600)
    data = tmp.read_bytes()
    tmp.unlink(missing_ok=True)
    return data


def _ask_video(model: str, prompt: str, video: bytes, timeout: int = 240) -> dict | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return None
    content = [{"type": "text", "text": prompt},
               {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(video).decode()}}]
    try:
        r = requests.post(OPENROUTER_CHAT, timeout=timeout, headers={"Authorization": f"Bearer {key}",
                          "X-Title": "gta6-clipper"},
                          json={"model": model, "temperature": 0.2, "messages": [{"role": "user", "content": content}]})
    except requests.RequestException as e:
        log.warning("vscout: %s request failed: %s", model, str(e)[:200])
        return None
    if r.status_code != 200:
        log.warning("vscout: %s returned %s %s", model, r.status_code, r.text[:300])
        return None
    js = r.json()
    usage = js.get("usage") or {}
    text = (js.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    res = _json(text)
    if isinstance(res, dict):
        res["_usage"] = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "cost") if k in usage}
    return res if isinstance(res, dict) else None


# ---------------------------------------------------------------- B: a video model watches everything
def watch(src: Path, offset: float, streamer: str, model: str, piece: float = 300.0) -> list[dict]:
    """Moments (stream seconds) found by a video model watching `src` (which starts at stream second `offset`)."""
    dur = _probe(src)
    found = []
    a = 0.0
    while a < dur - 20:
        d = min(piece, dur - a)
        res = _ask_video(model, WATCH_PROMPT.format(streamer=streamer, mins=d / 60), _encode(src, a, d))
        log.info("vscout watch %s %.0f-%.0f: %s", model, offset + a, offset + a + d, (res or {}).get("_usage"))
        for m in (res or {}).get("moments", []) or []:
            try:
                pk, st, sc = float(m.get("peak")), float(m.get("start", m.get("peak"))), float(m.get("score"))
            except (TypeError, ValueError):
                continue
            if not (0 <= pk <= d + 5):
                continue
            try:
                en = float(m.get("end"))
            except (TypeError, ValueError):
                en = pk
            found.append({"t": offset + a + pk, "start": offset + a + max(0.0, min(st, pk)), "score": sc,
                          "end": offset + a + max(pk, min(en, pk + 30)),
                          "what": str(m.get("what"))[:200], "why": str(m.get("why"))[:200], "src": "watch"})
            log.info("vscout watch: %.0fs score %g %s | %s", offset + a + pk, sc, str(m.get("what"))[:100],
                     str(m.get("why"))[:80])
        a += piece - 30 if dur - (a + piece) > 20 else piece
    # pieces overlap by 30 s: drop the same moment found twice (keep the higher score)
    found.sort(key=lambda f: -f["score"])
    uniq = []
    for f in found:
        if all(abs(f["t"] - u["t"]) > 12 for u in uniq):
            uniq.append(f)
    return uniq


# ---------------------------------------------------------------- A: free signals + a cheap look at each spot
def _probe(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def signals(src: Path) -> dict:
    """Per-second motion, motion jerk, saturation and loudness from a low-res copy."""
    w, h, fps = 64, 36, 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vf", f"fps={fps},scale={w}:{h},format=yuv444p",
                          "-f", "rawvideo", "-"], check=True, capture_output=True, timeout=1800).stdout
    n = len(raw) // (w * h * 3)
    f = np.frombuffer(raw[: n * w * h * 3], dtype=np.uint8).reshape(n, 3, h, w).astype(np.float32)
    y = f[:, 0]
    sat = np.sqrt((f[:, 1] - 128) ** 2 + (f[:, 2] - 128) ** 2).mean(axis=(1, 2))
    diff = np.concatenate([[0.0], np.abs(np.diff(y, axis=0)).mean(axis=(1, 2))])
    secs = n // fps
    motion = diff[: secs * fps].reshape(secs, fps).max(axis=1)
    satur = sat[: secs * fps].reshape(secs, fps).mean(axis=1)
    a = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "4000", "-f", "s16le", "-"],
                       check=True, capture_output=True, timeout=900).stdout
    x = np.frombuffer(a, dtype=np.int16).astype(np.float32)
    k = min(secs, len(x) // 4000)
    loud = 20 * np.log10(np.sqrt((x[: k * 4000].reshape(k, 4000) ** 2).mean(axis=1) + 1e-9) + 1e-9)
    loud = np.pad(loud, (0, secs - k), mode="edge") if k < secs else loud
    return {"motion": motion, "sat": satur, "loud": loud[:secs]}


def _rz(v: np.ndarray, win: int = 61) -> np.ndarray:
    """Robust z-score against a rolling local median (a spike relative to the last/next half minute)."""
    pad = win // 2
    vp = np.pad(v, pad, mode="edge")
    med = np.array([np.median(vp[i:i + win]) for i in range(len(v))])
    mad = np.array([np.median(np.abs(vp[i:i + win] - med[i])) for i in range(len(v))]) + 1e-6
    return (v - med) / (1.4826 * mad)


def spots(sig: dict, per_30min: int = 6, gap: float = 90) -> list[dict]:
    m, s, l = sig["motion"], sig["sat"], sig["loud"]
    jerk = np.abs(np.diff(m, prepend=m[0]))
    z = 0.5 * np.clip(_rz(jerk), 0, 8) + 0.3 * np.clip(_rz(m), 0, 8) + 0.6 * np.clip(_rz(l), 0, 8)
    grey = np.clip(-_rz(s), 0, 8)   # WASTED / BUSTED screens drain the colour for a few seconds
    z = z + 0.8 * np.convolve(grey > 3, np.ones(3), mode="same")
    z = np.convolve(z, np.ones(5) / 5, mode="same")
    z[:5] = 0
    z[-5:] = 0   # the cut edges of a download always look like a jump
    k = max(1, int(round(per_30min * len(z) / 1800)))
    picks: list[dict] = []
    for i in np.argsort(z)[::-1]:
        if len(picks) >= k:
            break
        if any(abs(i - p["t"]) < gap for p in picks):
            continue
        picks.append({"t": float(i), "signal": round(float(z[i]), 2)})
    return picks


def cheap_scout(src: Path, offset: float, streamer: str, model: str) -> list[dict]:
    sig = signals(src)
    out = []
    dur = _probe(src)
    for p in spots(sig):
        a = max(0.0, p["t"] - 25)
        d = min(40.0, dur - a)
        res = _ask_video(model, SPOT_PROMPT.format(streamer=streamer, dur=d), _encode(src, a, d, fps=2), timeout=120)
        try:
            sc = float((res or {}).get("score"))
            pk = float((res or {}).get("peak", 25))
        except (TypeError, ValueError):
            sc, pk = 0.0, 25.0
        rec = {"t": offset + a + pk, "spot": offset + p["t"], "signal": p["signal"], "score": sc,
               "what": str((res or {}).get("what"))[:200], "src": "cheap"}
        out.append(rec)
        log.info("vscout cheap: spot %.0fs (signal %.1f) -> score %g %s", rec["spot"], p["signal"], sc, rec["what"][:100])
    return out


def bench(vod: str, start: float, end: float, hits: list[dict], cfg: dict) -> dict:
    """Run both detectors on one stretch and report which labelled hits each finds."""
    streamer = cfg.get("streamer", "Boeshi")
    src = download_lowres(f"https://www.twitch.tv/videos/{vod}", start, end, f"vbench_{vod}_{int(start)}")
    res: dict = {"vod": vod, "start": start, "end": end}
    runs = cfg.get("runs") or [["watch", "google/gemini-4-hydrogen"], ["watch", "meta/muse-ember"],
                               ["cheap", "google/gemini-4-hydrogen"]]
    for kind, model in runs:
        name, fn = f"{kind}:{model}", (watch if kind == "watch" else cheap_scout)
        try:
            found = fn(src, start, streamer, model)
        except Exception as e:  # noqa: BLE001
            log.error("vbench %s failed: %s", name, e)
            found = []
        good = [f for f in found if f["score"] >= cfg.get("min_score", 7)]
        caught = [h["note"] for h in hits if any(float(h["win_start"]) - 10 <= f["t"] <= float(h["win_start"]) + 85
                                                 for f in good)]
        res[name] = {"model": model, "flagged": len(found), "kept": len(good), "caught": caught,
                     "moments": sorted(found, key=lambda f: f["t"])}
        log.info("vbench %s (%s): %d moments, %d scored %s+, caught %d/%d hits %s", name, model, len(found), len(good),
                 cfg.get("min_score", 7), len(caught), len(hits), caught)
    src.unlink(missing_ok=True)
    return res


def enabled_for(campaign: dict, cfg: dict) -> bool:
    c = cfg.get("video_scout") or {}
    return bool(c.get("enabled")) and campaign["id"] in (c.get("campaigns") or [])


def scout(campaign: dict, vod: dict, start: float, end: float, streamer: str, cfg: dict) -> list[dict]:
    """Discovery: a video model watches [start, end] of the VOD and returns candidate moments (stream seconds)."""
    c = cfg.get("video_scout") or {}
    src = download_lowres(vod["url"], start, end, f"vscout_{abs(hash(vod['id'])) % 10**8}_{int(start)}")
    try:
        found = watch(src, start, streamer, c.get("model", "meta/muse-ember"))
    finally:
        src.unlink(missing_ok=True)
    out = []
    for m in found:
        if m["score"] < float(c.get("min_score", 7)):
            continue
        # 4 Dec audit: wide windows let the editor cut the wrong 20 s (a fox bit instead of the crash it was found for).
        # Window = from the setup (at most 40 s before the peak) to 25 s after it.
        ws = max(0.0, max(min(m["start"] - 4, m["t"] - 15), m["t"] - 40))
        # 16 Dec audit: the jet moment (Oi8d @267) was "peak" at the takeoff and the shoot-down came later, outside
        # the window, so the cut drifted to a swim. Reach the scout's reported end of the reaction too (cap +40 s).
        we = max(m["t"] + 25, min(m.get("end", m["t"]) + 5, m["t"] + 40))
        out.append({"t": m["t"], "score": m["score"], "win_start": ws, "win_end": we, "src": "video",
                    "funny": m["score"], "quote": m["what"], "why": m["why"]})
    return out
