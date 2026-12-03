"""Transcript scout: read what the streamer SAID over a whole stretch of stream and pick the funny moments.

Chat/audio peaks find loud moments (screaming, crashes, chat spamming). The clips that win for other clippers are
often quiet and funny instead ("GTA 6 only sells pork sandwiches", "the bridge just ends", "he trusted a stranger"):
no audio spike, little chat. So for the campaigns listed in settings `transcript_scout.campaigns` every scanned
stretch is also transcribed (Groq Whisper on the 20-minute audio pieces highlights.py already downloads) and an LLM
reads it in ~10-minute chunks, returning the moments a good clipper would cut. They join the chat/audio peaks as
candidates and go through the same judges.

Groq's free Whisper tier allows 7,200 audio seconds an hour and 28,800 a day (shared with the per-moment
transcriptions), so a small budget file (state/whisper_budget.json) caps what the scout uses.
Transcripts are kept 3 days in state/transcripts/ (used for benchmark lookups and audits).
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

from . import llm
from .common import STATE, WORK, iso, load_state, log, now, save_state, settings

TDIR = STATE / "transcripts"
BUDGET = "whisper_budget.json"
CHUNK_SEC = 600
OVERLAP_SEC = 60
CAPS: dict = {}   # one-off jobs (transcribe mode) may raise the scout's caps up to Groq's own limits

SCOUT_SYSTEM = """You are the best clipper on a team that cuts GTA 6 livestreams into YouTube Shorts and Reels. You
know exactly which 15-25 second moments blow up: the funny, absurd, ironic or relatable ones a stranger gets in
three seconds. You are picky: most of a stream is filler, and you say so."""

SCOUT_PROMPT = """Streamer: {streamer}. Below is what {streamer} said during about {mins} minutes of a GTA 6 stream
(seconds from the start of the stream; speech only - you cannot see the game, so other voices may be game
characters or chat being read out).

{lines}

Find the moments in THIS stretch that would make a Short people watch to the end, comment on and share.
What wins (from other clippers' most-viewed Shorts of these streams):
- something absurd in the game itself ("GTA 6 only sells pork sandwiches", "the bridge just ends", a weird NPC)
- irony: he says one thing and the opposite happens right away ("no cops behind us" -> cops; "I'm a good driver" -> crash)
- a funny line or roast, a relatable small fail or annoyance, a genuine shocked reaction to how real the game looks
- a quick story with a punchline: he trusts a stranger / tries a feature / makes a plan -> it goes wrong
What does NOT win: chatting with chat, reading donations, mission dialogue or cutscenes, explaining controls,
long driving with small talk, anything that needs earlier context, slurs or sexual jokes, a character dying.

Return JSON: {{"moments": [{{"t": <second where the punchline/reaction lands>, "start": <second the setup begins>,
"quote": "<the key line, verbatim>", "why": "<one line: why a stranger would care>", "funny": <1-10>}}]}}
At most 3 moments, best first; "funny" 8+ only for moments you'd bet on (most stretches have none - return
{{"moments": []}}). Use only seconds that appear in the transcript."""


def cfg() -> dict:
    return settings().get("transcript_scout") or {}


def enabled_for(campaign: dict) -> bool:
    c = cfg()
    return bool(c.get("enabled", False)) and campaign["id"] in (c.get("campaigns") or [])


def speech_dir(vod_id: str, start: float) -> Path:
    d = WORK / "speech" / f"{re.sub(r'[^a-z0-9]', '_', vod_id.lower())}_{int(start)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _budget_ok(sec: float) -> bool:
    """True (and the seconds are booked) if transcribing `sec` more audio stays inside the hourly/daily caps."""
    c = cfg()
    b = load_state(BUDGET, {})
    day, hour = now().strftime("%Y-%m-%d"), now().strftime("%Y-%m-%dT%H")
    if b.get("day") != day:
        b = {"day": day, "day_sec": 0, "hour": hour, "hour_sec": 0}
    if b.get("hour") != hour:
        b["hour"], b["hour_sec"] = hour, 0
    day_cap = CAPS.get("day", c.get("max_audio_sec_day", 18000))
    hour_cap = CAPS.get("hour", c.get("max_audio_sec_hour", 5400))
    if b["day_sec"] + sec > day_cap or b["hour_sec"] + sec > hour_cap:
        log.info("transcript: whisper budget reached (day %.0fs, hour %.0fs) - skipping", b["day_sec"], b["hour_sec"])
        return False
    b["day_sec"] += sec
    b["hour_sec"] += sec
    save_state(BUDGET, b)
    return True


def _lines(words: list[dict]) -> list[list]:
    out, cur, t0 = [], [], None
    for w in words:
        if t0 is None:
            t0 = w["s"]
        cur.append(w["w"])
        if w["w"].endswith((".", "?", "!")) or len(cur) >= 16:
            out.append([round(t0, 1), " ".join(cur)])
            cur, t0 = [], None
    if cur:
        out.append([round(t0, 1), " ".join(cur)])
    return out


def _probe(path: Path) -> float:
    import subprocess
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def transcribe_pieces(vod_id: str, sdir: Path, streamer: str) -> list[list]:
    """Transcribe the audio pieces highlights.py left in `sdir` (named <start>_<end>.mp3). Returns [[t, text]] in
    stream seconds and merges them into the VOD's saved transcript."""
    from .render import _groq_transcribe
    model = cfg().get("model", "whisper-large-v3-turbo")
    lines: list[list] = []
    for p in sorted(sdir.glob("*.mp3"), key=lambda x: int(x.stem.split("_")[0])):
        a = float(p.stem.split("_")[0])
        dur = _probe(p)
        if dur < 30 or not _budget_ok(dur):
            continue
        try:
            words = _groq_transcribe(p, model, None, None, f"{streamer} playing GTA 6.")
        except Exception as e:  # noqa: BLE001
            log.warning("transcript: whisper failed on %s (%s)", p.name, str(e)[:200])
            continue
        for w in words:
            w["s"] += a
            w["e"] += a
        lines += _lines(words)
        log.info("transcript: %s %.0f-%.0fs -> %d words", vod_id, a, a + dur, len(words))
    if lines:
        save_lines(vod_id, lines)
    return lines


def _tfile(vod_id: str) -> Path:
    return TDIR / f"{re.sub(r'[^a-z0-9]', '_', vod_id.lower())}.json"


def load_lines(vod_id: str) -> list[list]:
    p = _tfile(vod_id)
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("lines", []) if p.exists() else []
    except (json.JSONDecodeError, OSError):
        return []


def save_lines(vod_id: str, new: list[list]) -> None:
    TDIR.mkdir(parents=True, exist_ok=True)
    have = {round(t, 1): s for t, s in load_lines(vod_id)}
    have.update({round(t, 1): s for t, s in new})
    _tfile(vod_id).write_text(json.dumps({"vod": vod_id, "updated": iso(), "lines": sorted([t, s] for t, s in have.items())},
                                         ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    cutoff = (now() - dt.timedelta(days=cfg().get("keep_days", 3))).timestamp()
    for f in TDIR.glob("*.json"):   # keep the repo small
        if f.stat().st_mtime < cutoff:
            f.unlink(missing_ok=True)


def find_moments(lines: list[list], streamer: str, start: float, end: float) -> list[dict]:
    """LLM pass over [start, end] in CHUNK_SEC chunks. Returns candidate dicts (t, score, win_start, win_end, ...)."""
    c = cfg()
    min_funny = float(c.get("min_funny", 7))
    found: list[dict] = []
    a = start
    while a < end - 30:
        b = min(end, a + CHUNK_SEC)
        chunk = [x for x in lines if a <= x[0] < b]
        a = b - OVERLAP_SEC if b < end else b
        if len(" ".join(s for _, s in chunk).split()) < 60:
            continue
        text = "\n".join(f"[{t:.0f}] {s}" for t, s in chunk)
        res = llm.ask(SCOUT_PROMPT.format(streamer=streamer, mins=max(1, round((chunk[-1][0] - chunk[0][0]) / 60)),
                                          lines=text), want_json=True, temperature=0.3, system=SCOUT_SYSTEM,
                      providers=c.get("providers") or ["openrouter"], models=c.get("models") or ["deepseek/deepseek-v4.1-flash"])
        for m in (res or {}).get("moments", []) if isinstance(res, dict) else []:
            try:
                t, funny = float(m.get("t")), float(m.get("funny"))
            except (TypeError, ValueError):
                continue
            if funny < min_funny or not (chunk[0][0] - 5 <= t <= chunk[-1][0] + 20):
                continue
            try:
                s0 = float(m.get("start"))
            except (TypeError, ValueError):
                s0 = t - 20
            s0 = min(t - 5, max(t - 45, s0))
            ws = max(0.0, s0 - 10)
            we = max(ws + 75, t + 20)
            if any(abs(t - f["t"]) < 45 for f in found):
                continue
            found.append({"t": t, "score": funny, "win_start": ws, "win_end": we, "src": "transcript",
                          "funny": funny, "quote": str(m.get("quote") or "")[:200], "why": str(m.get("why") or "")[:200]})
            log.info("transcript scout: %s %.0fs funny=%g %s | %s", streamer, t, funny, str(m.get("quote"))[:80],
                     str(m.get("why"))[:100])
    return found


def scout(campaign: dict, vod: dict, start: float, end: float, sdir: Path, streamer: str) -> list[dict]:
    lines = transcribe_pieces(vod["id"], sdir, streamer)
    if not lines:
        return []
    return find_moments(lines, streamer, start, end)


def transcribe_vod(vod: str, start: float, end: float, streamer: str) -> int:
    """One-off: transcribe [start, end] of a Twitch VOD into state/transcripts (for the judge benchmark: lets us find
    the moments other clippers turned into hits by searching what was said). Uses up to 7,000 s of Whisper an hour."""
    import subprocess
    CAPS.update({"hour": 7000, "day": 26000})
    f = WORK / f"vod_{vod}.m4a"
    subprocess.run(["yt-dlp", "-q", "--no-warnings", "-N", "8", "-f", "Audio_Only/bestaudio/worst", "-o", str(f),
                    f"https://www.twitch.tv/videos/{vod}"], check=True, timeout=1500)
    total = _probe(f)
    end = min(end, total) if end > 0 else total
    sdir = speech_dir(f"twitchvod:v{vod}", start)
    a = start
    while a < end - 30:
        b = min(end, a + 1200)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.0f}", "-t", f"{b - a:.0f}", "-i", str(f), "-vn", "-ac", "1",
                        "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k", str(sdir / f"{int(a)}_{int(b)}.mp3")],
                       check=True, timeout=600)
        a = b
    f.unlink(missing_ok=True)
    lines = transcribe_pieces(f"twitchvod:v{vod}", sdir, streamer)
    log.info("transcribe: %s %.0f-%.0fs -> %d lines (of %.0f s)", vod, start, end, len(lines), total)
    return len(lines)
