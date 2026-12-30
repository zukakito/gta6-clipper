"""Download a moment, transcribe it, and render a captioned vertical Short (or a 16:9 long-form cut)."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .common import FONTS, OUT, WORK, log

W, H = 1080, 1920
FONT = "Montserrat"          # falls back to DejaVu Sans if the font file is missing


# ---------------------------------------------------------------- download
def download_section(url: str, start: float, end: float, name: str) -> Path:
    out = WORK / f"src_{name}.mp4"
    if out.exists():
        return out
    from . import localsrc
    if localsrc.cut(url, start, end, out):   # 5 Dec: owner-uploaded Drive copy when YouTube blocks the runner
        return out
    subprocess.run([
        "yt-dlp", "-q", "--no-warnings",
        "-f", "bv*[height<=1080]+ba/b[height<=1080]/best", "-S", "res:1080,fps,br",
        "--merge-output-format", "mp4",
        "--download-sections", f"*{start:.2f}-{end:.2f}",
        "-o", str(out), url,
    ], check=True, timeout=1800)
    return out


# ---------------------------------------------------------------- transcription
_model = None


_models_by_size: dict = {}


GROQ_STT = "https://api.groq.com/openai/v1/audio/transcriptions"


def _groq_transcribe(path: Path, model: str, start: float | None, end: float | None,
                     prompt: str | None) -> list[dict]:
    """Word-level transcript from Groq's hosted Whisper (much more accurate than CPU 'small').
    Raises on any failure so the caller can fall back to local faster-whisper."""
    import os
    import tempfile

    import requests

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("no GROQ_API_KEY")
    seek = ["-ss", f"{start:.2f}", "-to", f"{end:.2f}"] if start is not None and end is not None else []
    with tempfile.NamedTemporaryFile(suffix=".mp3", dir=str(WORK)) as tmp:
        subprocess.run(["ffmpeg", "-v", "error", "-y", *seek, "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "libmp3lame", "-b:a", "48k", tmp.name], check=True, timeout=600)
        if Path(tmp.name).stat().st_size > 24 * 1024 * 1024:   # free tier upload limit is 25 MB
            raise RuntimeError("audio too large for Groq")
        data = [("model", model), ("response_format", "verbose_json"), ("language", "en"), ("temperature", "0"),
                ("timestamp_granularities[]", "word"), ("timestamp_granularities[]", "segment")]
        if prompt:
            data.append(("prompt", prompt[:400]))
        with open(tmp.name, "rb") as fh:
            r = requests.post(GROQ_STT, headers={"Authorization": f"Bearer {key}"}, data=data,
                              files={"file": ("audio.mp3", fh, "audio/mpeg")}, timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f"groq stt {r.status_code}: {r.text[:200]}")
    js = r.json()
    off = start or 0.0
    raw = [w for w in js.get("words") or [] if str(w.get("word", "")).strip()]
    # Groq's word list has no punctuation; borrow it from the segment text when the tokens line up,
    # so captions and transcript lines still break on sentences.
    for seg in js.get("segments") or []:
        toks = str(seg.get("text", "")).split()
        inseg = [w for w in raw if seg["start"] - 0.05 <= w["start"] < seg["end"] + 0.05 and "_p" not in w]
        if len(toks) == len(inseg):
            for w, tkn in zip(inseg, toks):
                w["word"], w["_p"] = tkn, True
    return [{"w": str(w["word"]).strip(), "s": float(w["start"]) + off, "e": float(w["end"]) + off} for w in raw]


def transcribe(path: Path, model_size: str = "small", start: float | None = None, end: float | None = None,
               prompt: str | None = None, fallback: str = "small") -> list[dict]:
    """Return word-level transcript: [{'w': str, 's': float, 'e': float}] (times relative to file).
    With start/end only that part is transcribed (times still relative to the file).
    model_size "groq:<model>" uses Groq's hosted Whisper and falls back to local `fallback` on any error."""
    if model_size.startswith("groq:"):
        try:
            words = _groq_transcribe(path, model_size.split(":", 1)[1], start, end, prompt)
            log.info("transcribe: groq %s -> %d words", model_size, len(words))
            return words
        except Exception as e:  # noqa: BLE001
            log.warning("transcribe: groq failed (%s) - using local %s", str(e)[:200], fallback)
            model_size = fallback
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        log.warning("faster-whisper not installed; rendering without captions")
        return []
    import numpy as np

    if model_size not in _models_by_size:
        _models_by_size[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    _model = _models_by_size[model_size]
    # Decode with ffmpeg ourselves (16 kHz mono float32). This avoids faster-whisper's PyAV
    # decoder, which breaks on newer PyAV releases ("unexpected keyword 'metadata_errors'").
    seek = ["-ss", f"{start:.2f}", "-to", f"{end:.2f}"] if start is not None and end is not None else []
    raw = subprocess.run(["ffmpeg", "-v", "error", *seek, "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "-"], check=True, capture_output=True, timeout=600).stdout
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size == 0:
        return []
    segments, _ = _model.transcribe(audio, language="en", word_timestamps=True, vad_filter=True,
                                    initial_prompt=prompt, condition_on_previous_text=False)
    off = start or 0.0
    words = []
    for seg in segments:
        for w in seg.words or []:
            t = w.word.strip()
            if t:
                words.append({"w": t, "s": float(w.start) + off, "e": float(w.end) + off})
    return words


def refine_words(path: Path, words: list[dict], start: float, end: float, model_size: str = "medium",
                 prompt: str | None = None, fallback: str = "medium") -> list[dict]:
    """Re-transcribe just the chosen cut with a bigger Whisper model for accurate captions."""
    try:
        better = transcribe(path, model_size, max(0.0, start - 0.5), end + 0.5, prompt=prompt, fallback=fallback)
    except Exception as e:  # noqa: BLE001
        log.warning("render: caption refine failed (%s) - keeping draft captions", e)
        return words
    if not better:
        return words
    return [w for w in words if w["e"] <= start - 0.5 or w["s"] >= end + 0.5] + better



# ---------------------------------------------------------------- facecam detection
def detect_facecam(src: Path, start: float, end: float) -> tuple[int, int, int, int] | None:
    """Find a static webcam overlay: a face that stays in the same place across frames
    (game characters move, a facecam doesn't). Returns (x, y, w, h) in source pixels."""
    try:
        import cv2
    except ImportError:
        return None
    try:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except Exception:  # noqa: BLE001
        return None
    if cascade.empty():
        log.warning("render: face cascade not available - no facecam detection")
        return None
    cap = cv2.VideoCapture(str(src))
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    hits = []
    for i in range(7):
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (start + (end - start) * (i + 0.5) / 7))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 6, minSize=(int(H0 * 0.05), int(H0 * 0.05)))
        hits.append([tuple(map(int, f)) for f in faces])
    cap.release()
    if len(hits) < 4:
        return None
    # cluster face centres; a facecam appears in >= 60% of frames within ~4% of frame width
    cands = [f for fr in hits for f in fr]
    best, best_n = None, 0
    for f in cands:
        cx, cy = f[0] + f[2] / 2, f[1] + f[3] / 2
        n = sum(any(abs((g[0] + g[2] / 2) - cx) < W0 * 0.04 and abs((g[1] + g[3] / 2) - cy) < H0 * 0.04 for g in fr) for fr in hits)
        if n > best_n:
            best, best_n = f, n
    if not best or best_n < 0.6 * len(hits):
        return None
    x, y, w, h = best
    if H0 < 900 or w < W0 * 0.04:   # low-res source or a tiny webcam: upscaling it to 1080 px wide looks pixelated
        log.info("render: facecam too small to split (face %dpx in %dx%d) - using full-frame layout", w, W0, H0)
        return None
    # webcam box ~ 3.2x face width (at least 30% of the frame, so it is never upscaled > ~1.9x), clamped
    bw = min(W0, max(int(w * 3.2), int(W0 * 0.30)))
    bh = min(H0, int(bw * 640 / 1080))
    bx = max(0, min(W0 - bw, int(x + w / 2 - bw / 2)))
    by = max(0, min(H0 - bh, int(y + h / 2 - bh * 0.45)))
    return bx, by, bw, bh


def detect_border_cam(src, start, end, color="cyan", raw=False):
    """Find a webcam drawn inside a coloured frame (Foltyn: bright cyan border, top-left). Returns the crop box for
    the top panel (same shape rules as detect_facecam) or None. 5 Dec: his cam is small (~23% of the width), so the
    face detector called it "too small to split" and those clips lost the webcam."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    ranges = {"cyan": ((85, 120, 140), (112, 255, 255))}
    lo, hi = ranges.get(color, ranges["cyan"])
    cap = cv2.VideoCapture(str(src))
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    boxes, looked = [], 0
    for i in range(9):
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (start + (end - start) * (i + 0.5) / 9))
        ok, frame = cap.read()
        if not ok:
            continue
        looked += 1
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if not (0.10 * W0 <= w <= 0.50 * W0 and 0.12 * H0 <= h <= 0.60 * H0):
                continue
            near_x = x < 0.06 * W0 or x + w > 0.94 * W0
            near_y = y < 0.08 * H0 or y + h > 0.92 * H0
            if not (near_x and near_y):
                continue
            # a frame, not a blob: its edges are coloured, its middle mostly isn't
            t = max(6, int(0.012 * W0))   # his border is ragged and ~9 px thick: look at a band, not a line
            edge = np.concatenate([mask[y:y + h, x:x + t].ravel(), mask[y:y + h, x + w - t:x + w].ravel(),
                                   mask[y:y + t, x:x + w].ravel(), mask[y + h - t:y + h, x:x + w].ravel()])
            inner = mask[y + h // 4:y + 3 * h // 4, x + w // 4:x + 3 * w // 4]
            if edge.mean() < 0.30 * 255 or inner.mean() > 0.10 * 255:
                continue
            if best is None or w * h > best[2] * best[3]:
                best = (x, y, w, h)
        if best:
            boxes.append(best)
    cap.release()
    # raw (clean layout): his black-and-white freeze moments hide the cyan for seconds while the cam stays put (30 Dec)
    need = max(3, 0.3 * looked) if raw else 0.5 * looked
    if looked < 4 or len(boxes) < need:
        return None
    x, y, w, h = (int(np.median([b[k] for b in boxes])) for k in range(4))
    if raw:      # the frame itself, border included, plus the widest area it covers (he resizes the cam mid-clip)
        L = min(b[0] for b in boxes)
        T = min(b[1] for b in boxes)
        return x, y, w, h, L, T, max(b[0] + b[2] for b in boxes) - L, max(b[1] + b[3] for b in boxes) - T
    bw = min(W0, max(w, int(W0 * 0.30)))          # same look as the clips the owner approved (min 30% of the width)
    bh = min(H0, int(bw * 640 / 1080))
    bx = max(0, min(W0 - bw, int(x + w / 2 - bw / 2)))
    by = max(0, min(H0 - bh, int(y + h / 2 - bh / 2)))
    return bx, by, bw, bh


# 30 Dec "clean" layout (owner "yes" to the mock-up, docs/editing-study-2026-12-30.md in the workspace): the webcam is
# cropped inside its coloured frame so the face fills the top panel, the gameplay crop starts beside the webcam and ends
# above the game's subtitle strip, the headline is a white label on the seam, captions sit just under it.
CAM_H = 720
LABEL_SIZE = 56
CLEAN_CAP_Y = 910


def _even(v: float) -> int:
    return int(v) // 2 * 2


def clean_boxes(size: tuple[int, int], cam: tuple) -> tuple[tuple, tuple]:
    """(webcam crop, gameplay crop) in source pixels for a webcam frame `cam` (border included) in a corner."""
    W0, H0 = size
    x, y, w, h = cam[:4]
    kx, ky, kw, kh = cam[4:8] if len(cam) >= 8 else cam[:4]
    ix, iy = int(0.018 * W0), int(0.026 * H0)      # his ragged border: ~17-24 px of 1600 wide
    ax, ay, aw, ah = x + ix, y + iy, w - 2 * ix, h - 2 * iy
    cw = min(aw, ah * W / CAM_H)
    ch = cw * CAM_H / W
    cam_crop = (_even(ax + (aw - cw) / 2), _even(ay + (ah - ch) * 0.15), _even(cw), _even(ch))
    gh = (SUBS_BOX[1] - 0.06) * H0                 # stop above the subtitles (his own coloured ones sit a bit higher), so nothing needs blurring
    gw = gh * W / (H - CAM_H)
    gx = (W0 - gw) / 2
    if y < H0 / 2:                                 # webcam at the top: keep it out of the gameplay panel
        gx = max(gx, kx + kw + 0.006 * W0) if x < W0 / 2 else min(gx, kx - gw - 0.006 * W0)
    gx = max(0, min(W0 - gw, gx))
    return cam_crop, (_even(gx), 0, _even(gw), _even(gh))


def label_text(text: str, streamer: str = "") -> str:
    """Seam label: sentence case, its strongest word in red capitals."""
    t = _clean(text)
    pick = ""
    weak = {"tried", "trying", "asked", "instantly", "noticed", "getting", "gets", "went", "then", "just", "seconds"}
    for w in sorted(re.findall(r"[A-Za-z][A-Za-z']{3,}", t), key=len, reverse=True):
        if w.lower() not in _STOP | weak and w.lower() != streamer.lower():
            pick = w
            break
    if pick:
        t = re.sub(rf"\b{re.escape(pick)}\b", lambda m: "{\\c&H002A20E0&}" + m.group(0).upper() + "{\\c&H00111111&}", t, count=1)
    return t


def _filter_clean(cam: tuple, game: tuple, ass_path: Path, trim: str, fps: int) -> str:
    fontsdir = f":fontsdir={FONTS}" if FONTS.exists() else ""
    c, g = (f"crop={b[2]}:{b[3]}:{b[0]}:{b[1]}" for b in (cam, game))
    look = "eq=gamma=1.10:saturation=1.15:contrast=1.04"
    # opening: a quick zoom-out with a short flash of light over the first 0.35 s (8 of the 10 top Foltyn Shorts open with one)
    z = "(1+0.10*max(0\\,1-t/0.35))"
    return (f"[0:v]{trim}fps={fps},split=2[a][b];"
            f"[a]{c},scale={W}:{CAM_H}:flags=lanczos,setsar=1,unsharp=5:5:0.5[top];"
            f"[b]{g},scale={W}:{H - CAM_H}:flags=lanczos,setsar=1[bot];"
            f"[top][bot]vstack=inputs=2,{look},"
            f"scale=w='trunc({W}*{z}/2)*2':h='trunc({H}*{z}/2)*2':eval=frame,crop={W}:{H},"
            f"eq=brightness='0.30*max(0\\,1-t/0.25)':eval=frame,ass={ass_path}{fontsdir}[v]")


def _probe_fps(src: Path) -> int:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", str(src)], capture_output=True, text=True, timeout=60)
    try:
        a, b = r.stdout.strip().split("\n")[0].strip(",").split("/")
        return 60 if float(a) / float(b) > 45 else 30
    except (ValueError, ZeroDivisionError):
        return 30


def _probe_size(src: Path) -> tuple[int, int]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", str(src)], capture_output=True, text=True, timeout=60)
    w, h = r.stdout.strip().split("\n")[0].split(",")[:2]
    return int(w), int(h)


def fixed_facecam(src: Path, box) -> tuple[int, int, int, int] | None:
    """Webcam position set per campaign ([x, y, w, h] as fractions of the stream frame) for streamers whose cam the
    face detector misses (headphones, face turned to the screen). Cropped to the shape of the 1080x640 top panel."""
    try:
        W0, H0 = _probe_size(src)
        fx, fy, fw, fh = (float(v) for v in box)
    except Exception as e:  # noqa: BLE001
        log.warning("render: bad facecam box %s (%s)", box, e)
        return None
    bx, by, bw, bh = int(fx * W0), int(fy * H0), int(fw * W0), int(fh * H0)
    want_h = int(bw * 640 / W)
    if want_h <= bh:          # cam is taller than the panel: trim top/bottom, keeping more of the top (the face)
        by += int((bh - want_h) * 0.15)   # keep headroom: faces sit near the top of a webcam
        bh = want_h
    else:                     # cam is wider: trim the sides evenly
        want_w = int(bh * W / 640)
        bx += (bw - want_w) // 2
        bw = want_w
    bw, bh = bw - bw % 2, bh - bh % 2
    if bw < 100 or bh < 60:
        return None
    return max(0, bx), max(0, by), bw, bh


# ---------------------------------------------------------------- dead-air trimming
def speech_segments(words: list[dict], start: float, end: float, max_gap: float = 2.0,
                    pad: float = 0.35) -> list[tuple[float, float]]:
    """Keep-segments (relative to start) that drop pauses longer than max_gap seconds."""
    ws = [w for w in words if w["e"] > start and w["s"] < end]
    if not ws:
        return [(0.0, end - start)]
    segs = []
    cur_s, cur_e = max(start, ws[0]["s"] - pad), min(end, ws[0]["e"] + pad)
    for w in ws[1:]:
        if w["s"] - cur_e > max_gap:
            segs.append((cur_s - start, cur_e - start))
            cur_s = max(start, w["s"] - pad)
        cur_e = min(end, max(cur_e, w["e"] + pad))
    segs.append((cur_s - start, cur_e - start))
    # always keep the very beginning (setup) and the reaction tail
    segs[0] = (0.0, segs[0][1])
    segs[-1] = (segs[-1][0], end - start)
    return segs


def remap_words(words: list[dict], start: float, segs: list[tuple[float, float]]) -> list[dict]:
    """Shift word times (absolute in the source window) onto the trimmed timeline (relative to 0)."""
    out, offset = [], 0.0
    for a, b in segs:
        for w in words:
            ws, we = w["s"] - start, w["e"] - start
            if a <= ws < b:
                out.append({"w": w["w"], "s": ws - a + offset, "e": min(we, b) - a + offset})
        offset += b - a
    return out


# ---------------------------------------------------------------- captions (ASS)
def _ts(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


_SWEAR = re.compile(r"(?i)\b(mother)?(f+u+c+k+\w*|sh+i+t+\w*|bitch\w*|cunts?|dicks?|pussy|pussies|nigg\w*|fag\w*|retard\w*)")


def _bleep(m: re.Match) -> str:
    w = m.group(0)
    return w[0] + "*" * (len(w) - 2) + w[-1] if len(w) > 2 else "*" * len(w)


def _clean(s: str) -> str:
    s = re.sub(r"[^\w\s'!?.,&:#$%/@*-]", "", s)  # libass can't draw colour emoji; drop them
    s = _SWEAR.sub(_bleep, s)                   # on-screen text stays advertiser-friendly
    return s.replace("{", "").replace("}", "").strip()


HEADLINE_BAND = 200   # 7 Dec test plan: a permanent headline bar above the facecam, as on the top GTA 6 streamer Shorts
_STOP = {"the", "and", "with", "from", "into", "that", "this", "then", "just", "when", "they", "them", "their", "your",
         "what", "have", "been", "over", "only", "after", "before", "about", "every", "still"}


def headline_text(text: str, streamer: str = "") -> str:
    """Upper-case headline with 'GTA 6' in yellow and its one strongest word in red (the top clips colour 1-2 words)."""
    t = _clean(text).upper()
    pick = ""
    for w in sorted(re.findall(r"[A-Z][A-Z']{3,}", t), key=len, reverse=True):
        if w.lower() not in _STOP and w.lower() != streamer.lower() and w not in ("GTA", "GTAVI"):
            pick = w
            break
    if pick:
        t = re.sub(rf"\b{re.escape(pick)}\b", lambda m: "{\\c&H003C3CFF&}" + m.group(0) + "{\\c&H00FFFFFF&}", t, count=1)
    return re.sub(r"\bGTA ?(6|VI)\b", lambda m: "{\\c&H0000E1FF&}" + m.group(0) + "{\\c&H00FFFFFF&}", t, count=1)


def build_ass(words: list[dict], clip_start: float, clip_end: float, hook: str, tag: str,
              disclosure: bool, vertical: bool = True, split: bool = False, setup: str = "", ending: str = "",
              quiet: tuple[float, float] | None = None, headline: str = "", band: int = 0, label: str = "") -> str:
    """quiet: a stretch of the clip reused as the cold-open teaser; the setup/end lines skip it, because the teaser
    draws the hook in the same place and the two texts would overlap (30 Nov Boeshi clip).
    headline + band (split layout only): the hook stays on screen the whole clip in a black band of `band` px at the
    top, above the facecam; everything below moves down by `band`."""
    pw, ph = (W, H) if vertical else (1920, 1080)
    band = band if split else 0
    seam = 640 + band
    cap_size = 84 if split else (78 if vertical else 64)
    cap_y = (1180 + band) if split else (int(ph * 0.70) if vertical else int(ph * 0.88))
    if label:   # clean layout: label on the seam, captions right under it, no streamer tag and no story lines
        cap_size, cap_y, tag, setup, ending, hook = 88, CLEAN_CAP_Y, "", "", "", ""
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {pw}
PlayResY: {ph}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{FONT},{cap_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,7,3,5,60,60,0,1
Style: Hook,{FONT},{66 if vertical else 56},&H00FFFFFF,&H000000FF,&H00000000,&HC0000000,1,0,0,0,100,100,0,0,3,18,0,8,70,70,{150 if vertical else 40},1
Style: Tag,{FONT},{54 if vertical else 44},&H0000E1FF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,1,0,1,5,2,2,60,60,{230 if vertical else 30},1
Style: Disc,{FONT},34,&H00FFFFFF,&H000000FF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,3,8,0,7,30,30,{30 + band},1
Style: Label,{FONT},{LABEL_SIZE},&H00111111,&H000000FF,&H00FFFFFF,&H00FFFFFF,1,0,0,0,100,100,0,0,3,16,0,5,150,150,0,1
Style: Head,{FONT},66,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,5,50,50,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dur = clip_end - clip_start
    ev = []
    if label:
        ev.append(f"Dialogue: 3,{_ts(0)},{_ts(dur)},Label,,0,0,0,,{{\\an5\\pos({pw // 2},{CAM_H})}}{label}")
    elif headline and band:   # permanent headline in the top band, the whole clip
        ev.append(f"Dialogue: 3,{_ts(0)},{_ts(dur)},Head,,0,0,0,,{{\\an5\\pos({pw // 2},{band // 2})}}{headline}")
    elif hook and split:   # split layout: hook sits on the seam between facecam and gameplay for the first 4 s
        ev.append(f"Dialogue: 1,{_ts(0)},{_ts(min(4.0, dur))},Hook,,0,0,0,,{{\\an5\\pos({pw // 2},{seam})}}{_clean(hook).upper()}")
    elif hook:
        ev.append(f"Dialogue: 1,{_ts(0)},{_ts(dur)},Hook,,0,0,0,,{_clean(hook).upper()}")
    # Our own storytelling: a setup line at the start and a closing line at the end (on the seam, or under the hook).
    story_pos = f"{{\\an5\\pos({pw // 2},{seam})}}" if split else f"{{\\an8\\pos({pw // 2},300)}}"
    def spans(a: float, b: float) -> list[tuple[float, float]]:
        if not quiet:
            return [(a, b)]
        qa, qb = quiet
        out = ([(a, min(b, qa))] if a < qa else []) + ([(max(a, qb), b)] if b > qb else [])
        return [(x, y) for x, y in out if y - x >= 0.8]
    if setup:
        for a, b in spans(0, min(3.5, dur)):
            ev.append(f"Dialogue: 1,{_ts(a)},{_ts(b)},Hook,,0,0,0,,{story_pos}{_clean(setup).upper()}")
    if ending and dur > 8:
        for a, b in spans(dur - 2.8, dur):
            ev.append(f"Dialogue: 1,{_ts(a)},{_ts(b)},Hook,,0,0,0,,{story_pos}{_clean(ending).upper()}")
    if tag:
        ev.append(f"Dialogue: 1,{_ts(0)},{_ts(dur)},Tag,,0,0,0,,{_clean(tag).upper()}")
    if disclosure:
        ev.append(f"Dialogue: 2,{_ts(0)},{_ts(3.5)},Disc,,0,0,0,,Paid partnership")

    # Word-by-word captions: chunks of up to 3 words, active word highlighted yellow.
    inwin = [w for w in words if w["e"] > clip_start and w["s"] < clip_end]
    chunks, cur = [], []
    for w in inwin:
        if cur and (w["s"] - cur[-1]["e"] > 0.7 or w["s"] - cur[-1]["s"] > 1.2):   # a pause: don't show words he says seconds later
            chunks.append(cur)
            cur = []
        cur.append(w)
        if len(cur) == 3 or w["w"].endswith((".", "?", "!", ",")):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    last_end = 0.0
    for ci, ch in enumerate(chunks):
        nxt = chunks[ci + 1][0]["s"] - clip_start if ci + 1 < len(chunks) else None
        for i, w in enumerate(ch):
            # never show two caption lines at once: start after the previous one ended, end before the next begins
            s = max(w["s"] - clip_start, last_end)
            e = min((ch[i + 1]["s"] if i + 1 < len(ch) else w["e"]) - clip_start, s + 1.2)  # never linger
            if nxt is not None:
                e = min(e, nxt)
            if e - s < 0.08:
                e = s + 0.08
            last_end = e
            parts = []
            for j, x in enumerate(ch):
                t = _clean(x["w"]).upper()
                parts.append("{\\c&H0000E1FF&}" + t + "{\\c&H00FFFFFF&}" if j == i else t)
            ev.append(f"Dialogue: 0,{_ts(s)},{_ts(max(e, s + 0.08))},Cap,,0,0,{0},,{{\\pos({pw // 2},{cap_y})}}" + " ".join(parts))
    return head + "\n".join(ev) + "\n"


# ---------------------------------------------------------------- ffmpeg compose
# 4 Dec: the game's own subtitles (bottom centre of the stream picture) print NPC swearing uncensored ("you're
# fucking double dead") and got strong clips rejected; we add our own censored captions, so blur that strip.
SUBS_BOX = (0.15, 0.835, 0.70, 0.135)   # x, y, w, h as fractions of the stream frame


def _subs_blur(src_label: str, out_label: str) -> str:
    x, y, w, h = SUBS_BOX
    return (f"[{src_label}]split=2[{src_label}m][{src_label}s];"
            f"[{src_label}s]crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},boxblur=22:3[{src_label}z];"
            f"[{src_label}m][{src_label}z]overlay=W*{x}:H*{y}[{out_label}]")


def _filter_split(face: tuple[int, int, int, int], ass_path: Path, trim: str, overlay_img: Path | None,
                  blur_subs: bool = False, band: int = 0) -> str:
    """Facecam (top 1080x640) + gameplay centre crop (bottom 1080x1280). band > 0: a black headline band of that height
    on top, the facecam under it and the gameplay panel shorter by the same amount."""
    gh = 1280 - band
    fontsdir = f":fontsdir={FONTS}" if FONTS.exists() else ""
    fx, fy, fw, fh = face
    game = "b"
    chain = f"[0:v]{trim}split=2[a][b];"
    if blur_subs:
        chain += _subs_blur("b", "bq") + ";"
        game = "bq"
    chain += (f"[a]crop={fw}:{fh}:{fx}:{fy},scale={W}:640,setsar=1[top];"
              f"[{game}]crop=ih*{W}/{gh}:ih:(iw-ow)/2:0,scale={W}:{gh},setsar=1[bot];"
             f"[top][bot]vstack=inputs=2[st]")
    if band:
        chain += f";[st]pad={W}:{H}:0:{band}:black[st]"
    if overlay_img:
        # y=760 keeps the campaign stamp clear of the 2-line hook box on the seam (about y 540-740)
        chain += f";[1:v]scale={int(W * 0.30)}:-1[ov];[st][ov]overlay=W-w-24:{760 + band}[st]"
    return chain + f";[st]fps=30,ass={ass_path}{fontsdir}[v]"


def _filter_vertical(layout: str, ass_path: Path, overlay_img: Path | None = None) -> str:
    fontsdir = f":fontsdir={FONTS}" if FONTS.exists() else ""
    ass = f"ass={ass_path}{fontsdir}"
    if overlay_img:   # campaign-supplied overlay (e.g. KreekCraft logo): top-right corner of the video area
        # zoomed gameplay (1080x1000 centre crop) so the action is big enough on a phone, not a thin 16:9 strip
        y0 = (H - 1000) // 2 - 60 + 16
        return (f"[0:v]split=2[a][b];"
                f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:3,eq=brightness=-0.10[bg];"
                f"[b]scale=-2:1000,crop={W}:1000[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2-60[base];"
                f"[1:v]scale={int(W * 0.28)}:-1[ov];[base][ov]overlay=W-w-24:{y0},setsar=1,fps=30,{ass}[v]")
    if layout == "center_crop":
        return f"[0:v]scale=-2:{H},crop={W}:{H},setsar=1,fps=30,{ass}[v]"
    if layout == "zoom_blur":
        fg = f"scale=-2:1000,crop={W}:1000"
    else:  # fit_blur: whole frame visible (keeps streamer overlays/facecam)
        fg = f"scale={W}:-2"
    return (f"[0:v]split=2[a][b];"
            f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:3,eq=brightness=-0.10[bg];"
            f"[b]{fg}[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2-60,setsar=1,fps=30,{ass}[v]")


def render_short(src: Path, rel_start: float, rel_end: float, words: list[dict], hook: str, tag: str,
                 disclosure: bool, layout: str, name: str, overlay_img: Path | None = None,
                 trim_silence: bool = True, min_len: float = 0.0, teaser_at: float | None = None,
                 setup: str = "", ending: str = "", facecam_box=None, blur_subs: bool = False,
                 facecam_border: str | None = None, headline: bool = False, streamer: str = "",
                 drop_spans: list | None = None, clean: bool = False) -> Path:
    """teaser_at: moment (seconds in the source window) shown as a 1.6 s cold open before the clip, with the hook.
    setup / ending: short storytelling lines shown at the start / end of the clip."""
    out = OUT / f"{name}.mp4"
    ass_path = WORK / f"{name}.ass"
    orig_start = rel_start
    extra = ["-i", str(overlay_img)] if overlay_img else []
    face = None
    if layout in ("auto", "split"):
        face = ((fixed_facecam(src, facecam_box) if facecam_box else None)
                or (detect_border_cam(src, rel_start, rel_end, facecam_border) if facecam_border else None)
                or detect_facecam(src, rel_start, rel_end))
    boxes = None
    if clean and layout in ("auto", "split") and facecam_border:
        raw = detect_border_cam(src, rel_start, rel_end, facecam_border, raw=True)
        if raw:
            boxes = clean_boxes(_probe_size(src), raw)
            face, teaser_at = boxes[0], None
    segs = speech_segments(words, rel_start, rel_end) if trim_silence else [(0.0, rel_end - rel_start)]
    if drop_spans:   # 16 Dec: jump-cut map/menu/HUD stretches out of the middle instead of losing the whole clip
        for da, db in drop_spans:
            if db - da < 0.05:
                continue
            nxt = []
            for a, b in segs:
                if db <= a or da >= b:
                    nxt.append((a, b))
                    continue
                if da - a > 0.3:
                    nxt.append((a, da))
                if b - db > 0.3:
                    nxt.append((db, b))
            segs = nxt or segs
    vtrim = atrim = ""
    orig_len = rel_end - rel_start
    total = sum(b - a for a, b in segs)
    # Trim dead air, but never below the campaign/Shorts minimum length (mostly-action clips are left whole).
    if len(segs) > 1 and (total >= max(0.75 * (rel_end - rel_start), min_len) or (drop_spans and total >= min_len)):
        cut = WORK / f"{name}_cut.mp4"
        parts = ";".join(f"[0:v]trim={a:.3f}:{b:.3f},setpts=PTS-STARTPTS[v{i}];[0:a]atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS[a{i}]"
                         for i, (a, b) in enumerate(segs))
        joins = "".join(f"[v{i}][a{i}]" for i in range(len(segs)))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{rel_start:.3f}", "-to", f"{rel_end:.3f}", "-i", str(src),
                        "-filter_complex", f"{parts};{joins}concat=n={len(segs)}:v=1:a=1[v][a]",
                        "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
                        "-c:a", "aac", "-b:a", "192k", str(cut)], check=True, timeout=900)
        cap_words = remap_words(words, rel_start, segs)
        src, rel_start, rel_end = cut, 0.0, total
    else:
        segs, total = [(0.0, rel_end - rel_start)], rel_end - rel_start
        cap_words = [{**w, "s": w["s"] - rel_start, "e": w["e"] - rel_start} for w in words]
    teaser_t = None
    if teaser_at is not None:   # where the teaser moment lands on the (possibly trimmed) clip timeline
        rel = teaser_at - orig_start
        if len(segs) > 1:
            off = 0.0
            for a, b in segs:
                if a <= rel < b:
                    teaser_t = off + rel - a
                    break
                off += b - a
        elif 0 <= rel < total:
            teaser_t = rel
    main_hook = "" if teaser_t is not None else hook   # with a cold open the hook rides on the teaser instead
    if face is None and teaser_t is not None:
        main_hook = hook   # vertical layouts keep the hook on screen the whole time
    quiet = None
    if teaser_t is not None:   # same window _add_cold_open will cut: keep the story lines out of it
        qa = min(max(0.0, teaser_t - 0.4), max(0.0, total - 1.6))
        quiet = (qa - 0.1, qa + 1.7)
    band = HEADLINE_BAND if (headline and face and hook and not boxes) else 0
    ass_path.write_text(build_ass(cap_words, 0.0, total, main_hook, tag, disclosure, split=bool(face),
                                  setup=setup if teaser_t is not None or not face else "", ending=ending, quiet=quiet,
                                  headline=headline_text(hook, streamer) if band else "", band=band,
                                  label=label_text(hook, streamer) if boxes and hook else ""),
                        encoding="utf-8")
    if boxes:
        fc = _filter_clean(boxes[0], boxes[1], ass_path, vtrim, _probe_fps(src))
    elif face:
        fc = _filter_split(face, ass_path, vtrim, overlay_img, blur_subs, band=band)
    else:
        lay = "zoom_blur" if layout == "auto" else layout
        fc = _filter_vertical(lay, ass_path, overlay_img).replace("[0:v]", f"[0:v]{vtrim}", 1)
    log.info("render: %s layout=%s facecam=%s headline=%s segments=%d (%.1fs -> %.1fs)", name,
             "clean" if boxes else "split" if face else layout, face, bool(band), len(segs), orig_len, total)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-ss", f"{rel_start:.2f}", "-to", f"{rel_end:.2f}", "-i", str(src), *extra,
        "-filter_complex", fc, "-map", "[v]", "-map", "0:a?",
        "-af", f"{atrim}loudnorm=I=-14:TP=-1.5:LRA=11",
        "-c:v", "libx264", "-preset", "fast" if boxes else "veryfast", "-crf", "18" if boxes else "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out),
    ], check=True, timeout=1800)
    if teaser_t is not None:
        try:
            _add_cold_open(out, teaser_t, hook, bool(face), plain=bool(band))
        except Exception as e:  # noqa: BLE001
            log.warning("render: cold open failed (%s) - keeping the clip without it", str(e)[:200])
    return out


def _add_cold_open(out: Path, t: float, hook: str, split: bool, length: float = 1.6, plain: bool = False) -> None:
    """Prepend the clip's strongest moment (a 1.6 s, slightly zoomed-in excerpt with the hook) so the first second
    shows the payoff instead of the setup - the swipe-or-watch decision happens in the first 1-2 s."""
    dur = probe_duration(out)
    a = min(max(0.0, t - 0.4), max(0.0, dur - length))
    fontsdir = f":fontsdir={FONTS}" if FONTS.exists() else ""
    hook_ass = WORK / f"{out.stem}_hook.ass"
    # split layout: the hook is drawn on the teaser; vertical layouts already show it for the whole clip
    # plain: the headline band already carries the hook, so the teaser is neither zoomed (that would cut the band)
    # nor given a second hook text
    hook_ass.write_text(build_ass([], 0.0, length, hook if (split and not plain) else "", "", False, split=split),
                        encoding="utf-8")
    zoom = 1.0 if plain else 1.12
    teaser = WORK / f"{out.stem}_teaser.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.2f}", "-t", f"{length:.2f}", "-i", str(out),
                    "-filter_complex", f"[0:v]scale=iw*{zoom}:-2,crop={W}:{H},setsar=1,ass={hook_ass}{fontsdir}[v]",
                    "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", str(teaser)],
                   check=True, timeout=300)
    joined = WORK / f"{out.stem}_joined.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(teaser), "-i", str(out), "-filter_complex",
                    "[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30",
                    "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", str(joined)],
                   check=True, timeout=600)
    joined.replace(out)
    log.info("render: cold open from %.1fs added to %s", a, out.name)


def render_long(parts: list[tuple[Path, float, float, list[dict], str]], tag: str, name: str) -> Path:
    """Concatenate several moments into a 16:9 compilation with captions."""
    seg_files = []
    for i, (src, s, e, words, hook) in enumerate(parts):
        ass_path = WORK / f"{name}_{i}.ass"
        ass_path.write_text(build_ass(words, s, e, hook, tag, disclosure=(i == 0), vertical=False), encoding="utf-8")
        fontsdir = f":fontsdir={FONTS}" if FONTS.exists() else ""
        seg = WORK / f"{name}_{i}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-ss", f"{s:.2f}", "-to", f"{e:.2f}", "-i", str(src),
            "-vf", f"scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30,ass={ass_path}{fontsdir}",
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", str(seg),
        ], check=True, timeout=3600)
        seg_files.append(seg)
    lst = WORK / f"{name}_list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in seg_files))
    out = OUT / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", str(out)], check=True)
    return out


def fetch_overlay(url: str | None, key: str) -> Path | None:
    """Download a campaign overlay image once per run (cached in WORK)."""
    if not url:
        return None
    out = WORK / f"overlay_{key}.png"
    if not out.exists():
        import requests
        raw = WORK / f"overlay_{key}.src"
        raw.write_bytes(requests.get(url, timeout=60).content)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), str(out)], check=True, timeout=60)
    return out


def probe_duration(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip() or 0)
