"""Source videos the owner uploads to Google Drive when YouTube blocks the runner (owner, 5 Dec).

The owner downloads the video on his own computer, uploads it to Drive and shares it as "anyone with the link can
view". A vscan part "yt:<youtube id>=gdrive:<drive file id>@<a>-<b>" registers it in state/drive_sources.json, and from
then on every download of that video (scout, render, re-runs) cuts from the Drive copy instead of asking YouTube.
The pipeline's own Drive token (scope drive.file) cannot read files the owner uploaded by hand, hence the public link.
Files uploaded by the owner's Mac app (Source Downloader, 7 Dec) use the same OAuth client, so they are read through
the Drive API with the pipeline's token first, no link sharing needed (see inbox.py).
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

from .common import WORK, load_state, log, save_state

_lock = threading.Lock()


def _map() -> dict:
    return load_state("drive_sources.json", {})


def register(url: str, file_id: str) -> None:
    m = _map()
    m[url] = file_id
    save_state("drive_sources.json", m)
    log.info("localsrc: %s -> Drive file %s", url, file_id)


def has(url: str) -> bool:
    return url in _map()


def _api_download(fid: str, dest: Path) -> bool:
    """Download through the Drive API with the pipeline's own token (works for files our OAuth client created)."""
    import urllib.request

    from . import drive
    if not drive.enabled():
        return False
    try:
        req = urllib.request.Request(f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media&acknowledgeAbuse=true",
                                     headers={"Authorization": f"Bearer {drive.access_token()}"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            while chunk := r.read(8 << 20):
                f.write(chunk)
        return True
    except Exception as e:  # noqa: BLE001
        log.info("localsrc: Drive API download of %s not possible (%s), trying the public link", fid, str(e)[:150])
        dest.unlink(missing_ok=True)
        return False


def _full(url: str) -> Path | None:
    fid = _map().get(url)
    if not fid:
        return None
    out = WORK / f"drive_{fid}.mp4"
    with _lock:   # the scout cuts several hours in parallel; download the file once
        if not out.exists():
            tmp = out.with_suffix(".part")
            if not _api_download(fid, tmp):
                subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp),
                                f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"],
                               check=True, timeout=1800)
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(tmp)], capture_output=True, text=True)
            if probe.returncode != 0 or not probe.stdout.strip():
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"Drive file {fid} is not a video - is it shared as 'anyone with the link'?")
            tmp.rename(out)
            log.info("localsrc: downloaded Drive file %s (%.0f s)", fid, float(probe.stdout.strip()))
    return out


def cut(url: str, start: float, end: float, out: Path, height: int | None = None) -> bool:
    """Cut [start, end] of a Drive-backed video into "out". Returns False when the video has no Drive copy."""
    src = _full(url)
    if src is None:
        return False
    vf = ["-vf", f"scale=-2:{height}"] if height else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, start):.2f}", "-i", str(src),
                    "-t", f"{max(0.5, end - start):.2f}", *vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)], check=True, timeout=1800)
    return True
