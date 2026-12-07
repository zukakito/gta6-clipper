"""Drive inbox for source videos (owner, 7 Dec).

YouTube refuses downloads from GitHub's runners, so the owner's Mac runs a small app (Source Downloader) that watches
streamers' channels, downloads each new upload from the owner's own connection and uploads it to the Drive folder
the owner picks (e.g. "Zukakito Clips/sources/Source Downloader") with the same OAuth client as this pipeline. Because of
that, the pipeline's drive.file token can see and read those files without link sharing. Each file carries appProperties
set by the app: zk_source=source-downloader, zk_yt_id, zk_duration (seconds), zk_channel_id, zk_channel.
Every normal run looks for those files by their tag (any folder); run.py scans the newest unprocessed video (vscan)
and marks it in state/inbox.json.
"""
from __future__ import annotations

import re

from . import drive
from .common import iso, load_state, log, save_state

TAG = "appProperties has { key='zk_source' and value='source-downloader' }"
MAX_ATTEMPTS = 2


def pending() -> list[dict]:
    """Unprocessed videos in the inbox folder(s), newest first."""
    if not drive.enabled():
        return []
    svc = drive._service()
    done = load_state("inbox.json", {})
    out = []
    res = svc.files().list(q=f"{TAG} and trashed = false",
                           fields="files(id,name,appProperties,videoMediaMetadata,createdTime,size)",
                           orderBy="createdTime desc", pageSize=50, spaces="drive").execute()
    if True:
        for f in res.get("files", []):
            st = done.get(f["id"]) or {}
            if st.get("status") and not (st["status"] == "scanning" and st.get("attempts", 0) < MAX_ATTEMPTS):
                continue
            ap = f.get("appProperties") or {}
            yt = ap.get("zk_yt_id") or (re.search(r"\[([\w-]{11})\]", f["name"]) or [None, None])[1]
            if not yt:
                continue
            dur = float(ap.get("zk_duration") or 0) or int((f.get("videoMediaMetadata") or {}).get("durationMillis") or 0) / 1000
            out.append({"file_id": f["id"], "name": f["name"], "yt_id": yt, "duration": dur,
                        "channel_id": ap.get("zk_channel_id", ""), "channel": ap.get("zk_channel", ""),
                        "created": f.get("createdTime", "")})
    out.sort(key=lambda x: x["created"], reverse=True)
    if out:
        log.info("inbox: %d new source video(s): %s", len(out), "; ".join(f'{x["channel"]} {x["name"]}' for x in out[:5]))
    return out


def mark(item: dict, status: str, **extra) -> None:
    done = load_state("inbox.json", {})
    prev = done.get(item["file_id"]) or {}
    attempts = prev.get("attempts", 0) + (1 if status == "scanning" else 0)
    done[item["file_id"]] = {"status": status, "yt_id": item["yt_id"], "name": item["name"], "channel": item["channel"],
                             "at": iso(), "attempts": attempts, **extra}
    save_state("inbox.json", done)
    log.info("inbox: %s -> %s", item["name"], status)
