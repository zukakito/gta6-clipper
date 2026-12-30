"""One pipeline pass: scout -> find moments -> render -> upload -> submit. Safe to run every 30 min.

python -m pipeline.run                 # normal pass
python -m pipeline.run --scout-only    # only refresh campaign discovery
python -m pipeline.run --no-scout
"""
from __future__ import annotations

import argparse
import re
import datetime as dt
import time
import traceback

from . import (curate, drive, highlights, llm, prefilter, publish, render, review, safety, scene, scout, screen, sources,
               submit, transcript, vscout)
from .common import OUT, campaigns, iso, load_state, log, now, parse_iso, save_state, settings, slug

RUN_BUDGET_SEC = 50 * 60
SCAN_CHUNK_SEC = 3600           # analyse at most 1 h of new VOD per VOD per run
FIRST_LOOK_SEC = 6 * 3600       # on first sight of a long marathon VOD, start 6 h from the end
MAX_LAG_SEC = 3 * 3600          # if we fall more than 3 h behind a live VOD, jump to the newest hour
LIVE_EDGE_SEC = 90              # don't analyse the last 90 s of a live VOD (still being written)
BACKFILL_WINDOW_SEC = 24 * 3600 # backfill skipped parts of the last 24 h of each recent VOD (2-day lookback)


def _blocks_moment(p: dict) -> bool:
    """12 Dec (owner: backfill older Foltyn videos if we haven't posted the moment ourselves): a render only blocks
    nearby moments while it is fresh (48 h) or when it really went out. Publishing happens on the Mac, so every
    render here is privacy dry_run; state/published.json (written from the Mac) lists what was actually published."""
    if p.get("published") or p.get("privacy") != "dry_run":
        return True
    try:
        return parse_iso(p["posted_at"]) > now() - dt.timedelta(hours=48)
    except (KeyError, ValueError, TypeError):
        return True


def _with_published(posted: list[dict]) -> list[dict]:
    pub = load_state("published.json", [])
    return posted + [{"vod_url": x["vod_url"], "vod_offset": x["t"], "published": True} for x in pub]


def _requeue_ok(x: dict) -> bool:
    """12 Dec backfill: a re-scan of an older video may queue a moment again if it was only skipped for timing
    (expired, too close to another clip) or rendered more than 48 h ago and never published (published.json and the
    Mac's tracking check stop real duplicates). Moments rejected for content stay rejected."""
    st, why = x.get("status", ""), str(x.get("reason", ""))
    if st == "stale" or why.startswith("too close"):
        return True
    # 16 Dec: moments lost to a map/menu/HUD stretch or to a cut that missed the payoff were found before the
    # jump-cut and payoff-window fixes; a re-scan may try them once more (only those found before the fix)
    if st == "rejected" and x.get("found_at", "") < "2026-12-16T15:00" and (
            "[failed: hud" in why or "gta_gameplay" in why or "HUD/weapon wheel" in why or "quality gate" in why
            or why.startswith("final judge")):
        return True
    if st in ("rendered", "posted"):
        try:
            return parse_iso(x.get("found_at", "")) < now() - dt.timedelta(hours=48)
        except (ValueError, TypeError):
            return False
    return False


def _posted_today(posted: list[dict]) -> list[dict]:
    day_ago = now() - dt.timedelta(hours=24)
    return [p for p in posted if p.get("privacy") != "dry_run" and parse_iso(p["posted_at"]) > day_ago]


def _campaign_priority(c: dict) -> float:
    if c.get("type") == "pool":
        return 2.0 + (c.get("pool_usd", 0) / 10000)
    return float(c.get("cpm") or 0.5)


GTA_RE = re.compile(r"grand\s*theft\s*auto|\bgta\b|\bgta\s*(?:vi|6)\b", re.I)


def _gta_ranges(v: dict) -> list[tuple[float, float]] | None:
    """Time ranges of the VOD where GTA was being played, from its game chapters.
    None = the VOD has no chapter info (Kick, YouTube): allow everything and rely on the other checks."""
    chapters = v.get("chapters") or []
    if not chapters:
        return None
    end_default = v.get("duration") or 10 ** 9
    return [(a, b or end_default) for a, b, title in chapters if GTA_RE.search(title or "")]


def _merge(iv: list) -> list:
    out = []
    for a, b in sorted([float(a), float(b)] for a, b in iv):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _scan(c: dict, v: dict, st: dict, start: float, end: float, candidates: list[dict], clip_cfg: dict,
          backfill: bool = False) -> bool:
    """Find candidate moments in [start, end] of one VOD and remember that range as scanned.
    Returns False (range left unscanned, retried on a later run) when the VOD's audio/chat could not be read."""
    gta = _gta_ranges(v)
    if gta == []:   # the VOD says which games were played and none of them is GTA
        log.info("discover: %s has no GTA segment (%s) - skipping", v["url"],
                 ", ".join(sorted({ch[2] for ch in v.get("chapters") or []}))[:120])
        peaks = []
    else:
        sdir = transcript.speech_dir(v["id"], start) if transcript.enabled_for(c) else None
        peaks = highlights.find_peaks(v["url"], start, end, v["id"], k=clip_cfg["highlights_per_vod"], speech_dir=sdir)
        if peaks is not None and vscout.enabled_for(c, settings()):   # 4 Dec: a video model watches the stretch
            try:
                for m in vscout.scout(c, v, start, end, curate.streamer_name(c), settings()):
                    near = next((p for p in peaks if abs(p["t"] - m["t"]) < 45), None)
                    if near:
                        ws, we = min(near["win_start"], m["win_start"]), max(near["win_end"], m["win_end"])
                        near.update({k: m[k] for k in ("funny", "quote", "why", "src")}, t_funny=m["t"],
                                    score=max(near["score"], m["score"]), win_start=ws, win_end=min(we, ws + 100))
                    else:
                        peaks.append(m)
            except Exception as e:  # noqa: BLE001
                log.warning("discover: video scout failed on %s: %s", v["id"], e)
        if peaks is not None and sdir is not None:   # also read what was said: quiet funny moments have no peak
            try:
                for m in transcript.scout(c, v, start, end, sdir, curate.streamer_name(c)):
                    near = next((p for p in peaks if abs(p["t"] - m["t"]) < 45), None)
                    if near:   # a peak and the transcript agree: one window covering both, note why it's funny
                        ws, we = min(near["win_start"], m["win_start"]), max(near["win_end"], m["win_end"])
                        near.update({k: m[k] for k in ("funny", "quote", "why")}, t_funny=m["t"],
                                    score=max(near["score"], m["score"]), win_start=ws, win_end=min(we, ws + 100))
                    else:
                        peaks.append(m)
            except Exception as e:  # noqa: BLE001
                log.warning("discover: transcript scout failed on %s: %s", v["id"], e)
        if peaks is None:   # neither chat nor audio could be read: retry this stretch on a later run
            key = str(int(start))
            fails = st.setdefault("fails", {})
            fails[key] = fails.get(key, 0) + 1
            if fails[key] < 3:
                log.warning("discover: could not analyse %s %.0f-%.0fs (try %d/3), will retry",
                            v["id"], start, end, fails[key])
                return False
            log.warning("discover: giving up on %s %.0f-%.0fs after 3 tries", v["id"], start, end)
            peaks = []
        if gta is not None:
            kept = [p for p in peaks if any(a <= p["t"] <= b for a, b in gta)]
            if len(kept) < len(peaks):
                log.info("discover: dropped %d moment(s) outside GTA segments of %s", len(peaks) - len(kept), v["id"])
            peaks = kept
    known = [x["t"] for x in candidates if x.get("vod_id") == v["id"]]
    for p in peaks:
        if any(abs(p["t"] - t) < 90 for t in known):   # backfill can overlap earlier scans: no duplicate moments
            continue
        candidates.append({"campaign_id": c["id"], "vod_id": v["id"], "vod_url": v["url"],
                           "vod_title": v["title"], **p, "found_at": iso(), "status": "new",
                           **({"backfill": True} if backfill else {})})
    st["scanned"] = _merge((st.get("scanned") or []) + [[start, end]])
    st["last_scan"] = iso()
    return True


def _backfill_gap(st: dict, edge: float) -> tuple[float, float] | None:
    """Newest unscanned stretch inside the last BACKFILL_WINDOW_SEC of the VOD (the live scanner jumps ahead when it
    falls behind and only looks at the last hour of a VOD it first sees after the stream, so most of long streams
    used to be skipped). Returns at most SCAN_CHUNK_SEC, newest part first."""
    lo = max(0.0, edge - BACKFILL_WINDOW_SEC)
    cur = edge
    for a, b in reversed(_merge(st.get("scanned") or [])):
        if b < cur - 60 and b >= lo:
            return max(b, cur - SCAN_CHUNK_SEC, lo), cur
        cur = min(cur, a)
        if cur <= lo:
            return None
    if cur - lo > 60:
        return max(lo, cur - SCAN_CHUNK_SEC), cur
    return None


def discover_moments(cfg: dict, vod_state: dict, candidates: list[dict], deadline: float) -> None:
    clip_cfg = cfg["clipping"]
    seen = []   # (campaign, vod) pairs for the backfill pass
    failed = set()   # VODs whose audio/chat could not be read this run: don't keep retrying them
    for c in sorted(campaigns(), key=_campaign_priority, reverse=True):
        for src in c.get("sources") or []:
            if time.time() > deadline:
                return
            if "youtube.com" in src and c.get("youtube_channel_id"):
                # 8 Dec: YouTube bot-blocks the runner, so these probes only cost ~30 s per run. Uploads from this
                # channel arrive through the Drive inbox (Mac Downloader) instead.
                log.info("discover: %s comes via the Drive inbox - not probing YouTube from the runner", src)
                continue
            try:
                vods = sources.recent_vods(src, clip_cfg["vod_lookback_hours"], since=c.get("source_since"))
            except Exception as e:  # noqa: BLE001
                log.warning("discover: %s failed: %s", src, e)
                continue
            for v in vods:
                st = vod_state.setdefault(v["id"], {"url": v["url"], "title": v["title"], "scanned_until": None})
                if st.get("scanned_until") is not None and not st.get("scanned"):   # state from before 29 Nov
                    st["scanned"] = [[max(0.0, st["scanned_until"] - SCAN_CHUNK_SEC), st["scanned_until"]]]
                dur = v["duration"] or 0
                if dur < 120:
                    log.info("discover: skipping %s (duration %.0fs unknown/too short)", v["url"], dur)
                    continue
                edge = dur - (LIVE_EDGE_SEC if v["is_live"] else 0)
                seen.append((c, v, st, edge))
                start = st["scanned_until"] if st["scanned_until"] is not None else max(0.0, edge - FIRST_LOOK_SEC)
                if edge - start > MAX_LAG_SEC:   # fresh moments earn far more than old ones: newest hour first
                    start = edge - SCAN_CHUNK_SEC
                new = edge - start
                if new < 60 or (v["is_live"] and new < 600):
                    continue  # wait for at least 10 new minutes on live VODs
                end = min(edge, start + SCAN_CHUNK_SEC)
                if _scan(c, v, st, start, end, candidates, clip_cfg):
                    st["scanned_until"] = end
                else:
                    failed.add(v["id"])
                save_state("vods.json", vod_state)
                save_state("candidates.json", candidates)

    # Backfill: with time left, scan skipped hours of recent VODs (newest first, one hour per VOD per round,
    # round-robin until the deadline) from the last BACKFILL_WINDOW_SEC. Moments from the last 1-2 days are
    # still fine for the campaigns and keep the channel posting.
    if not clip_cfg.get("backfill", True):
        return
    progress = True
    while progress:
        progress = False
        for c, v, st, edge in seen:
            if time.time() > deadline:
                return
            if v["id"] in failed:
                continue
            top = st.get("scanned_until")   # only behind the live scanner, which handles the newest minutes
            gap = _backfill_gap(st, min(edge, top) if top is not None else edge)
            if not gap:
                continue
            progress = True
            log.info("backfill: %s %.0f-%.0fs", v["id"], gap[0], gap[1])
            try:
                if not _scan(c, v, st, gap[0], gap[1], candidates, clip_cfg, backfill=True):
                    failed.add(v["id"])
            except Exception as e:  # noqa: BLE001
                log.warning("backfill: %s failed: %s", v["id"], e)
                st["scanned"] = _merge((st.get("scanned") or []) + [list(gap)])   # don't retry a broken stretch forever
            save_state("vods.json", vod_state)
            save_state("candidates.json", candidates)


def _hint(cand: dict) -> str:
    """Why the transcript scout flagged a moment (empty for plain chat/audio peaks)."""
    if not cand.get("why"):
        return ""
    t = cand.get("t_funny", cand["t"])
    if cand.get("src") == "video":   # 4 Dec audit: this is what a video model SAW, not something he said
        return (f'a video model watching the stream saw this ON SCREEN around second {t - cand["win_start"]:.0f}: '
                f'{cand.get("quote", "")} ({cand["why"]}). It is a visual event, so the transcript may not mention it - '
                f'check it in the video/frames, and the cut must include that second.')
    return f'around second {t - cand["win_start"]:.0f}: "{cand.get("quote", "")}" - {cand["why"]}'


def _snap_end(words: list[dict], start: float, end: float, win_len: float, hard_max: float,
              floor: float | None = None) -> float:
    """Don't end a cut in the middle of a sentence (4 Dec: the Foltyn snake clip stopped on "in their-").
    If speech runs across the end, extend to the next pause (gap >= 0.45 s) when that is at most 4 s away and keeps
    the Short within hard_max. Otherwise only nudge: back to a pause no earlier than "floor" (default end - 1.5 s),
    or forward to the end of the word being spoken. 5 Dec: the first version pulled cuts back up to 17 s when the
    streamer talked non-stop and cut off the payoff (snake 31.2 -> 14.0 s, cop shot 38.4 -> 32.8 s)."""
    floor = end - 1.5 if floor is None else max(floor, end - 1.5)
    ws = sorted((w for w in words if w["e"] > start), key=lambda w: w["s"])
    if not ws:
        return end
    if not any(w["s"] - 0.35 < end < w["e"] + 0.35 for w in ws):
        return end
    i = next((k for k, w in enumerate(ws) if w["e"] + 0.35 > end), None)
    if i is None:
        return end
    k = i
    while k + 1 < len(ws) and ws[k + 1]["s"] - ws[k]["e"] < 0.45:
        k += 1
    new_end = ws[k]["e"] + 0.3
    if new_end - end <= 4.0 and new_end - start <= hard_max and new_end <= win_len:
        return round(new_end, 2)
    for j in range(i - 1, -1, -1):
        e = ws[j]["e"] + 0.3
        if e < floor:
            break
        if ws[j + 1]["s"] - ws[j]["e"] >= 0.45 and e - start >= 12:
            return round(e, 2)
    w_end = ws[i]["e"] + 0.15   # finish the word being spoken
    if w_end - end <= 1.5 and w_end - start <= hard_max and w_end <= win_len:
        return round(max(end, w_end), 2)
    return end


def _ab_pick(clip_cfg: dict) -> tuple[str, dict]:
    """7 Dec test plan: the running A/B test (settings clipping.ab_test). The variant with fewer finished clips goes
    next, so A and B alternate; its settings override the clipping defaults for that clip."""
    ab = clip_cfg.get("ab_test") or {}
    variants = ab.get("variants") or {}
    if not variants:
        return "", {}
    name = str(ab.get("name") or "test")
    if ab.get("start") and (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5, minutes=30)).date().isoformat() < str(ab["start"]):
        return "", {}   # 13 Dec: a test can be set up ahead of its week
    counts = load_state("abtest.json", {}).get(name, {})
    v = min(sorted(variants), key=lambda k: counts.get(k, 0))
    return f"{name}:{v}", dict(variants.get(v) or {})


def _ab_count(label: str) -> None:
    if not label:
        return
    name, v = label.split(":", 1)
    st = load_state("abtest.json", {})
    st.setdefault(name, {})
    st[name][v] = st[name].get(v, 0) + 1
    save_state("abtest.json", st)


def produce(cfg: dict, candidates: list[dict], posted: list[dict], deadline: float) -> int:
    camp = {c["id"]: c for c in campaigns()}
    p_cfg, clip_cfg = cfg["posting"], cfg["clipping"]
    made = 0
    queue = [x for x in candidates if x["status"] == "new" and x["campaign_id"] in camp]
    # Freshest + strongest first; stale moments (>36 h) are dropped - launch-week clips age fast.
    queue.sort(key=lambda x: (-parse_iso(x["found_at"]).timestamp() // 3600, -x["score"]))
    # 5 Dec: YouTube blocked the runner ("confirm you're not a bot" / "content isn't available") after a day of heavy
    # re-runs. Be gentle: at most N YouTube downloads per run, and stop touching YouTube for the rest of the run as
    # soon as one download is refused (the moments stay queued for a later run).
    yt_blocked, yt_downloads = False, 0
    yt_cap = int(clip_cfg.get("max_youtube_downloads_per_run", 6))
    for cand in queue:
        if time.time() > deadline or made >= p_cfg["max_uploads_per_run"]:
            break
        if p_cfg.get("require_llm", True) and not llm.available():
            log.warning("produce: no LLM provider is answering (quota/outage) - leaving %d moments queued", len(queue))
            break
        if parse_iso(cand["found_at"]) < now() - dt.timedelta(hours=36):
            cand["status"] = "stale"
            continue
        today = _posted_today(posted)
        if len(today) >= p_cfg["max_uploads_per_day"]:
            log.info("daily upload cap reached (%d)", len(today))
            break
        if today and (now() - max(parse_iso(p["posted_at"]) for p in today)).total_seconds() < p_cfg["min_minutes_between_uploads"] * 60:
            log.info("spacing uploads; next run will continue")
            break

        c = camp[cand["campaign_id"]]
        gap = clip_cfg.get("min_gap_same_vod_sec", 360)   # no near-duplicate clips from the same part of a stream
        if str(cand.get("vod_id", "")).startswith("youtube:"):   # 5 Dec: 15-20 min edited videos, dense with moments
            gap = clip_cfg.get("min_gap_same_video_sec", 45)
        if any(p.get("vod_url") == cand["vod_url"] and abs(float(p.get("vod_offset") or -1e9) - cand["t"]) < gap
               and _blocks_moment(p) for p in _with_published(posted)):
            cand["status"], cand["reason"] = "rejected", f"too close to an existing clip from this VOD (<{gap}s)"
            continue
        if c.get("format") == "long":
            made += produce_long(c, candidates, posted, cfg)
            continue
        name = f'{c["id"]}_{slug(cand["vod_id"], 20)}_{int(cand["t"])}'
        from . import localsrc
        is_yt = str(cand.get("vod_id", "")).startswith("youtube:") and not localsrc.has(cand["vod_url"])
        if is_yt and c.get("youtube_channel_id"):
            # 8 Dec: no Drive copy and the runner can't download YouTube - don't retry a download that will fail
            cand["status"], cand["reason"] = "stale", "YouTube video not on Drive (runner is bot-blocked); use the inbox"
            log.info("skipped %s: %s", name, cand["reason"])
            continue
        if is_yt and (yt_blocked or yt_downloads >= yt_cap):
            continue
        yt_downloads += is_yt
        ab_label, ab_over = _ab_pick(clip_cfg)
        ccfg = {**clip_cfg, **ab_over}   # this clip's settings (the A/B variant's length, headline, ...)
        try:
            src = render.download_section(cand["vod_url"], cand["win_start"], cand["win_end"], name)
            words = render.transcribe(src, clip_cfg["whisper_model"], fallback=clip_cfg.get("whisper_fallback", "small"))
            cand["heard"] = " ".join(w["w"] for w in words)[:700]   # audit trail: lets each check verify rejections
            if len(words) < curate.MIN_WORDS:   # cheap check first: idle/sleeping moments have no speech
                cand["status"], cand["reason"] = "rejected", f"too little speech ({len(words)} words)"
                log.info("rejected %s: no speech", name)
                continue
            win_len = render.probe_duration(src)
            ok, why = safety.gameplay_ok(src, 0, win_len, max_dead=0.65)   # cheap: skip mostly-black windows; the cut itself is checked at 0.25 later (4 Dec: 0.4 dropped dark night moments)
            if not ok:
                cand["status"], cand["reason"] = "rejected", why
                log.info("rejected %s before curate: %s", name, why)
                continue
            text = " ".join(w["w"] for w in words)
            slurs = prefilter.slur_count(text)   # free: campaigns ban hate speech, the judge rejected every such window
            if slurs >= clip_cfg.get("max_slurs", 3):
                cand["status"], cand["reason"] = "rejected", f"prefilter: {slurs} slurs in the window"
                log.info("rejected %s before curate: %d slurs", name, slurs)
                continue
            seen = scene.describe(src, 0, win_len, curate.streamer_name(c), cfg)   # one vision call: what's on screen
            if seen.get("summary"):
                cand["seen"] = {k: seen.get(k) for k in ("summary", "events", "action", "gameplay", "model")}
            if seen.get("gameplay") is False and not str(cand.get("vod_id", "")).startswith("youtube:"):
                # 8 Dec: streams tagged GTA VI often show other apps/games (Dasgas: Umingle, Amazon, Discord,
                # Fortnite). Stop here instead of spending the quick check, OCR, video judge and curate on it.
                cand["status"], cand["reason"] = "rejected", f"no GTA 6 on screen: {str(seen.get('summary'))[:160]}"
                log.info("rejected %s before curate: %s", name, cand["reason"])
                continue
            maybe, why = prefilter.quick_check(text, curate.streamer_name(c), clip_cfg, seen["text"])   # small model
            if not maybe:
                cand["status"], cand["reason"] = "rejected", f"prefilter: {why or 'nothing happens'}"
                log.info("rejected %s by quick check: %s", name, why)
                continue
            ocr = screen.screen_text(src, 0, win_len) if clip_cfg.get("ocr", True) else []
            wvid = None
            if clip_cfg.get("video_judges"):   # 4 Dec: the first judge watches the window instead of 4 stills
                try:
                    wvid = vscout._encode(src, 0, win_len, fps=1, width=480)
                except Exception as e:  # noqa: BLE001
                    log.warning("curate: could not encode the window for the video judge (%s)", e)
            meta = curate.curate(c, words, win_len, cand["t"] - cand["win_start"], ccfg,
                                 images=curate.frames(src, 0, win_len, n=4),
                                 require_llm=p_cfg.get("require_llm", True), screen_lines=screen.as_prompt(ocr),
                                 scene_text=seen["text"], hint=_hint(cand), video=wvid)
            if meta.get("defer"):
                cand["deferrals"] = cand.get("deferrals", 0) + 1
                if cand["deferrals"] >= 6:
                    cand["status"], cand["reason"] = "stale", meta["reason"]
                log.info("deferred %s: %s", name, meta["reason"])
                continue
            if not meta.get("keep", True):
                cand["status"] = "rejected"
                cand["reason"] = meta.get("reason")
                cand["judge"] = {k: meta.get(k) for k in ("score", "what_happens", "start", "end", "judged_by")
                                 if meta.get(k) is not None}
                continue
            if cand.get("src") == "video":   # 4 Dec audit: cuts missed the moment the scout saw - keep its peak inside
                pk = cand.get("t_funny", cand["t"]) - cand["win_start"]
                if not (meta["start"] + 1.0 <= pk <= meta["end"] - 1.5):
                    ln = meta["end"] - meta["start"]
                    s0 = max(0.0, min(win_len - ln, pk - 0.6 * ln))
                    log.info("cut moved to include the scout's moment at %.0fs: %.1f-%.1f -> %.1f-%.1f", pk,
                             meta["start"], meta["end"], s0, s0 + ln)
                    meta["start"], meta["end"] = round(s0, 2), round(s0 + ln, 2)
                    if meta.get("teaser") is not None and not (meta["start"] <= meta["teaser"] <= meta["end"]):
                        meta["teaser"] = round(pk, 2)
            floor = None
            if cand.get("src") == "video":   # never end before the moment the scout saw
                floor = cand.get("t_funny", cand["t"]) - cand["win_start"] + 2.0
            snapped = _snap_end(words, meta["start"], meta["end"], win_len, float(ccfg.get("short_max_sec", 30)) + 2,
                                floor)
            if snapped != meta["end"]:
                log.info("cut end moved to a pause: %.1f -> %.1f", meta["end"], snapped)
                meta["end"] = snapped
            cut_said = " ".join(w["w"] for w in words if meta["start"] <= w["s"] <= meta["end"])
            cut_ocr = " | ".join(t for ts, t in ocr if meta["start"] - 2 <= ts <= meta["end"] + 2)
            spoiler = curate.SPOILER_OCR.search(cut_ocr)
            if spoiler and spoiler.group(0).lower() == "died" and re.search(r"\bfailed\b", cut_ocr, re.I):
                spoiler = None   # "FAILED - MONTY DIED" is a mission-fail screen (a fail clip), not a story death
            bad = curate.BANNED_TOPIC.search(cut_said) or spoiler
            if bad:   # said on stream / shown in game subtitles inside the cut: unsafe topic or a character death
                cand["status"], cand["reason"] = "rejected", f"unsafe topic or story spoiler in the cut: {bad.group(0)!r}"
                log.info("rejected %s: %s", name, cand["reason"])
                continue
            fj = cfg.get("final_judge") or {}
            if fj.get("enabled"):   # 3 Dec: a stronger model decides if the cut is worth posting and writes the hook
                cap = int(fj.get("max_per_vod_day", 3))
                recent = [p for p in posted if p.get("vod_url") == cand["vod_url"] and p.get("privacy") != "dry_run"
                          and parse_iso(p["posted_at"]) > now() - dt.timedelta(hours=24)]   # 4 Dec: unposted test renders don't count
                if len(recent) >= cap:
                    cand["status"], cand["reason"] = "rejected", f"already {len(recent)} clips from this stream today"
                    log.info("rejected %s: %s", name, cand["reason"])
                    continue
                vid = None
                if any(str(m).startswith("video:") for m in fj.get("models") or []):
                    try:
                        vid = vscout._encode(src, meta["start"], meta["end"] - meta["start"], fps=2, width=640)
                    except Exception as e:  # noqa: BLE001
                        log.warning("final judge: could not encode the cut (%s)", e)
                fin = curate.final_judge(c, words, meta, curate.frames(src, meta["start"], meta["end"], n=4), fj,
                                         hint=_hint(cand), video=vid, hook_style=ccfg.get("hook_style", ""))
                if fin is None:
                    cand["deferrals"] = cand.get("deferrals", 0) + 1
                    if cand["deferrals"] >= 6:
                        cand["status"], cand["reason"] = "stale", "final judge never answered"
                    log.info("deferred %s: final judge unavailable", name)
                    continue
                cand["final"] = {k: fin.get(k) for k in ("overall", "stop_scroll", "payoff", "clarity", "reason",
                                                          "hook", "title", "model")}
                cand["judge"] = {k: meta.get(k) for k in ("score", "what_happens", "start", "end", "judged_by")
                                 if meta.get(k) is not None}
                if fin["overall"] < float(fj.get("min_score", 8)):
                    cand["status"] = "rejected"
                    cand["reason"] = f"final judge {fin['overall']:g}: {str(fin.get('reason'))[:250]}"
                    log.info("final judge rejected %s: %s", name, cand["reason"])
                    continue
                curate.apply_copy(c, meta, fin)
                meta["final"] = cand["final"]
            ok, why = curate.quality_gate(c, src, words, meta["start"], meta["end"])
            if ok:
                ok, why = safety.check(src, meta["start"], meta["end"])   # local NSFW / idle / censor check
            if ok:
                ok, why = safety.gameplay_ok(src, meta["start"], meta["end"])   # no long black/loading screens
            if not ok:
                cand["status"] = "rejected"
                cand["reason"] = why
                log.info("quality gate rejected %s: %s", name, why)
                continue
            words = render.refine_words(src, words, meta["start"], meta["end"], clip_cfg.get("caption_model", "medium"),
                                        prompt=f"{curate.streamer_name(c)} playing GTA 6.",
                                        fallback=clip_cfg.get("caption_fallback", "medium"))
            if ccfg.get("title_tag_first"):
                meta["title"] = curate.tag_first(meta["title"], c)
            meta["description"] = curate.first_line(meta.get("description") or "", c)
            recopied = hud_done = False
            for hud_try in range(3):   # 7 Dec: one re-render that trims a weapon wheel / HUD out; 12 Dec: one for wording
                out = render.render_short(src, meta["start"], meta["end"], words, meta["hook"],
                                          c.get("overlay_text") or "", bool(c.get("paid_disclosure")),
                                          c.get("layout") or clip_cfg["layout"], name,
                                          overlay_img=render.fetch_overlay(c.get("overlay_image_url"), c["id"]),
                                          min_len=ccfg["short_min_sec"],
                                          teaser_at=meta.get("teaser") if clip_cfg.get("cold_open", True) else None,
                                          facecam_box=c.get("facecam"), facecam_border=c.get("facecam_border"),
                                          setup=meta.get("setup_line") or "", ending=meta.get("end_line") or "",
                                          blur_subs=bool(clip_cfg.get("blur_game_subs", True)),
                                          headline=bool(ccfg.get("headline_bar")), streamer=curate.streamer_name(c),
                                          drop_spans=meta.get("drop_spans"), clean=bool(ccfg.get("clean_layout")))
                rv = review.review_clip(out, meta, words, curate.streamer_name(c), cfg.get("review", {}))
                fix = None
                wording_only = (rv.get("verdict") == "reject" and rv.get("hook_matches") is False
                                and rv.get("gta_gameplay") is not False and rv.get("clear_picture") is not False
                                and rv.get("brand_safe") is not False and rv.get("hud_allowed") is not False
                                and float(rv.get("score") or 0) >= float(cfg.get("review", {}).get("min_score", 6)))
                if wording_only and not recopied:
                    recopied = True
                    if ccfg.get("title_tag_first"):
                        meta["title"] = re.sub(r"^(@\w+\s+)+", "", meta["title"])
                    changed = curate.recopy(c, meta, words, rv.get("reason"))
                    if ccfg.get("title_tag_first"):
                        meta["title"] = curate.tag_first(meta["title"], c)
                    if changed:
                        log.info("vision review: wording only (%s) - re-rendering with grounded text",
                                 str(rv.get("reason"))[:160])
                        continue
                if not hud_done and rv.get("verdict") == "reject" and rv.get("hud_allowed") is False:
                    hud_done = True
                    fix = _hud_trim(meta, rv, float(ccfg["short_min_sec"]),
                                    1.6 if clip_cfg.get("cold_open", True) and meta.get("teaser") is not None else 0.0,
                                    words, float((cfg.get("review", {}).get("hud") or {}).get("trim_opening_speech_sec", 0)))
                early = rv.get("verdict") != "reject" and any(a < 2.0 for a, _ in rv.get("screen_spans") or [])
                if not fix and not meta.get("drop_spans") and (rv.get("verdict") == "reject" or early):
                    # 16 Dec: also when the reviewer keeps a clip that OPENS on a map/menu screen (jet _213)
                    cold = 1.6 if clip_cfg.get("cold_open", True) and meta.get("teaser") is not None else 0.0
                    drops = _screen_drops(meta, rv, float(ccfg["short_min_sec"]), cold)
                    if drops is None and cold and any(b <= cold + 0.4 for _, b in rv.get("hud_spans") or []):
                        drops = []   # HUD only in the cold-open teaser (heli _544): drop the teaser instead
                    if drops is not None:
                        if any(b <= cold + 0.4 for _, b in (rv.get("hud_spans") or []) + (rv.get("screen_spans") or [])):
                            meta["teaser"] = None
                        meta["drop_spans"] = drops or [[0.0, 0.0]]
                        log.info("map/menu/HUD stretches in the cut: re-rendering without %s (Short-relative %s)",
                                 drops, (rv.get("screen_spans") or []) + (rv.get("hud_spans") or []))
                        continue
                if not fix:
                    break
                log.info("HUD in the cut (%s): re-rendering %.1f-%.1f as %.1f-%.1f%s", rv.get("hud_reason"),
                         meta["start"], meta["end"], fix[0], fix[1], " without the cold open" if fix[2] else "")
                meta["start"], meta["end"] = fix[0], fix[1]
                if fix[2] or meta.get("teaser") is None or not meta["start"] <= meta["teaser"] <= meta["end"]:
                    meta["teaser"] = None
            if rv.get("verdict") == "reject":   # the vision reviewer saw the hook/picture doesn't hold up
                cand["status"], cand["reason"] = "rejected", f"vision review: {str(rv.get('reason'))[:300]}"
                log.info("vision review rejected %s: %s", name, rv.get("reason"))
                continue
            meta["review"] = rv
            meta["paid"] = bool(c.get("paid_disclosure"))
            meta["playlist"] = f"{curate.streamer_name(c)} GTA 6 Moments"
            meta["streamer"] = curate.streamer_name(c)
            meta["ab_test"] = ab_label
            stored = drive.save(out, meta, c, {"vod_url": cand["vod_url"], "offset": cand["win_start"] + meta["start"]},
                                cfg.get("storage", {}).get("drive_folder", "Zukakito Clips"))
            res = publish.publish(out, meta, cfg)
            sub = submit.submit(c, res or {})
            rec = {"campaign_id": c["id"], "file": out.name, "title": meta["title"], "posted_at": iso(),
                   "vod_url": cand["vod_url"], "vod_offset": cand["win_start"] + meta["start"],
                   "submission": sub, "drive": stored, "ab_test": ab_label, **(res or {})}
            posted.append(rec)
            _ab_count(ab_label)
            cand["status"] = "posted" if res and res.get("privacy") != "dry_run" else "rendered"
            made += 1
            save_state("posted.json", posted)
            log.info("DONE %s -> %s (%s)", meta["title"], rec.get("url"), sub)
        except Exception as e:  # noqa: BLE001
            if "yt-dlp" in str(e) and is_yt:
                yt_blocked = True
                log.warning("YouTube refused a download - no more YouTube downloads this run")
            if "yt-dlp" in str(e) and cand.get("deferrals", 0) < 4:
                # 5 Dec: YouTube sometimes answers the runner with "Sign in to confirm you're not a bot" for a while
                # even with valid cookies; that is temporary, so try the moment again in a later run.
                cand["deferrals"] = cand.get("deferrals", 0) + 1
                cand["error"] = f"download failed, will retry ({cand['deferrals']}/4)"
                log.warning("download failed for %s (attempt %d), will retry next run", name, cand["deferrals"])
                continue
            cand["status"] = "error"
            cand["error"] = f"{type(e).__name__}: {e}"[:500]
            log.error("produce failed for %s: %s\n%s", name, e, traceback.format_exc())
        finally:
            save_state("candidates.json", candidates)
    return made



def _screen_drops(meta: dict, rv: dict, min_len: float, cold: float) -> list | None:
    """16 Dec audit: the jet ski (33K views for another clipper), heli and swim escapes were rejected because a map
    screen or HUD sat in the middle or the first 2 s. When that is the ONLY failed check, cut those stretches out
    (jump cut) and let the reviewer judge the new render under the same rules. Returns spans relative to meta start."""
    failed = re.findall(r"\[failed: ([^\]]*)\]", str(rv.get("reason") or ""))
    bad = set(x.strip() for x in failed[-1].split(",")) if failed else set()
    if bad - {"hud", "gta_gameplay"} or rv.get("hud_covers_payoff"):
        return None
    if rv.get("score") is not None and float(rv["score"]) < 6:
        return None
    spans = [tuple(x) for x in (rv.get("screen_spans") or []) + (rv.get("hud_spans") or [])]
    pay = rv.get("payoff_at")
    if not spans:
        return None
    s0, e0 = float(meta["start"]), float(meta["end"])
    out = []
    for a, b in sorted(spans):
        if b <= cold:                      # only in the cold-open teaser: the HUD-trim path handles that
            continue
        if pay is not None and a - 0.5 <= pay <= b + 0.5:
            return None                    # the payoff itself is on the map/HUD: nothing to save
        ra, rb = max(0.0, a - cold - 0.3), min(e0 - s0, max(a, b) - cold + 0.4)
        if rb > ra:
            out.append([round(ra, 2), round(rb, 2)])
    cut = sum(b - a for a, b in out)
    if cut > 8.0 or (e0 - s0) - cut < min_len:
        return None
    if not out:
        return [] if any(b <= cold for _, b in spans) else None
    return out


def _hud_trim(meta: dict, rv: dict, min_len: float, cold: float, words: list[dict] | None = None,
              max_speech_cut: float = 0.0) -> tuple[float, float, bool] | None:
    """7 Dec owner rule: when the vision review rejects a Short only because of a weapon wheel / HUD stretch, try once
    to cut around it instead. Short time t maps to source time ~ start + (t - cold) (silence trims make it approximate;
    the re-rendered Short is reviewed again, hook and title included). A later start is only used when no speech is
    cut away, so the setup line the title or headline points to stays in. Returns (start, end, drop_cold_open) or None when it can't be avoided."""
    spans, pay = rv.get("hud_spans") or [], rv.get("payoff_at")
    if not spans or pay is None or rv.get("hud_covers_payoff"):
        return None
    failed = re.findall(r"\[failed: ([^\]]*)\]", str(rv.get("reason") or ""))
    if failed and set(x.strip() for x in failed[-1].split(",")) - {"hud"}:
        return None   # something else failed too: trimming can't save it
    if rv.get("score") is not None and float(rv["score"]) < 6:
        return None
    s0, e0 = float(meta["start"]), float(meta["end"])
    s, e, drop = s0, e0, False
    for a, b in spans:
        if b <= cold:                      # only in the cold-open teaser
            drop = True
        elif a >= pay:                     # after the payoff: end the cut before it
            e = min(e, s0 + (a - cold) - 0.3)
        elif b <= pay:                     # before the payoff: start the cut after it
            s = max(s, s0 + (b - cold) + 0.3)
        else:
            return None
    if s > s0 and any(s0 - 0.2 <= w["s"] < s + 0.2 for w in words or []):
        # owner, 7 Dec: a later start must not cut speech the title or headline may refer to ("He said X...").
        # owner, 12 Dec: test cutting up to review.hud.trim_opening_speech_sec of opening speech; such clips are
        # marked OWNER_REVIEW and wait for the owner before publishing.
        if not (max_speech_cut and s - s0 <= max_speech_cut):
            return None
        meta["speech_trimmed"] = round(s - s0, 1)
    pay_src = s0 + (pay - cold)
    if e - s < min_len or not s <= pay_src <= e or (s, e, drop) == (s0, e0, False):
        return None
    return round(s, 2), round(e, 2), drop

def produce_long(c: dict, candidates: list[dict], posted: list[dict], cfg: dict) -> int:
    """Long-form campaigns: compile the best ~8-12 queued moments into one 16:9 video."""
    clip_cfg = cfg["clipping"]
    pool = sorted([x for x in candidates if x["campaign_id"] == c["id"] and x["status"] == "new"], key=lambda x: -x["score"])
    target = clip_cfg["long_target_min"] * 60
    if len(pool) < 6:
        return 0  # wait until enough moments are queued
    parts, total, used = [], 0.0, []
    for cand in pool:
        if total >= target:
            break
        name = f'{c["id"]}_L_{slug(cand["vod_id"], 20)}_{int(cand["t"])}'
        try:
            src = render.download_section(cand["vod_url"], cand["win_start"], cand["win_end"], name)
            words = render.transcribe(src, clip_cfg["whisper_model"])
            meta = curate.curate(c, words, render.probe_duration(src), cand["t"] - cand["win_start"],
                                 {**clip_cfg, "short_max_sec": 75}, images=curate.frames(src, 0, render.probe_duration(src), n=4))
            if meta.get("defer") or not meta.get("keep", True) or not curate.quality_gate(c, src, words, meta["start"], meta["end"])[0] \
                    or not safety.check(src, meta["start"], meta["end"])[0]:
                cand["status"] = "rejected"
                continue
            parts.append((src, meta["start"], meta["end"], words, meta["hook"]))
            total += meta["end"] - meta["start"]
            used.append(cand)
        except Exception as e:  # noqa: BLE001
            cand["status"], cand["error"] = "error", str(e)[:300]
    if total < target * 0.6:
        return 0
    streamer = curate.streamer_name(c)
    out = render.render_long(parts, streamer, f'{c["id"]}_long_{now():%Y%m%d%H%M}')
    must = " ".join(c.get("must_include") or [])
    meta = {"title": f"{streamer.title()}'s Best GTA 6 Moments ({now():%b %d})"[:100],
            "description": f"The best moments from {streamer.title()}'s GTA 6 stream. {must}\n\n#GTA6 #GTAVI",
            "tags": ["gta 6", "gta vi", streamer.lower(), "gta 6 funny moments"], "paid": bool(c.get("paid_disclosure"))}
    if c.get("paid_disclosure"):
        meta["description"] = "Paid partnership / clipping campaign.\n" + meta["description"]
    res = publish.publish(out, meta, cfg)
    if res and res.get("url"):
        res["url"] = res["url"].replace("/shorts/", "/watch?v=")
    sub = submit.submit(c, res or {})
    posted.append({"campaign_id": c["id"], "file": out.name, "title": meta["title"], "posted_at": iso(),
                   "format": "long", "submission": sub, **(res or {})})
    for cand in used:
        cand["status"] = "posted"
    save_state("posted.json", posted)
    return 1


def rerun(spec: str, candidates: list[dict], posted: list[dict]) -> int:
    """Put already-rendered moments back in the queue so they go through the current pipeline again.
    spec: comma-separated clip file names and/or "since:<ISO time>" (every unpublished clip made after that time);
    "-<file name>" leaves that clip out.
    The old records move to state/superseded.json (their Drive folders stay as they are)."""
    parts = [x.strip() for x in spec.split(",") if x.strip()]
    files = {x for x in parts if not x.startswith(("since:", "-")) and "@" not in x and x not in ("dedupe", "errors")}
    skip = {x[1:] for x in parts if x.startswith("-")}   # "-name.mp4" keeps that clip out (e.g. one already published)
    since = next((parse_iso(x[6:]) for x in parts if x.startswith("since:")), None)
    pick = [p for p in posted if p.get("privacy") == "dry_run" and p.get("vod_url") and p.get("file") not in skip
            and (p.get("file") in files or (since and parse_iso(p["posted_at"]) > since))]
    superseded = load_state("superseded.json", [])
    n = 0
    for p in pick:
        off = float(p.get("vod_offset") or 0)
        cand = next((x for x in candidates if x["campaign_id"] == p["campaign_id"] and x["vod_url"] == p["vod_url"]
                     and x.get("win_start", -1) - 1 <= off <= x.get("win_end", -1) + 1), None)
        if not cand:
            log.warning("rerun: no queued moment found for %s (older than 3 days?)", p.get("file"))
            continue
        cand.update({"status": "new", "found_at": iso(), "rerun": True})
        for k in ("reason", "error", "deferrals"):
            cand.pop(k, None)
        posted.remove(p)
        superseded.append({**p, "superseded_at": iso()})
        n += 1
    if "dedupe" in parts or "errors" in parts:   # 5 Dec: re-open YouTube-video moments lost to the 6-min gap / downloads
        for cand in candidates:
            if not str(cand.get("vod_id", "")).startswith("youtube:"):
                continue
            if ("dedupe" in parts and cand.get("status") == "rejected"
                    and str(cand.get("reason", "")).startswith("too close to an existing clip")) \
                    or ("errors" in parts and cand.get("status") == "error" and "yt-dlp" in str(cand.get("error", ""))):
                cand.update({"status": "new", "found_at": iso(), "rerun": True})
                for k in ("reason", "error", "deferrals", "judge"):
                    cand.pop(k, None)
                n += 1
    for x in [x for x in parts if re.fullmatch(r"[\w-]+@\d+(?:\.\d+)?", x)]:   # "<twitch vod id or youtube id>@<second>"
        vid, t = x.split("@")
        cand = next((c for c in candidates if c.get("vod_url", "").rstrip("/").endswith(vid)
                     and abs(float(c.get("t", -1e9)) - float(t)) < 5), None)
        if cand:
            cand.update({"status": "new", "found_at": iso(), "rerun": True})
            for k in ("reason", "error", "deferrals", "judge"):
                cand.pop(k, None)
            n += 1
        else:
            log.warning("rerun: no moment %s in candidates", x)
    save_state("superseded.json", superseded)
    save_state("posted.json", posted)
    save_state("candidates.json", candidates)
    log.info("rerun: %d moment(s) queued again", n)
    return n


def calibrate(spec: str, cfg: dict) -> None:
    """Run the same moments through several judge models and save what each decided, to pick the best judge.

    spec: "<campaign_id>:<twitch VOD id or URL>@<window start s>,<window start s>,..." (75 s windows, as discovered).
    Judges come from settings `calibrate.judges`: [{name, provider, model, images}]. Writes state/calibration.json."""
    camp = {c["id"]: c for c in campaigns(enabled_only=False)}
    cid, rest = spec.split(":", 1)
    vod, starts = rest.rsplit("@", 1)
    url = vod if vod.startswith("http") else f"https://www.twitch.tv/videos/{vod}"
    c = camp[cid]
    clip_cfg = cfg["clipping"]
    judges = (cfg.get("calibrate") or {}).get("judges") or []
    out = load_state("calibration.json", [])
    for ws in [float(x) for x in starts.split(",") if x.strip()]:
        win = (ws, ws + 75)
        rec = {"campaign_id": cid, "vod_url": url, "win_start": ws, "at": iso(), "results": []}
        try:
            name = f"cal_{cid}_{int(ws)}"
            src = render.download_section(url, win[0], win[1], name)
            words = render.transcribe(src, clip_cfg["whisper_model"], fallback=clip_cfg.get("whisper_fallback", "small"))
            win_len = render.probe_duration(src)
            rec["heard"] = " ".join(w["w"] for w in words)[:900]
            ocr = screen.screen_text(src, 0, win_len) if clip_cfg.get("ocr", True) else []
            seen = scene.describe(src, 0, win_len, curate.streamer_name(c), cfg)
            rec["seen"] = {k: seen.get(k) for k in ("summary", "events", "action", "gameplay", "model")}
            imgs = curate.frames(src, 0, win_len, n=4)
            for j in judges:
                t0 = time.time()
                try:
                    meta = curate.curate(c, words, win_len, win_len * 0.6, clip_cfg, images=imgs if j.get("images") else None,
                                         require_llm=True, screen_lines=screen.as_prompt(ocr),
                                         scene_text=seen["text"] if j.get("scene", True) else "",
                                         providers=[j["provider"]], models=[j["model"]], sees_images=bool(j.get("images")))
                except Exception as e:  # noqa: BLE001
                    meta = {"defer": True, "reason": f"error: {e}"[:200]}
                r = {"judge": j["name"], "secs": round(time.time() - t0, 1)}
                if meta.get("defer"):
                    r["error"] = meta.get("reason")
                else:
                    r.update({k: meta.get(k) for k in ("keep", "score", "what_happens", "hook", "title", "reason",
                                                       "start", "end")})
                rec["results"].append(r)
                log.info("calibrate %s@%d %-24s keep=%s score=%s %s", cid, ws, j["name"], r.get("keep"), r.get("score"),
                         (r.get("hook") or r.get("error") or "")[:80])
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)[:300]
            log.error("calibrate %s@%d failed: %s", cid, ws, e)
        out.append(rec)
        save_state("calibration.json", out)


def locate(spec: str) -> None:
    """When did chat talk about something? spec: "<twitch vod id>:<regex>;<vod id>:<regex>..." (case-insensitive).
    Reads each VOD's whole chat replay once and saves the busiest 30-s bins per pattern to state/locate.json. Used to
    find the timestamps of moments other clippers turned into hits (for the judge benchmark)."""
    from chat_downloader import ChatDownloader
    out = load_state("locate.json", {})
    by_vod: dict[str, list[str]] = {}
    for part in [x.strip() for x in spec.split(";") if x.strip()]:
        vod, pat = part.split(":", 1)
        by_vod.setdefault(vod.strip(), []).append(pat)
    for vod, pats in by_vod.items():
        rxs = [(p, re.compile(p, re.I)) for p in pats]
        bins: dict[str, dict[int, list[str]]] = {p: {} for p in pats}
        n = 0
        try:
            for m in ChatDownloader().get_chat(f"https://www.twitch.tv/videos/{vod}", message_types=["text_message"]):
                n += 1
                t, msg = m.get("time_in_seconds"), m.get("message") or ""
                if t is None:
                    continue
                for p, rx in rxs:
                    if rx.search(msg):
                        bins[p].setdefault(int(t // 30) * 30, []).append(msg[:80])
        except Exception as e:  # noqa: BLE001
            log.warning("locate: chat for %s stopped after %d messages: %s", vod, n, e)
        for p in pats:
            top = sorted(bins[p].items(), key=lambda kv: -len(kv[1]))[:12]
            out[f"{vod}:{p}"] = {"at": iso(), "messages": n,
                                 "bins": [{"t": t, "n": len(ms), "sample": ms[:5]} for t, ms in top]}
            log.info("locate %s:%s (%d chat messages): %s", vod, p, n, ", ".join(f"{t}s x{len(ms)}" for t, ms in top[:8]))
        save_state("locate.json", out)


def _pcm(path, start: float | None = None, dur: float | None = None, sr: int = 4000):
    """Mono float32 audio at `sr` Hz (optionally only [start, start+dur])."""
    import subprocess
    import numpy as np
    seek = (["-ss", f"{start:.2f}"] if start is not None else []) + (["-t", f"{dur:.2f}"] if dur is not None else [])
    raw = subprocess.run(["ffmpeg", "-v", "error", *seek, "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         check=True, capture_output=True, timeout=900).stdout
    x = np.frombuffer(raw, dtype=np.float32).copy()
    return x - x.mean() if x.size else x


def match(spec: str) -> None:
    """Find where other clippers' Shorts come from in our streamers' VODs, by matching their audio (no chat needed).
    spec: "<youtube id>,<youtube id>...@<twitch vod id>,<vod id>...". Saves state/match.json: for every Short the
    best VOD second, a correlation score and how many of its 3 test snippets agree (2-3 = reliable)."""
    import subprocess
    import numpy as np
    from .common import WORK
    sr, seg_len, piece = 4000, 5.0, 1200.0
    clips_s, vods_s = spec.split("@", 1)
    out = load_state("match.json", {})
    segs = {}   # youtube id -> [(offset in clip, samples)]
    for yid in [x.strip() for x in clips_s.split(",") if x.strip()]:
        f = WORK / f"short_{yid}.m4a"
        try:
            subprocess.run(["yt-dlp", "-q", "--no-warnings", "-f", "bestaudio", "-o", str(f),
                            f"https://www.youtube.com/shorts/{yid}"], check=True, timeout=300)
            x = _pcm(f, sr=sr)
            dur = len(x) / sr
            segs[yid] = [(o, x[int(o * sr): int((o + seg_len) * sr)]) for o in (dur * 0.25, dur * 0.5, dur * 0.7)
                         if o + seg_len <= dur]
            log.info("match: %s is %.0f s", yid, dur)
        except Exception as e:  # noqa: BLE001
            log.warning("match: could not get %s: %s", yid, e)
    best = {y: [] for y in segs}   # per snippet: (score, vod, second)
    for vod in [x.strip() for x in vods_s.split(",") if x.strip()]:
        f = WORK / f"vod_{vod}.m4a"
        try:
            subprocess.run(["yt-dlp", "-q", "--no-warnings", "-N", "8", "-f", "Audio_Only/bestaudio/worst", "-o", str(f),
                            f"https://www.twitch.tv/videos/{vod}"], check=True, timeout=1500)
            total = render.probe_duration(f)
        except Exception as e:  # noqa: BLE001
            log.warning("match: could not get VOD %s: %s", vod, e)
            continue
        a = 0.0
        while a < total:
            y = _pcm(f, a, piece + 10, sr)
            if y.size < sr * 10:
                break
            n = 1 << int(np.ceil(np.log2(len(y) + sr * seg_len)))
            Y = np.fft.rfft(y, n)
            e2 = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
            for yid, ss in segs.items():
                for k, (off, s) in enumerate(ss):
                    L = len(s)
                    if L < sr or len(y) <= L:
                        continue
                    c = np.fft.irfft(Y * np.conj(np.fft.rfft(s, n)), n)[: len(y) - L]
                    win = np.sqrt(np.maximum(e2[L:L + len(c)] - e2[:len(c)], 1e-9))
                    ncc = c / (win * (np.linalg.norm(s) + 1e-9))
                    i = int(np.argmax(ncc))
                    while len(best[yid]) <= k:
                        best[yid].append((0.0, "", 0.0))
                    if ncc[i] > best[yid][k][0]:
                        best[yid][k] = (float(ncc[i]), vod, a + i / sr - off)
            a += piece
        f.unlink(missing_ok=True)
        log.info("match: VOD %s (%.0f s) done", vod, total)
        for yid, b in best.items():   # save after every VOD: a long job may hit the workflow's time limit
            if not b:
                continue
            top = max(b, key=lambda r: r[0])
            agree = sum(1 for r in b if r[1] == top[1] and abs(r[2] - top[2]) < 4)
            out[yid] = {"vod": top[1], "t": round(top[2], 1), "score": round(top[0], 3), "agree": agree, "at": iso()}
            log.info("match %s -> %s @ %.0fs (score %.2f, %d/3 snippets agree)", yid, top[1], top[2], top[0], agree)
        save_state("match.json", out)


def bench(cfg: dict) -> None:
    """Judge benchmark (3 Dec). config/benchmark.yaml lists moments with a label: "hit" (other clippers' Shorts of it
    got thousands of views) or "miss" (ours that flopped / the owner disliked). Every moment goes through the first
    judge and then each final-judge model in settings `final_judge.bench_models`; results go to
    state/benchmark.json with a per-model summary: a good judge scores hits high and misses low."""
    import yaml
    from .common import CONFIG
    spec = yaml.safe_load((CONFIG / "benchmark.yaml").read_text(encoding="utf-8")) or {}
    camp = {c["id"]: c for c in campaigns(enabled_only=False)}
    clip_cfg, fj = cfg["clipping"], cfg.get("final_judge") or {}
    models = fj.get("bench_models") or fj.get("models") or []
    old = {(r["vod"], r["win_start"]): r for r in load_state("benchmark.json", {}).get("moments", [])}
    rows = []
    for it in spec.get("moments") or []:
        c = camp[it["campaign_id"]]
        vod, ws = str(it["vod"]), float(it["win_start"])
        we = float(it.get("win_end") or ws + 75)
        rec = {"vod": vod, "win_start": ws, "label": it["label"], "note": it.get("note", ""), "at": iso(), "final": {}}
        prev = old.get((vod, ws))
        try:
            url = f"https://www.twitch.tv/videos/{vod}"
            src = render.download_section(url, ws, we, f"bench_{vod}_{int(ws)}")
            words = render.transcribe(src, clip_cfg["whisper_model"], fallback=clip_cfg.get("whisper_fallback", "small"))
            win_len = render.probe_duration(src)
            rec["heard"] = " ".join(w["w"] for w in words)[:900]
            ocr = screen.screen_text(src, 0, win_len) if clip_cfg.get("ocr", True) else []
            meta = curate.curate(c, words, win_len, win_len * 0.6, clip_cfg, images=curate.frames(src, 0, win_len, n=4),
                                 require_llm=True, screen_lines=screen.as_prompt(ocr), hint=it.get("hint", ""))
            rec["first"] = {k: meta.get(k) for k in ("keep", "score", "what_happens", "hook", "title", "reason",
                                                     "start", "end", "judged_by")}
            if meta.get("start") is None or meta.get("end") is None or meta.get("end", 0) <= meta.get("start", 0):
                meta["start"], meta["end"] = max(0.0, win_len * 0.6 - 15), min(win_len, win_len * 0.6 + 10)
            imgs = curate.frames(src, float(meta["start"]), float(meta["end"]), n=4)
            vid = None
            if any(str(m).startswith("video:") for m in models):
                vid = vscout._encode(src, float(meta["start"]), float(meta["end"]) - float(meta["start"]), fps=2, width=640)
            for m in models:
                if prev and m in (prev.get("final") or {}) and not it.get("redo"):
                    rec["final"][m] = prev["final"][m]
                    continue
                fin = curate.final_judge(c, words, meta, imgs, fj, hint=it.get("hint", ""), models=[m], video=vid)
                rec["final"][m] = {k: fin.get(k) for k in ("overall", "stop_scroll", "payoff", "clarity", "reason",
                                                           "hook", "title")} if fin else {"error": "no answer"}
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)[:300]
            log.error("bench %s@%d failed: %s", vod, ws, e)
        rows.append(rec)
        save_state("benchmark.json", {"moments": rows})
    summary = {}
    thr = float(fj.get("min_score", 8))
    for m in models:
        sc = {lab: [r["final"][m]["overall"] for r in rows if r["label"] == lab and
                    isinstance((r["final"].get(m) or {}).get("overall"), (int, float))] for lab in ("hit", "miss")}
        ok = sum(1 for x in sc["hit"] if x >= thr) + sum(1 for x in sc["miss"] if x < thr)
        summary[m] = {"hit_avg": round(sum(sc["hit"]) / len(sc["hit"]), 2) if sc["hit"] else None,
                      "miss_avg": round(sum(sc["miss"]) / len(sc["miss"]), 2) if sc["miss"] else None,
                      "correct": f"{ok}/{len(sc['hit']) + len(sc['miss'])}"}
        log.info("bench %-34s hits avg %s, misses avg %s, correct at %g: %s", m, summary[m]["hit_avg"],
                 summary[m]["miss_avg"], thr, summary[m]["correct"])
    # Transcript scout check: does it flag the hits (and how much else) in the saved transcripts?
    scout_rows = []
    for sc in spec.get("scout") or []:
        lines = transcript.load_lines(f"twitchvod:v{sc['vod']}")
        found = transcript.find_moments(lines, sc.get("streamer", "Boeshi"), float(sc["start"]), float(sc["end"]))
        hits = [it for it in spec.get("moments") or [] if it["label"] == "hit" and str(it["vod"]) == str(sc["vod"])
                and float(sc["start"]) <= float(it["win_start"]) <= float(sc["end"])]
        caught = [h.get("note") for h in hits if any(float(h["win_start"]) - 20 <= f["t"] <= float(h["win_start"]) + 95
                                                     for f in found)]
        scout_rows.append({"vod": sc["vod"], "flagged": len(found), "hits": len(hits), "caught": caught,
                           "moments": [{k: f[k] for k in ("t", "funny", "quote", "why")} for f in found]})
        log.info("bench scout %s %s-%s: flagged %d moments, caught %d/%d hits %s", sc["vod"], sc["start"], sc["end"],
                 len(found), len(caught), len(hits), caught)
    summary["scout"] = scout_rows
    fk = {lab: [r for r in rows if r["label"] == lab and (r.get("first") or {}).get("keep")] for lab in ("hit", "miss")}
    summary["first_judge_keeps"] = {lab: f"{len(v)}/{sum(1 for r in rows if r['label'] == lab)}" for lab, v in fk.items()}
    log.info("bench first judge keeps: %s", summary["first_judge_keeps"])
    save_state("benchmark.json", {"summary": summary, "moments": rows})


def vscan(spec: str, cfg: dict, deadline: float, yt_campaign: str | None = None) -> int:
    # "vscan:<twitch vod id>@<start>-<end>;yt:<youtube id>@<a>-<b>;...": the video scout watches past streams or
    # videos (1-hour chunks in parallel), adds what it finds as moments and renders the best ones (owner, 4 Dec).
    # Twitch ids are Boeshi's streams; yt: ids are Foltyn's YouTube videos.
    import concurrent.futures as cf
    from . import vscout
    candidates = load_state("candidates.json", [])
    posted = load_state("posted.json", [])
    camp = {x["id"]: x for x in campaigns()}
    jobs = []
    for part in [x for x in spec.split(";") if x.strip()]:
        vod, rng = part.strip().rsplit("@", 1)
        a, b = (float(x) for x in rng.split("-"))
        fid = None
        if "=gdrive:" in vod:   # "yt:<id>=gdrive:<file id>": the owner's Drive copy of the video (5 Dec)
            vod, fid = vod.split("=gdrive:", 1)
        if vod.startswith("yt:"):
            c = camp[yt_campaign or "foltyn-gta6"]
            url = f"https://www.youtube.com/watch?v={vod[3:]}"
            if fid:
                from . import localsrc
                localsrc.register(url, fid)
            v = {"id": f"youtube:{vod[3:]}", "url": url, "title": f"Foltyn video {vod[3:]}", "c": c}
        else:
            c = camp["boeshi-gta6"]
            url = f"https://www.twitch.tv/videos/{vod}"
            v = {"id": f"twitchvod:v{vod}", "url": url, "title": f"Boeshi stream {vod}", "c": c}
        x = a
        while x < b - 60:
            jobs.append((v, x, min(b, x + 3600)))
            x += 3600
    found = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(vscout.scout, v["c"], v, s0, e0, curate.streamer_name(v["c"]), cfg): (v, s0, e0)
                for v, s0, e0 in jobs}
        for f in cf.as_completed(futs):
            v, s0, e0 = futs[f]
            try:
                found += [(v, m) for m in f.result()]
            except Exception as e:  # noqa: BLE001
                log.warning("vscan: %s %.0f-%.0f failed: %s", v["id"], s0, e0, e)
    added = 0
    for v, m in sorted(found, key=lambda vm: -vm[1]["score"]):
        if any(x.get("vod_id") == v["id"] and abs(x["t"] - m["t"]) < 60 and x.get("src") == "video"
               and not _requeue_ok(x) for x in candidates):
            continue
        if any(p.get("vod_url") == v["url"] and abs(float(p.get("vod_offset") or -1e9) - m["t"]) < 90 and _blocks_moment(p)
               for p in _with_published(posted)):
            continue
        candidates.append({"campaign_id": v["c"]["id"], "vod_id": v["id"], "vod_url": v["url"], "vod_title": v["title"],
                           **m, "found_at": iso(), "status": "new", "vscan": True})
        added += 1
    log.info("vscan: %d moments found, %d queued: %s", len(found), added,
             "; ".join(f'{m["t"]:.0f}s {m["score"]:g} {m["quote"][:60]}' for _, m in sorted(found, key=lambda vm: -vm[1]["score"])[:15]))
    save_state("candidates.json", candidates)
    cfg["posting"]["max_uploads_per_run"] = max(cfg["posting"]["max_uploads_per_run"], 6)
    cfg["posting"]["max_uploads_per_day"] = max(cfg["posting"]["max_uploads_per_day"], 12)
    made = produce(cfg, candidates, posted, deadline - 3 * 60)
    save_state("candidates.json", candidates)
    log.info("vscan: rendered %d", made)
    return made


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scout-only", action="store_true")
    ap.add_argument("--no-scout", action="store_true")
    ap.add_argument("--rerun", default="", help='clip file names (comma-separated) or "since:<ISO time>"')
    ap.add_argument("--calibrate", default="", help='"<campaign_id>:<vod id>@<window starts>" - compare judge models')
    args = ap.parse_args()

    t0 = time.time()
    deadline = t0 + RUN_BUDGET_SEC
    cfg = settings()
    status = load_state("status.json", {})

    if not args.no_scout:
        last = status.get("last_scout")
        if args.scout_only or not last or (now() - parse_iso(last)).total_seconds() > cfg.get("scout", {}).get("interval_hours", 1) * 3600 - 300:
            try:
                status["scout"] = scout.run()
                status["last_scout"] = iso()
            except Exception as e:  # noqa: BLE001
                log.error("scout failed: %s", e)
    if args.scout_only:
        save_state("status.json", status)
        return

    if not args.calibrate and not args.rerun:
        # Drive inbox (7 Dec): the owner's Mac app (Source Downloader) downloads new uploads of watched channels into
        # the "Zukakito Sources" Drive folder; this run scans the newest one instead of the normal run.
        todo = []
        try:
            from . import inbox
            todo = inbox.pending()
        except Exception as e:  # noqa: BLE001
            log.warning("inbox: could not check the Drive inbox: %s", e)
        if todo:
            item = todo[0]
            by_channel = {str(c.get("youtube_channel_id")): c["id"] for c in campaigns() if c.get("youtube_channel_id")}
            cid = by_channel.get(item["channel_id"])
            if not cid:
                inbox.mark(item, "skipped: no enabled campaign for this channel")
            elif not item["duration"]:
                log.info("inbox: %s has no duration yet, next run", item["name"])
            else:
                inbox.mark(item, "scanning")
                made = vscan(f'yt:{item["yt_id"]}=gdrive:{item["file_id"]}@0-{int(item["duration"])}', cfg, deadline,
                             yt_campaign=cid)
                inbox.mark(item, "done", made=made)
                status.update({"last_inbox": iso(), "inbox_made": made, "last_run": iso(),
                               "run_seconds": int(time.time() - t0), "made_this_run": made})
                save_state("status.json", status)
                return
    if args.calibrate.startswith("locate:"):   # same workflow input, so the workflow file needs no change
        locate(args.calibrate[7:])
        return
    if args.calibrate.startswith("transcribe:"):   # "transcribe:<twitch vod id>@<start>-<end>" (end 0 = to the end)
        vod, rng = args.calibrate[11:].split("@")
        a, b = (float(x) for x in rng.split("-"))
        transcript.transcribe_vod(vod.strip(), a, b, "Boeshi")
        return
    if args.calibrate.startswith("vbench:"):   # "vbench:<twitch vod id>@<start>-<end>": test the visual scouts
        import yaml
        from . import vscout
        from .common import CONFIG
        vod, rng = args.calibrate[7:].split("@")
        a, b = (float(x) for x in rng.split("-"))
        spec = yaml.safe_load((CONFIG / "benchmark.yaml").read_text(encoding="utf-8")) or {}
        hits = [h for h in spec.get("moments") or [] if h["label"] == "hit" and str(h["vod"]) == vod.strip()
                and a <= float(h["win_start"]) <= b]
        res = vscout.bench(vod.strip(), a, b, hits, cfg.get("vscout") or {})
        out = load_state("vbench.json", [])
        out.append({**res, "at": iso()})
        save_state("vbench.json", out)
        return
    if args.calibrate.startswith("vscan:"):
        vscan(args.calibrate[6:], cfg, deadline)
        return
    if args.calibrate.startswith("match:"):
        match(args.calibrate[6:])
        return
    if args.calibrate.strip() == "bench":
        bench(cfg)
        return
    if args.calibrate:
        calibrate(args.calibrate, cfg)
        return
    vod_state = load_state("vods.json", {})
    candidates = load_state("candidates.json", [])
    posted = load_state("posted.json", [])

    if args.rerun:
        if rerun(args.rerun, candidates, posted):
            cfg["posting"]["max_uploads_per_run"] = max(cfg["posting"]["max_uploads_per_run"], 8)
            made = produce(cfg, candidates, posted, deadline - 5 * 60)   # a rerun only redoes the chosen moments
            save_state("candidates.json", candidates)
            status.update({"last_rerun": iso(), "rerun_made": made})
            save_state("status.json", status)
        return
    if not status.get("requeued_dark_v1"):   # 29 Nov: night gameplay was wrongly rejected as black/loading
        for x in candidates:
            if (x.get("reason") or "").startswith("gameplay is black/loading") and \
                    parse_iso(x["found_at"]) > now() - dt.timedelta(hours=48):
                x["status"], x["found_at"], x["requeued"] = "new", iso(), "dark_fix"
                x.pop("reason", None)
        status["requeued_dark_v1"] = iso()
    if not status.get("rescan_audio_fail_v1"):   # 1 Dec: a timed-out audio download still marked Boeshi's first hour scanned
        st = vod_state.get("twitchvod:v2945981026")
        if st:
            st["scanned"] = [[max(a, 3600.0), b] for a, b in st.get("scanned") or [] if b > 3600]
        status["rescan_audio_fail_v1"] = iso()
    made = produce(cfg, candidates, posted, min(deadline - 25 * 60, t0 + 15 * 60))   # render queued moments first, max 15 min
    discover_moments(cfg, vod_state, candidates, deadline - 20 * 60)
    made += produce(cfg, candidates, posted, deadline)

    # keep state files small
    candidates[:] = [x for x in candidates if x["status"] == "new" or parse_iso(x["found_at"]) > now() - dt.timedelta(days=3)]
    save_state("candidates.json", candidates)

    status.update({
        "last_run": iso(), "run_seconds": int(time.time() - t0), "made_this_run": made,
        "publisher": cfg["posting"]["publisher"],
        "enabled_campaigns": [c["id"] for c in campaigns()],
        "posted_24h": len(_posted_today(posted)), "posted_total": len([p for p in posted if p.get("privacy") != "dry_run"]),
        "queued_candidates": len([x for x in candidates if x["status"] == "new"]),
        "pending_submissions": len([p for p in load_state("pending_submissions.json", []) if p["status"] == "pending"]),
        "rendered_files": sorted(p.name for p in OUT.glob("*.mp4")),
    })
    save_state("status.json", status)
    log.info("run complete: %s", status)


if __name__ == "__main__":
    main()
