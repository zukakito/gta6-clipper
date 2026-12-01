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

from . import curate, drive, highlights, llm, prefilter, publish, render, review, safety, scene, scout, screen, sources, submit
from .common import OUT, campaigns, iso, load_state, log, now, parse_iso, save_state, settings, slug

RUN_BUDGET_SEC = 50 * 60
SCAN_CHUNK_SEC = 3600           # analyse at most 1 h of new VOD per VOD per run
FIRST_LOOK_SEC = 6 * 3600       # on first sight of a long marathon VOD, start 6 h from the end
MAX_LAG_SEC = 3 * 3600          # if we fall more than 3 h behind a live VOD, jump to the newest hour
LIVE_EDGE_SEC = 90              # don't analyse the last 90 s of a live VOD (still being written)
BACKFILL_WINDOW_SEC = 24 * 3600 # backfill skipped parts of the last 24 h of each recent VOD (2-day lookback)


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
        peaks = highlights.find_peaks(v["url"], start, end, v["id"], k=clip_cfg["highlights_per_vod"])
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


def produce(cfg: dict, candidates: list[dict], posted: list[dict], deadline: float) -> int:
    camp = {c["id"]: c for c in campaigns()}
    p_cfg, clip_cfg = cfg["posting"], cfg["clipping"]
    made = 0
    queue = [x for x in candidates if x["status"] == "new" and x["campaign_id"] in camp]
    # Freshest + strongest first; stale moments (>36 h) are dropped - launch-week clips age fast.
    queue.sort(key=lambda x: (-parse_iso(x["found_at"]).timestamp() // 3600, -x["score"]))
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
        if any(p.get("vod_url") == cand["vod_url"] and abs(float(p.get("vod_offset") or -1e9) - cand["t"]) < gap for p in posted):
            cand["status"], cand["reason"] = "rejected", f"too close to an existing clip from this VOD (<{gap}s)"
            continue
        if c.get("format") == "long":
            made += produce_long(c, candidates, posted, cfg)
            continue
        name = f'{c["id"]}_{slug(cand["vod_id"], 20)}_{int(cand["t"])}'
        try:
            src = render.download_section(cand["vod_url"], cand["win_start"], cand["win_end"], name)
            words = render.transcribe(src, clip_cfg["whisper_model"], fallback=clip_cfg.get("whisper_fallback", "small"))
            cand["heard"] = " ".join(w["w"] for w in words)[:700]   # audit trail: lets each check verify rejections
            if len(words) < curate.MIN_WORDS:   # cheap check first: idle/sleeping moments have no speech
                cand["status"], cand["reason"] = "rejected", f"too little speech ({len(words)} words)"
                log.info("rejected %s: no speech", name)
                continue
            win_len = render.probe_duration(src)
            ok, why = safety.gameplay_ok(src, 0, win_len, max_dead=0.4)   # cheap: skip black/loading windows before the LLM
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
            maybe, why = prefilter.quick_check(text, curate.streamer_name(c), clip_cfg, seen["text"])   # small model
            if not maybe:
                cand["status"], cand["reason"] = "rejected", f"prefilter: {why or 'nothing happens'}"
                log.info("rejected %s by quick check: %s", name, why)
                continue
            ocr = screen.screen_text(src, 0, win_len) if clip_cfg.get("ocr", True) else []
            meta = curate.curate(c, words, win_len, cand["t"] - cand["win_start"], clip_cfg,
                                 images=curate.frames(src, 0, win_len, n=4),
                                 require_llm=p_cfg.get("require_llm", True), screen_lines=screen.as_prompt(ocr),
                                 scene_text=seen["text"])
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
            cut_said = " ".join(w["w"] for w in words if meta["start"] <= w["s"] <= meta["end"])
            cut_ocr = " | ".join(t for ts, t in ocr if meta["start"] - 2 <= ts <= meta["end"] + 2)
            bad = curate.BANNED_TOPIC.search(cut_said) or curate.SPOILER_OCR.search(cut_ocr)
            if bad:   # said on stream / shown in game subtitles inside the cut: unsafe topic or a character death
                cand["status"], cand["reason"] = "rejected", f"unsafe topic or story spoiler in the cut: {bad.group(0)!r}"
                log.info("rejected %s: %s", name, cand["reason"])
                continue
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
            out = render.render_short(src, meta["start"], meta["end"], words, meta["hook"],
                                      c.get("overlay_text") or "", bool(c.get("paid_disclosure")),
                                      c.get("layout") or clip_cfg["layout"], name,
                                      overlay_img=render.fetch_overlay(c.get("overlay_image_url"), c["id"]),
                                      min_len=clip_cfg["short_min_sec"],
                                      teaser_at=meta.get("teaser") if clip_cfg.get("cold_open", True) else None,
                                      facecam_box=c.get("facecam"),
                                      setup=meta.get("setup_line") or "", ending=meta.get("end_line") or "")
            rv = review.review_clip(out, meta, words, curate.streamer_name(c), cfg.get("review", {}))
            if rv.get("verdict") == "reject":   # the vision reviewer saw the hook/picture doesn't hold up
                cand["status"], cand["reason"] = "rejected", f"vision review: {str(rv.get('reason'))[:300]}"
                log.info("vision review rejected %s: %s", name, rv.get("reason"))
                continue
            meta["review"] = rv
            meta["paid"] = bool(c.get("paid_disclosure"))
            meta["playlist"] = f"{curate.streamer_name(c)} GTA 6 Moments"
            meta["streamer"] = curate.streamer_name(c)
            stored = drive.save(out, meta, c, {"vod_url": cand["vod_url"], "offset": cand["win_start"] + meta["start"]},
                                cfg.get("storage", {}).get("drive_folder", "Zukakito Clips"))
            res = publish.publish(out, meta, cfg)
            sub = submit.submit(c, res or {})
            rec = {"campaign_id": c["id"], "file": out.name, "title": meta["title"], "posted_at": iso(),
                   "vod_url": cand["vod_url"], "vod_offset": cand["win_start"] + meta["start"],
                   "submission": sub, "drive": stored, **(res or {})}
            posted.append(rec)
            cand["status"] = "posted" if res and res.get("privacy") != "dry_run" else "rendered"
            made += 1
            save_state("posted.json", posted)
            log.info("DONE %s -> %s (%s)", meta["title"], rec.get("url"), sub)
        except Exception as e:  # noqa: BLE001
            cand["status"] = "error"
            cand["error"] = f"{type(e).__name__}: {e}"[:500]
            log.error("produce failed for %s: %s\n%s", name, e, traceback.format_exc())
        finally:
            save_state("candidates.json", candidates)
    return made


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
    files = {x for x in parts if not x.startswith(("since:", "-")) and "@" not in x}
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
    for x in [x for x in parts if re.fullmatch(r"\d+@\d+(?:\.\d+)?", x)]:   # "<twitch vod id>@<moment second>"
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
