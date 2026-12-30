"""Pick the exact cut and write title/description/tags that follow each campaign brief."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from . import llm
from .common import log

MIN_WORDS = 15   # a clip with less speech than this is almost never a real highlight

def frames(src: Path, start: float, end: float, n: int = 3) -> list[bytes]:
    out = []
    for i in range(n):
        t = start + (end - start) * (i + 1) / (n + 1)
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(src), "-frames:v", "1",
                            "-vf", "scale=640:-2", "-f", "image2", "-c:v", "mjpeg", "-q:v", "5", "-"],
                           capture_output=True, timeout=60)
        if r.returncode == 0 and r.stdout:
            out.append(r.stdout)
    return out


def quality_gate(campaign: dict, src: Path, words: list[dict], start: float, end: float) -> tuple[bool, str]:
    """Speech check on the final cut (the visual check happens inside curate)."""
    spoken = [w for w in words if start <= w["s"] <= end]
    if len(spoken) < MIN_WORDS:
        return False, f"too little speech ({len(spoken)} words)"
    return True, "ok"


SYSTEM_EDITOR = """You are the senior editor and final reviewer for a YouTube Shorts channel that posts authorised
GTA 6 livestream clips for paid clipping campaigns. Campaign reviewers reject weak or misleading clips, and one bad
post can get the channel removed from every campaign, so rejecting is always the safe choice.

Rules you never break:
- Only describe what the streamer's own words, the on-screen game text, the attached frames or video, or the frame
  description clearly show.
  Never invent vehicles, heists, police, wins, deaths or any other event. If you cannot tell what happens, reject
  the moment.
- The hook is what makes a stranger stop scrolling: punchy, ironic or curious, like the funniest comment under the
  video - but every fact in it is true. No hype words, no clickbait lies, no emojis in the hook.
- No story spoilers (character deaths, betrayals, the ending), no sexual content, no graphic gore, nothing that makes
  the streamer look bad, nothing that breaks the campaign's rules.
- A Short needs a setup, a moment and a reaction a stranger can follow without context. Chatting with chat about
  other things while driving, shopping or walking around is not a moment. But a funny or quotable reaction to the
  game itself is (how real it looks, the map size, a strange NPC, a first try at a feature): those are some of the
  best-performing streamer clips.
- Favour personality: the streamer's reaction, a funny line, irony or an awkward/relatable moment beats plain action.
  A clip that is only driving, shooting or a crash with no reaction from the streamer is weak.

Work in this order: first write down what happens and quote the transcript lines that prove it, then score how much
a stranger scrolling Shorts would care (1-10), then decide. Only moments scoring 7 or more are kept."""

SYSTEM_COPY = """You are a careful copy editor for GTA 6 YouTube Shorts. You rewrite hooks and titles so they are
plain and specific. You never add a fact, event or detail that the transcript does not state, and you never use hype
words or clickbait."""

CURATE_PROMPT = """You edit YouTube Shorts from authorised GTA 6 livestream footage for a paid clipping campaign.

CAMPAIGN: {name}
STREAMER: {streamer}
MUST INCLUDE IN TITLE OR DESCRIPTION: {must}
CAMPAIGN RULES (obey strictly): {rules}

Below is a timestamped transcript (seconds from the start of the downloaded window, window length {dur:.0f}s).
A chat/audio spike happened near second {peak:.0f}.{hint}

{transcript}

On-screen text read from the video by OCR (approximate; in-game subtitles and mission messages, same seconds):
{screen}

{vision}

Decide:
1. keep: false if ANY of these is true: the stream is idle/AFK/sleeping/a dark or empty room/BRB or starting screen;
   no GTA 6 gameplay is happening; the streamer is not part of the moment; sexual content, nudity or strip-club
   scenes (even if covered by an emoji or censor graphic); graphic gore; slurs/hate; real-world personal info;
   negative portrayal of the streamer; nothing interesting happens (no clear setup and payoff); the talk is
   mumbled, incoherent or needs outside context to follow; the moment is mostly a loading/fail/black screen; the
   streamer is playing a different game (e.g. Marvel Rivals, Fortnite, Valorant - only GTA 6 counts); the moment is
   mainly a story cutscene, mission briefing, the game's ending or the credits (major spoilers - the streamer's own
   gameplay and reaction must be the focus); or anything breaks
   the campaign rules. Otherwise true. Be strict - campaign reviewers reject weak clips.
2. start, end: the best self-contained cut between {minlen} and {maxlen} seconds. Start right before the
   setup (strong first 2 seconds). End where the moment naturally finishes (owner, 12 Dec): after the payoff AND the
   streamer's reaction have fully played out - never mid-reaction, mid-sentence or before the joke lands - and no
   later than that (no trailing small talk). Let the moment decide the length within the limits. Keep just the setup
   line, the moment and the streamer's reaction; cut everything before and after.
   Use transcript times.
3. hook: the text on screen for the first seconds, max 7 words. It decides whether people keep watching, so write it
   like the funniest comment under the video or a friend's one-line text about THIS moment: punchy, ironic or
   curious, and concrete (good: "GTA 6 only sells pork sandwiches", "The bridge just ends", "He trusted a stranger.
   Big mistake", "Outplayed by a dog", "No cops behind us... right?", "He robs a store for $13";
   TEASE, DON'T SPOIL (owner, 12 Dec): the hook sets up the situation or the streamer's plan and makes people wait for
   what happens. It must NOT give away the payoff or the twist that the clip builds to (bad: "He stole a car, then
   got carjacked" - that is the whole clip; good: "He finally got a nice car...", "Nobody checked the back seat");
   bad - flat: "His front bumper already fell off", "He drives to the mission"; bad - empty: "Wait for it",
   "Crazy moment", "Epic car chase surprise", "Lost him, hilarious reaction", "Video tape mystery revealed"). Never use hype words (epic, hilarious, insane, crazy, wild, shock, mystery,
   surprise, revealed, chaos, huge, massive, giant, big win). No emojis, no clickbait, no spoilers of major story
   twists - never name a story character being killed, stabbed or betrayed in the hook or title.
   Never word the hook or title as a consent joke (no "no means...", "won't take no").
   GROUND IT IN THE TRANSCRIPT: only state events the streamer's own words, the on-screen game text or the frame
   description clearly confirm (if none of them shows a tank, a heist
   or the police, don't put them in the hook or title). Name a weapon, vehicle or
   result only if the transcript, the on-screen text (HUD) or the frames state it - never guess ("shotgun" when
   the HUD says assault rifle), and never claim what happens after the cut ends ("he gets back up").
   Same for what happened BEFORE the cut starts (owner, 30 Dec): the main action in the hook and title must happen
   INSIDE the cut. If the clip opens after a crash, don't say "crashed his Ferrari and got jumped"; say what viewers
   see ("They came for his Ferrari"). If the transcript only promises something ("we're going to
   get six stars") and the window ends before it happens, the hook must not say it happened - or set keep: false
   when the payoff is missing. A short paraphrase of the streamer's reaction is ideal. If the transcript is too thin
   to tell what happens (a few scattered words, mostly silence), set keep: false rather than guessing.
4. title: YouTube title under 70 chars, includes the streamer's name, says what actually happens in a
   conversational, ironic way with a twist that makes people click - like a viewer telling a friend (good: "Boeshi gives Jason's fries to a
   stranger in GTA 6 😭", "Boeshi's 'honest work' speech aged fast in GTA 6", "The bridge just ends... he didn't
   brake 💀"). At most one emoji (😭 or 💀), at the end. Still no hype words and nothing the clip doesn't show.
   Ends with " #shorts".
5. description: 2 short lines describing the moment + required names/hashtags + "Clip from {streamer}'s GTA 6 stream."
6. tags: 8-12 lowercase tags.
7. what_happens: one or two sentences on what happens in the cut; evidence: 1-3 short transcript quotes that prove
   it; score: 1-10, how much a stranger scrolling Shorts would care (below 7 means keep: false).
8. teaser: the transcript second (between start and end) of the single most striking instant - the payoff or the
   streamer's biggest reaction (only used when the cold open is on; it is off since 12 Dec because it spoiled the payoff).
9. setup_line and end_line: our own storytelling, max 7 words each, shown on screen at the start and at the end.
   setup_line frames the situation ("He thinks he lost the cops"), end_line lands it ("The ATV never stopped").
   Same rules as the hook: only what the transcript, on-screen text or frame description confirms, no hype words, no spoilers, never
   mock the streamer. Use "" if you can't write one that is both true and interesting.
Return JSON: {{"what_happens": str, "evidence": [str], "score": number, "keep": bool, "reason": str, "start": number, "end": number, "teaser": number, "hook": str, "setup_line": str, "end_line": str, "title": str, "description": str, "tags": [str]}}
"""


VISION_NOTE = ("Frames from this window are attached as images: look at them carefully. What they clearly show (a crash, "
               "a wrecked car, a chase, police) counts as evidence just like the transcript, even if the streamer never "
               "names it - many of the best moments are visual. Don't add details the frames can't show.")
VIDEO_NOTE = ("The whole window is attached as a video (picture and audio, 1 frame per second): watch it. What you clearly "
              "see happen (a crash, a fall, a fight, an NPC doing something absurd) counts as evidence just like the "
              "transcript, even if the streamer never names it - many of the best moments are visual. Don't add details "
              "the video can't show.")
BLIND_NOTE = ("You cannot see the video, only the transcript. A local check already confirmed the screen is not black "
              "or a loading screen, and idle/static footage is checked again after you, so do NOT reject just because the "
              "transcript doesn't describe "
              "gameplay - streamers talk to chat while they play. Reject for 'no gameplay' only if the talk makes it clear "
              "they are not playing (BRB, eating, sleeping, a long unrelated real-life story for the whole window). "
              "Keep moments where the streamer clearly reacts to something happening (shock, laughter, panic, a chase, "
              "a crash, a fail, a funny exchange).")
SEEN_NOTE = ("You cannot see the video, but a vision model looked at stills from this window:\n{scene}\n"
             "Use it together with the transcript. An event the stills clearly show (a crash, a chase, a shootout, police) "
             "counts as evidence even if the streamer doesn't name it, and the streamer reacting at the same time makes "
             "it a moment. Don't add details the stills can't show (motion, sound, who caused what). If the stills say "
             "this is not GTA 6 gameplay (menu, map, loading, cutscene, another game), treat the window that way. "
             "Otherwise do NOT reject just because the transcript doesn't describe gameplay - streamers talk to chat "
             "while they play.")

# Hard filters on what the model wrote (it sometimes ignores the prompt).
BANNED_TOPIC = re.compile(r"strip[\s-]?club|stripper|lap[\s-]?dance|pole[\s-]?danc|twerk|\bnud(?:e|ity)\b|naked|porn|onlyfans|\bsex(?:y|ual)?\b|brothel|escort|\bghb\b|roofie|date[\s-]?rape", re.I)
# Story spoilers the game itself shows (character subtitles) - checked on OCR text inside the chosen cut.
SPOILER_OCR = re.compile(r"\b(?:he|she|they)(?:'s|’s| is| are)\s+dead\b|\b\w+(?:'s|’s| is)\s+dead\b|\bdied\b|"
                         r"\bkilled (?:him|her|them)\b|\brest in peace\b", re.I)
HYPE = re.compile(r"\b(?:epic|hilarious|insane|crazy|wild|shock(?:ing|ed)?|mystery|surprise[sd]?|revealed|chaos|chaotic|"
                  r"unbelievable|you won'?t believe|gone wrong|must see|jaw[- ]dropping|huge|massive|giant|ginormous|"
                  r"wins? big|big win)\b", re.I)

REWRITE_PROMPT = """Rewrite the hook and title of this GTA 6 YouTube Short so they say concretely what happens.
Streamer: {streamer}
Current hook: {hook}
Current title: {title}
Transcript: {transcript}
Rules: hook max 7 words, punchy and ironic but true; title under 70 chars, includes "{streamer}", ends with " #shorts". Never use these words:
epic, hilarious, insane, crazy, wild, shock, mystery, surprise, revealed, chaos. No harassment/consent jokes ("no means..."). No emojis in the hook; at most one
(😭 or 💀) at the end of the title. No clickbait.
Return JSON: {{"hook": str, "title": str}}"""


def _strip_hype(text: str) -> str:
    text = HYPE.sub("", text or "")
    text = re.sub(r"\s+([,!?:])", r"\1", re.sub(r"\s{2,}", " ", text))
    return text.strip(" ,:-!")


def _fix_wording(res: dict, words: list[dict], streamer: str) -> None:
    """Replace hype/clickbait hooks and titles with a concrete one-line summary."""
    if not (HYPE.search(res.get("hook") or "") or HYPE.search(res.get("title") or "")):
        return
    new = None
    if llm.available():
        new = llm.ask(REWRITE_PROMPT.format(streamer=streamer, hook=res.get("hook"), title=res.get("title"),
                                            transcript=_transcript_text(words)[:3000]), want_json=True, temperature=0.3,
                       system=SYSTEM_COPY)
    for k in ("hook", "title"):
        v = (new or {}).get(k) if isinstance(new, dict) else None
        res[k] = v if v and not HYPE.search(v) else _strip_hype(res.get(k) or "")
    log.info("curate: reworded hook/title -> %r / %r", res.get("hook"), res.get("title"))



def _transcript_text(words: list[dict]) -> str:
    lines, cur, t0 = [], [], None
    for w in words:
        if t0 is None:
            t0 = w["s"]
        cur.append(w["w"])
        if w["w"].endswith((".", "?", "!")) or len(cur) >= 14:
            lines.append(f"[{t0:6.1f}] {' '.join(cur)}")
            cur, t0 = [], None
    if cur:
        lines.append(f"[{t0:6.1f}] {' '.join(cur)}")
    return "\n".join(lines) or "(no speech detected)"


def _ensure(text: str, required: list[str], limit: int) -> str:
    for r in required:
        if r.lower() not in text.lower():
            candidate = f"{text} {r}".strip()
            if len(candidate) <= limit:
                text = candidate
    return text


def tag_first(title: str, campaign: dict) -> str:
    """7 Dec test plan: the campaign's @tag leads the title ("@FoltynFamily Foltyn did X in GTA 6 💀 #shorts"), as on
    the best-performing campaign clips by other clippers."""
    tags = [m for m in (campaign.get("must_include") or []) if m.startswith("@")]
    if not tags:
        return title
    body = re.sub(r"\s*#shorts\s*", " ", title, flags=re.I)
    for t in tags:
        body = re.sub(re.escape(t), " ", body, flags=re.I)
    body = re.sub(r"\s+", " ", body).strip(" -|,")
    full = f"{' '.join(tags)} {body}"[:90].strip()
    return full if len(full) + 8 >= 60 else full + " #shorts"   # 7 Dec checklist: titles under 60 characters


def first_line(description: str, campaign: dict) -> str:
    """Brief rule (Foltyn): a given line, e.g. "@FoltynFamily", must be the FIRST line of the description."""
    line = (campaign.get("description_first_line") or "").strip()
    if not line:
        return description
    rest = [ln for ln in (description or "").splitlines()]
    while rest and rest[0].strip() == line:
        rest.pop(0)
    return "\n".join([line] + rest)


def streamer_name(campaign: dict) -> str:
    s = campaign.get("streamer") or campaign.get("overlay_text") or (campaign.get("must_include") or [campaign["name"]])[0]
    return s.title() if s.isupper() else s


# Week 2 test (owner, 13 Dec: "agreed"): variant "twist" states the situation AND the twist plainly in the hook and
# title, like the best competitor Shorts ("Foltyn STOLE a car... someone was in the BACK"). Variant "tease" = default.
TWIST_NOTE = """

HOOK STYLE FOR THIS CLIP (A/B test, overrides "tease, don't spoil" for the hook and title only): write the hook
and title as a plain statement of what happens INCLUDING the twist, the way a friend would text it - who did what
and what went wrong (good: "He stole a car... someone was in the back", "Foltyn accidentally shot the homeowner",
"He walked out of prison, then the heli exploded"). Still max 7 words for the hook, still only what the transcript,
HUD or frames confirm, still no hype words. The cut itself still starts at the setup (no cold open of the payoff)."""


def curate(campaign: dict, words: list[dict], window_len: float, peak_rel: float, cfg: dict,
           images: list[bytes] | None = None, require_llm: bool = True, screen_lines: str | None = None,
           scene_text: str = "", providers: list[str] | None = None, models: list[str] | None = None,
           sees_images: bool | None = None, hint: str = "", video: bytes | None = None) -> dict:
    """One LLM call that picks the cut and writes metadata (and, with Gemini, also looks at the frames).
    Returns {"defer": True} when no LLM answered and require_llm is set - generic titles hurt reach."""
    streamer = streamer_name(campaign)
    must = campaign.get("must_include") or []
    minlen, maxlen = cfg["short_min_sec"], cfg["short_max_sec"]

    # Which judge(s) to ask, in order. Calibration passes one explicit provider/model. Normal runs use the ordered
    # `judges` list from settings (29 Nov calibration: DeepSeek V4.1 Flash looking at the frames was the only model
    # that got every clear-cut moment right), then the old provider chain as a last resort.
    if providers:
        attempts = [{"name": f"{providers[0]}:{(models or ['default'])[0]}", "providers": providers, "models": models,
                     "images": sees_images}]
    else:
        attempts = [{"name": j.get("name") or j["model"], "providers": [j["provider"]], "models": [j["model"]],
                     "images": bool(j.get("images"))} for j in (cfg.get("judges") or [])]
        attempts.append({"name": "fallback-chain", "providers": None, "models": None, "images": None})

    res = None
    # 4 Dec audit: judges looking at 4 stills missed the fast visual events the video scout found (a jet-ski tackle,
    # a man falling from the sky, a barrel-roll). When the window is available as video, a video model judges first.
    for vm in ([] if (providers or not video) else (cfg.get("video_judges") or [])):
        from .vscout import _ask_video
        res = _ask_video(vm, SYSTEM_EDITOR + "\n\n" + CURATE_PROMPT.format(
            name=campaign["name"], streamer=streamer, must=", ".join(must) or "none",
            rules=(campaign.get("rules") or "none").strip(), dur=window_len, peak=peak_rel,
            hint=f"\nA scout flagged this window: {hint}" if hint else "",
            transcript=_transcript_text(words), minlen=minlen, maxlen=maxlen,
            screen=screen_lines or "(not available)", vision=VIDEO_NOTE)
            + (TWIST_NOTE if cfg.get("hook_style") == "twist" else ""), video, timeout=240)
        if isinstance(res, dict) and "keep" in res:
            res["judged_by"] = f"video:{vm}"
            attempts = []
            break
        log.info("curate: video judge %s gave no answer - falling back to stills", vm)
        res = None
    for att in attempts:
        if not llm.available():
            break
        sees = att["images"] if att["images"] is not None else llm.first_provider() == "gemini"
        res = llm.ask(CURATE_PROMPT.format(
            name=campaign["name"], streamer=streamer, must=", ".join(must) or "none",
            rules=(campaign.get("rules") or "none").strip(), dur=window_len, peak=peak_rel,
            hint=f"\nA scout flagged this window: {hint}" if hint else "",
            transcript=_transcript_text(words), minlen=minlen, maxlen=maxlen,
            screen=screen_lines or "(not available)",
            vision=VISION_NOTE if images and sees else SEEN_NOTE.format(scene=scene_text) if scene_text else BLIND_NOTE)
            + (TWIST_NOTE if cfg.get("hook_style") == "twist" else ""),
            want_json=True, temperature=0.4, images=images if (sees or att["images"] is None) else None,
            system=SYSTEM_EDITOR, effort=cfg.get("judge_effort", "medium"), providers=att["providers"],
            models=att["models"], retries=1 if att["providers"] and not providers else 2)
        if isinstance(res, dict) and "keep" in res:
            res["judged_by"] = att["name"]
            break
        log.info("curate: judge %s gave no answer - trying the next one", att["name"])
    if require_llm and (not isinstance(res, dict) or "keep" not in res):
        return {"defer": True, "reason": "no LLM available for cut/title - retry next run"}

    if not isinstance(res, dict):
        # Heuristic fallback: centre a ~40 s cut so the spike lands ~60% in.
        length = min(maxlen, max(minlen, 22))
        start = max(0.0, peak_rel - 0.6 * length)
        res = {"keep": True, "reason": "heuristic", "start": start, "end": min(window_len, start + length),
               "hook": f"{streamer} in GTA 6", "title": f"{streamer} GTA 6 moment #shorts",
               "description": f"Clip from {streamer}'s GTA 6 stream.", "tags": ["gta 6", "gta vi", streamer.lower(), "gta 6 clips"]}

    if not res.get("keep", True):   # rejected: the model often leaves start/end empty
        log.info("curate: keep=False %s: %s", campaign["id"], str(res.get("reason"))[:160])
        return res
    try:
        score = float(res.get("score"))
    except (TypeError, ValueError):
        score = None
    min_score = float(cfg.get("min_score", 7))
    if res.get("reason") != "heuristic" and (score is None or score < min_score):
        log.info("curate: score %s < %s %s: %s", score, min_score, campaign["id"], str(res.get("what_happens"))[:160])
        return {**res, "keep": False, "reason": f"score {score} below {min_score:g}"}
    log.info("curate: what happens (score %s): %s | evidence: %s", score, str(res.get("what_happens"))[:200],
             "; ".join(map(str, res.get("evidence") or []))[:200])
    text = " ".join(str(res.get(k) or "") for k in ("title", "hook", "description"))
    if BANNED_TOPIC.search(text):   # the model sometimes keeps these despite the prompt
        log.info("curate: banned topic %s: %s", campaign["id"], res.get("title"))
        return {**res, "keep": False, "reason": f"banned topic (sexual content): {BANNED_TOPIC.search(text).group(0)}"}
    _fix_wording(res, words, streamer)
    # Clamp to valid ranges no matter what the model said.
    def num(v, default):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default
    s = max(0.0, num(res.get("start"), 0.0))
    e = min(window_len, num(res.get("end"), s + 40))
    if e - s < minlen:
        e = min(window_len, s + minlen)
        s = max(0.0, e - minlen)
    if e - s > maxlen:
        e = s + maxlen
    res["start"], res["end"] = round(s, 2), round(e, 2)

    title = re.sub(r"\s*#shorts\s*", " ", res.get("title") or "", flags=re.I)
    title = re.sub(r"\s+", " ", title).strip()
    title = _ensure(title, [m for m in must if not m.startswith("#") and len(m) <= 20 and "." not in m], 90)
    res["title"] = (title[:90] + " #shorts").strip()
    desc = res.get("description") or ""
    res["description"] = _ensure(desc, must, 4800) + "\n\n#GTA6 #GTAVI #shorts"
    if campaign.get("paid_disclosure"):
        res["description"] = "Paid partnership / clipping campaign.\n" + res["description"]
    res["tags"] = list(dict.fromkeys([t.lower() for t in (res.get("tags") or [])] + ["gta 6", "gta vi"]))[:15]
    # Cold-open moment and storytelling lines: keep only sane values (the renderer skips them when empty/None).
    t = num(res.get("teaser"), None)
    res["teaser"] = round(t, 2) if t is not None and s + 1.0 <= t <= e else None
    for k in ("setup_line", "end_line"):
        line = _strip_hype(str(res.get(k) or ""))
        if len(line.split()) > 9 or BANNED_TOPIC.search(line):
            line = ""
        res[k] = line
    log.info("curate: keep=%s %s [%.1f-%.1f] %s", res.get("keep"), campaign["id"], s, e, res["title"])
    return res


# ---------------------------------------------------------------------------------------------------------------
# Final judge (3 Dec): a stronger model sees the chosen cut and decides if it is good enough to post, and rewrites
# the on-screen text to grab attention. The first judge is cheap and fine at "what happens / is it safe", but it
# kept passing small, flat moments (owner, 3 Dec: "moment isn't funny, hook not catchy").

FINAL_SYSTEM = """You run a GTA 6 streamer-clips channel on YouTube Shorts and Instagram Reels and decide which cuts
get posted. Only a few clips per stream earn real views, so you post only what you would bet on. You are honest and
specific, and you never invent facts."""

FINAL_PROMPT = """Streamer: {streamer}
The first editor says this happens: {what}
{hint}
Transcript of the cut (seconds from the start of the cut, {dur:.0f} s long):
{transcript}

{frames_note}

What gets views for this streamer (other clippers' Shorts, views after 1-3 days):
{hits}
What did NOT (ours, or rejected by the channel owner):
{misses}
These examples show the KIND of moment that works or doesn't. A cut that resembles a hit is a good sign, not a reason
to mark it down (several clippers posting the same moment is normal - the best moments get clipped by everyone).

Score this cut honestly, 1-10 each:
- stop_scroll: do the first 3 seconds (hook text + what is on screen + what he says) make a stranger stay? They
  should build tension or curiosity (a teasing hook, his face, a setup that promises something). They must NOT give
  away the payoff (owner, 12 Dec: spoiling it in the first seconds kills watch time), so don't mark a cut down for
  holding the payoff back - only for a first 3 s that is flat AND has no hook that makes people wait for it.
- payoff: is there a real laugh, "no way" or "same" moment, not just talk?
- clarity: does a stranger get it with zero context?
- overall: would this be one of the streamer's most-viewed Shorts this week? Most cuts are 4-6. Give 8+ only if
  you'd bet it beats 2,000 views.
Then write the best on-screen text for it (only true facts from the transcript, the frames or the editor's summary):
- hook: max 7 words, the line that stops the scroll - punchy, ironic or curious, like the top comment (good: "GTA 6
  only sells pork sandwiches", "The bridge just ends", "He trusted a stranger. Big mistake", "No cops behind
  us... right?"; bad: flat descriptions like "His front bumper already fell off", or empty bait like "Wait for it").
  Tease, don't spoil: set up the situation and make people wait; never state the payoff/twist the clip builds to
  (bad: "He stole a car, then got carjacked"; good: "Nobody checked the back seat").
  No emojis, none of these words: epic, hilarious, insane, crazy, wild, shock, mystery, surprise, revealed, chaos.
- title: under 70 chars, includes "{streamer}", conversational with a twist, at most one 😭 or 💀 at the end.
- setup_line and end_line: max 7 words each, shown at the start and the end ("" if nothing true and funny).
Return JSON: {{"stop_scroll": n, "payoff": n, "clarity": n, "overall": n, "reason": "<one or two lines>",
"hook": str, "title": str, "setup_line": str, "end_line": str}}"""


def _bullets(items) -> str:
    return "\n".join(f"- {x}" for x in (items or [])) or "- (none yet)"


def final_judge(campaign: dict, words: list[dict], meta: dict, images: list[bytes] | None, fcfg: dict,
                hint: str = "", models: list[str] | None = None, video: bytes | None = None,
                hook_style: str = "") -> dict | None:
    """Returns the final judge's scores + copy, or None if no model answered.
    Models written "video:<model>" watch the cut itself (`video`, picture + audio) instead of 4 stills (4 Dec: the
    owner wants moments judged on what happens on screen)."""
    streamer = streamer_name(campaign)
    s, e = float(meta["start"]), float(meta["end"])
    cut = [{**w, "s": w["s"] - s, "e": w["e"] - s} for w in words if s - 0.3 <= w["s"] <= e + 0.3]
    prompt = FINAL_PROMPT.format(
        streamer=streamer, what=meta.get("what_happens") or "(not given)",
        hint=f"A scout flagged it because: {hint}" if hint else "",
        dur=e - s, transcript=_transcript_text(cut),
        frames_note="{frames_note}",
        hits=_bullets(fcfg.get("examples_hit")), misses=_bullets(fcfg.get("examples_miss")))
    if hook_style == "twist":
        prompt += TWIST_NOTE.replace("{", "{{").replace("}", "}}")
    for model in models or fcfg.get("models") or ["anthropic/claude-sonnet-5.5"]:
        if model.startswith("video:"):
            if not video:
                continue
            from .vscout import _ask_video
            res = _ask_video(model[6:], FINAL_SYSTEM + "\n\n" + prompt.replace(
                "{frames_note}", "The cut itself is attached as a video (picture and audio): watch it."), video, timeout=180)
        else:
            res = llm.ask(prompt.replace("{frames_note}", "Frames from the cut (in order) are attached: the stream "
                                         "picture, with the streamer's webcam as a small overlay." if images
                                         else "(no frames)"),
                          want_json=True, temperature=0.3, images=images, system=FINAL_SYSTEM,
                          providers=["openrouter"], models=[model], retries=1)
        if isinstance(res, dict) and "overall" in res:
            try:
                res["overall"] = float(res["overall"])
            except (TypeError, ValueError):
                continue
            res["model"] = model
            log.info("final judge %s: overall %s (stop %s, payoff %s, clarity %s) %s | hook %r", model, res.get("overall"),
                     res.get("stop_scroll"), res.get("payoff"), res.get("clarity"), str(res.get("reason"))[:160],
                     res.get("hook"))
            return res
        log.info("final judge: %s gave no answer", model)
    return None


RECOPY_PROMPT = """The vision reviewer rejected this GTA 6 Short ONLY because its on-screen text claims something the
footage doesn't show. The moment itself passed. Write new on-screen text that the clip fully supports.
Streamer: {streamer}
Rejected hook: {hook}
Rejected title: {title}
Reviewer's reason: {reason}
What the editor saw happen: {what}
Evidence quotes: {evidence}
Transcript of the cut: {transcript}
Rules: state only what the transcript quotes or the reviewer confirm; drop the unsupported claim entirely; the main
action must happen inside the cut, not before it starts. Hook max 7
words, tease the situation, never give away the payoff; title under 60 chars, includes "{streamer}", conversational,
at most one 😭 or 💀 at the end. No hype words (epic, hilarious, insane, crazy, wild, shock, mystery, surprise,
revealed, chaos), no consent jokes. setup_line / end_line: max 7 words each or "".
Return JSON: {{"hook": str, "title": str, "setup_line": str, "end_line": str}}"""


def recopy(campaign: dict, meta: dict, words: list[dict], reason: str) -> bool:
    """9 Dec audit (_1067) / 12 Dec: a reviewer reject for the wording only shouldn't waste a good moment. Ask for
    grounded text once; True if meta's hook or title changed."""
    if not llm.available():
        return False
    streamer = streamer_name(campaign)
    cut = [w for w in words if meta["start"] <= w["s"] <= meta["end"]]
    new = llm.ask(RECOPY_PROMPT.format(streamer=streamer, hook=meta.get("hook"), title=meta.get("title"),
                                       reason=str(reason)[:400], what=meta.get("what_happens") or "",
                                       evidence="; ".join(map(str, meta.get("evidence") or []))[:600],
                                       transcript=_transcript_text(cut)[:3000]),
                  want_json=True, temperature=0.3, system=SYSTEM_COPY)
    if not isinstance(new, dict):
        return False
    before = (meta.get("hook"), meta.get("title"))
    apply_copy(campaign, meta, new)
    log.info("recopy: %r / %r -> %r / %r", before[0], before[1], meta.get("hook"), meta.get("title"))
    return (meta.get("hook"), meta.get("title")) != before


def apply_copy(campaign: dict, meta: dict, new: dict) -> None:
    """Use the final judge's hook/title/lines when they pass the same hard filters as the first judge's."""
    streamer = streamer_name(campaign)
    must = campaign.get("must_include") or []
    hook = str(new.get("hook") or "").strip().strip('"')
    if hook and len(hook.split()) <= 9 and not HYPE.search(hook) and not BANNED_TOPIC.search(hook) \
            and not re.search(r"[\U0001F300-\U0001FAFF]", hook):
        meta["hook"] = hook
    title = re.sub(r"\s*#shorts\s*", " ", str(new.get("title") or ""), flags=re.I).strip()
    if title and streamer.lower() in title.lower() and len(title) <= 90 and not HYPE.search(title) \
            and not BANNED_TOPIC.search(title):
        title = _ensure(title, [m for m in must if not m.startswith("#") and len(m) <= 20 and "." not in m], 90)
        meta["title"] = (title[:90] + " #shorts").strip()
    for k in ("setup_line", "end_line"):
        if k in new:
            line = _strip_hype(str(new.get(k) or ""))
            meta[k] = "" if len(line.split()) > 9 or BANNED_TOPIC.search(line) else line
