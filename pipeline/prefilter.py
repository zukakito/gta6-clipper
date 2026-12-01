"""Cheap first pass before the main clip judge.

The judge (gpt-oss-120b, medium reasoning, transcript + OCR + frames) is the pipeline's most expensive call: on
28-29 Nov a 2-day catch-up used the whole free daily quota by early afternoon, mostly on windows the judge then
rejected as "just chatting" or for slurs. Two cheap checks now run first:
1. free: a slur count on the window transcript (campaigns ban hate speech; the judge rejected every such window);
2. a short, low-effort yes/no call on a small model with its own daily quota, which only drops windows that are
   clearly nothing (talking to chat, donations, setup, food, menus, idle driving).
Both lean towards passing: anything unsure, and any failure of the quick call, goes on to the full judge.
"""
from __future__ import annotations

import re

from . import llm
from .common import log

# Hard slurs only (not ordinary swearing). Counted on the ~75 s window the judge would see.
SLUR = re.compile(r"\bn+[i1]+g{2,}(?:a+h?|as|az|uh|ers?|er|s|z)?\b|\bfag(?:got)?s?\b|\bretard(?:ed|s)?\b", re.I)

QUICK_SYSTEM = ("You screen short windows of GTA 6 livestream transcripts for a Shorts editor. Be generous: say yes "
                "whenever a clip might be in there. Only say no when the window is clearly empty.")


def slur_count(text: str) -> int:
    return len(SLUR.findall(text or ""))


def quick_check(text: str, streamer: str, cfg: dict, scene_text: str = "") -> tuple[bool, str]:
    """(maybe_clip, why). Fails open: returns True when the quick model is off, unavailable or unsure."""
    if not cfg.get("quick_judge", True):
        return True, "quick check off"
    if len((text or "").split()) < 15:
        return True, "too short to judge quickly"
    prompt = f"""Transcript of a ~75 s window from {streamer}'s GTA 6 livestream (speech-to-text, may have errors):
\"\"\"{text[:3500]}\"\"\"
{scene_text or "(no picture description available - judge from the transcript)"}

Could this window contain a clip-worthy moment? That means something happening in the game (crash, chase, fail,
fight, death, police, funny NPC, surprise, mission twist, big win) with {streamer} reacting to it, or a genuinely
funny or quotable line about the game. {streamer}'s own reaction to the game itself also counts, even with no action:
how real it looks, the map size, the water or graphics, a strange NPC, trying a feature for the first time
(top clips by other clippers are exactly these: "finds out how big the map is", "says the water looks like AI").
A visible event in the picture description (crash, chase, shootout, police, fall) counts as something happening.
Answer "maybe": false ONLY if it is clearly just talking to chat, reading donations/subs/raids, stream setup,
food or other off-topic talk, browsing menus, loading, or calm driving with no comment about the game.
JSON: {{"maybe": true or false, "why": "max 12 words"}}"""
    res = llm.ask(prompt, want_json=True, temperature=0.1, system=QUICK_SYSTEM, effort="low", retries=1,
                  models=cfg.get("quick_models") or ["openai/gpt-oss-20b"], providers=["groq"])
    if not isinstance(res, dict) or "maybe" not in res:
        log.info("prefilter: quick check unavailable - passing to the judge")
        return True, "quick check unavailable"
    maybe = res.get("maybe")
    if isinstance(maybe, str):
        maybe = maybe.strip().lower() not in ("false", "no", "0")
    return bool(maybe), str(res.get("why") or "")[:120]
