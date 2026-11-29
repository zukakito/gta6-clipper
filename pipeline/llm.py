"""LLM access with automatic fallback between free providers.

Order: Groq (GROQ_API_KEY, fast free tier, text only) -> Gemini (GEMINI_API_KEY, can see images)
-> OpenRouter (OPENROUTER_API_KEY, optional; its free models: 50 requests/day, 1,000/day after a one-time $10 top-up).
Model names change over time, so each provider's usable models are listed on first use.
A provider that is rate-limited/down on two calls in a row is skipped for the rest of the run
(oversized prompts and bad JSON don't count as outages).
"""
from __future__ import annotations

import base64
import json
import re
import time

import requests

from .common import env, log

GEMINI = "https://generativelanguage.googleapis.com/v1beta"
GROQ = "https://api.groq.com/openai/v1"
OPENROUTER = "https://openrouter.ai/api/v1"
_models: dict[str, list[str]] = {}
_fail: dict[str, int] = {"groq": 0, "gemini": 0, "openrouter": 0}
_spent: set[str] = set()   # models whose daily quota is used up (skipped for the rest of the run)
MAX_PROMPT_CHARS = 18000   # ~5k tokens: fits Groq's free-tier per-minute token cap with room for the reply


def _providers() -> list[str]:
    out = []
    if env("GROQ_API_KEY") and _fail["groq"] < 2:
        out.append("groq")
    if env("GEMINI_API_KEY") and _fail["gemini"] < 2:
        out.append("gemini")
    if env("OPENROUTER_API_KEY") and _fail["openrouter"] < 2:
        out.append("openrouter")
    return out


def available() -> bool:
    return bool(_providers())


def _list_gemini(key: str) -> list[str]:
    if env("GEMINI_MODEL"):
        return [env("GEMINI_MODEL")]
    try:
        r = requests.get(GEMINI + "/models", params={"key": key, "pageSize": 200}, timeout=30)
        r.raise_for_status()
        names = [m["name"].split("/", 1)[1] for m in r.json().get("models", [])
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
    except Exception as e:  # noqa: BLE001
        log.warning("gemini: cannot list models: %s", e)
        names = []

    def rank(n: str):
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", n)[:1]] or [0.0]
        return (n == "gemini-flash-latest", "lite" not in n, not any(t in n for t in ("preview", "exp", "thinking")), nums[0])
    flash = sorted((n for n in names if "flash" in n and not any(t in n for t in ("image", "tts", "live", "audio", "embedding"))),
                   key=rank, reverse=True)
    return flash[:3] or ["gemini-flash-latest"]


def _list_groq(key: str) -> list[str]:
    if env("GROQ_MODEL"):
        return [env("GROQ_MODEL")]
    # Each Groq model has its own free daily quota, so several good models multiply the budget.
    preferred = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "moonshotai/kimi-k2-instruct", "qwen/qwen3-32b",
                 "meta-llama/llama-4-maverick-17b-128e-instruct", "meta-llama/llama-4-scout-17b-16e-instruct",
                 "openai/gpt-oss-20b"]
    try:
        r = requests.get(GROQ + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        r.raise_for_status()
        have = {m["id"] for m in r.json().get("data", []) if m.get("active", True)}
        picks = [m for m in preferred if m in have]
        return picks[:5] or sorted(have)[:2]
    except Exception as e:  # noqa: BLE001
        log.warning("groq: cannot list models: %s", e)
        return preferred[:2]


def _list_openrouter(key: str) -> list[str]:
    # "openrouter/free" routes to whichever free model is up (free models rotate); override with OPENROUTER_MODELS.
    return [m.strip() for m in (env("OPENROUTER_MODELS") or "openrouter/free").split(",") if m.strip()]


def _call_openrouter(model: str, prompt: str, want_json: bool, temperature: float, images, system=None, effort=None):
    msg = prompt + ("\n\nRespond with JSON only." if want_json else "")
    content = msg if not images else [{"type": "text", "text": msg}] + [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(im).decode()}}
        for im in images]
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    r = requests.post(OPENROUTER + "/chat/completions", timeout=60, json={"model": model, "temperature": temperature,
                      "messages": messages}, headers={"Authorization": f"Bearer {env('OPENROUTER_API_KEY')}",
                      "X-Title": "gta6-clipper"})
    return r, (lambda: r.json()["choices"][0]["message"]["content"])


def _json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}|\[.*\]", text, flags=re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            return None


def _call_gemini(model: str, prompt: str, want_json: bool, temperature: float, images, system=None, effort=None):
    parts = [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(im).decode()}} for im in (images or [])]
    parts.append({"text": prompt})
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": {"temperature": temperature}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if want_json:
        body["generationConfig"]["responseMimeType"] = "application/json"
    r = requests.post(f"{GEMINI}/models/{model}:generateContent", params={"key": env("GEMINI_API_KEY")}, json=body, timeout=25)
    return r, (lambda: r.json()["candidates"][0]["content"]["parts"][0]["text"])


def _call_groq(model: str, prompt: str, want_json: bool, temperature: float, images, system=None, effort=None):
    msg = prompt + ("\n\nRespond with JSON only." if want_json else "")
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": msg}]
    body = {"model": model, "temperature": temperature, "messages": messages}
    if want_json:
        body["response_format"] = {"type": "json_object"}   # Groq JSON mode: always valid JSON
    if "gpt-oss" in model:
        # low by default so the free daily quota lasts; the clip judge asks for "medium" (quality matters there)
        body["reasoning_effort"] = effort or "low"
    elif "qwen3" in model:
        body["reasoning_effort"] = "none"
    r = requests.post(GROQ + "/chat/completions", headers={"Authorization": f"Bearer {env('GROQ_API_KEY')}"}, json=body, timeout=40)
    return r, (lambda: r.json()["choices"][0]["message"]["content"])


def _retry_after(r) -> float | None:
    try:
        h = getattr(r, "headers", {}) or {}
        v = h.get("retry-after") or h.get("Retry-After")
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def ask(prompt: str, want_json: bool = False, temperature: float = 0.4, images: list[bytes] | None = None,
        retries: int = 2, system: str | None = None, effort: str | None = None,
        models: list[str] | None = None, providers: list[str] | None = None) -> str | dict | list | None:
    """Try each available provider/model in turn. Returns None if all fail.
    system: standing role/rules sent as the system message; effort: reasoning effort for gpt-oss models.
    models/providers: restrict this call to these Groq models / providers (cheap side checks). Failures of a
    restricted call never mark a provider as down for the main calls."""
    if len(prompt) > MAX_PROMPT_CHARS:   # Groq free tier rejects big requests with 413 (tokens-per-minute cap)
        prompt = prompt[:MAX_PROMPT_CHARS] + "\n...(truncated)"
    for prov in _providers():
        if providers and prov not in providers:
            continue
        hard_fail = False
        key = env({"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}[prov])
        if prov not in _models:
            _models[prov] = {"groq": _list_groq, "gemini": _list_gemini, "openrouter": _list_openrouter}[prov](key)
            log.info("%s: model order %s", prov, _models[prov])
        call = {"groq": _call_groq, "gemini": _call_gemini, "openrouter": _call_openrouter}[prov]
        mlist = list(models) if (models and (prov == "groq" or providers)) else _models[prov]
        for attempt in range(retries * len(mlist)):
            model = mlist[attempt % len(mlist)]
            if model in _spent:
                continue
            try:
                r, text_of = call(model, prompt, want_json, temperature, images, system, effort)
                if r.status_code == 413:   # this prompt is too big for the free tier - not an outage
                    log.warning("%s: %s says the request is too large (%d chars) - skipping it", prov, model, len(prompt))
                    break
                if r.status_code == 400 and "json" in r.text.lower():
                    log.warning("%s: %s produced invalid JSON - retrying", prov, model)
                    continue
                wait = _retry_after(r)
                if r.status_code == 429 and wait is not None and wait <= 40:   # per-minute limit: just wait it out
                    log.info("%s: %s rate-limited, waiting %.0fs", prov, model, wait)
                    time.sleep(wait + 1)
                    continue
                if r.status_code == 429 and ("per day" in r.text or "TPD" in r.text or "RPD" in r.text or (wait or 0) > 40):
                    log.warning("%s: %s daily quota used up - trying the next model", prov, model)
                    _spent.add(model)
                    continue
                if r.status_code in (404, 429, 500, 502, 503):
                    log.warning("%s: %s returned %s %s", prov, model, r.status_code, r.text[:300])
                    hard_fail = True
                    time.sleep(2 * (attempt + 1))
                    continue
                r.raise_for_status()
                text = text_of()
                out = _json(text) if want_json else text.strip()
                if want_json and out is None:
                    log.warning("%s: %s reply was not parseable JSON - retrying", prov, model)
                    continue
                _fail[prov] = 0
                return out
            except requests.RequestException as e:
                hard_fail = True
                log.warning("%s call failed on %s: %s", prov, model, str(e)[:200])
                time.sleep(2)
            except Exception as e:  # noqa: BLE001
                log.warning("%s call failed on %s: %s", prov, model, str(e)[:200])
                time.sleep(2)
        if all(m in _spent for m in _models[prov]):
            log.warning("%s: every model's daily quota is used up - skipped for the rest of this run", prov)
            _fail[prov] = 2
            continue
        if not hard_fail or models or providers:
            continue
        _fail[prov] += 1
        if _fail[prov] >= 2:
            log.warning("%s: failing repeatedly - skipped for the rest of this run", prov)
    return None


def first_provider() -> str | None:
    """The provider that will answer first (Groq is text-only; Gemini also sees images)."""
    p = _providers()
    return p[0] if p else None


def can_see_images() -> bool:
    return "gemini" in _providers()
