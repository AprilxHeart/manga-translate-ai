"""
Translator — supports argostranslate (free/offline), OpenAI, and Anthropic.
Default backend: argos (en→th, no API key needed).
Caches results in memory to avoid duplicate work.
"""
from __future__ import annotations
import json
from config import (
    TRANSLATOR_BACKEND,
    ARGOS_FROM_LANG, ARGOS_TO_LANG,
    OPENAI_MODEL, OPENAI_API_KEY,
    CLAUDE_MODEL, ANTHROPIC_API_KEY,
)

_cache: dict[str, str] = {}
_argos_translate_fn = None  # lazy-loaded


# ── Argos (free, offline) ─────────────────────────────────────────────────────

def _ensure_argos_package(from_code: str, to_code: str) -> None:
    """Download the language package if not already installed."""
    import argostranslate.package

    installed = {(p.from_code, p.to_code) for p in argostranslate.package.get_installed_packages()}
    if (from_code, to_code) not in installed:
        print(f"  [argos] Downloading {from_code}→{to_code} package...")
        argostranslate.package.update_package_index()
        available = argostranslate.package.get_available_packages()
        pkg = next(
            (p for p in available if p.from_code == from_code and p.to_code == to_code),
            None,
        )
        if pkg is None:
            raise RuntimeError(f"No argostranslate package for {from_code}→{to_code}")
        argostranslate.package.install_from_path(pkg.download())
        print("  [argos] Package installed.")


def _get_argos_fn():
    global _argos_translate_fn
    if _argos_translate_fn is None:
        import argostranslate.translate
        _ensure_argos_package(ARGOS_FROM_LANG, ARGOS_TO_LANG)
        installed = argostranslate.translate.get_installed_languages()
        from_lang = next((l for l in installed if l.code == ARGOS_FROM_LANG), None)
        to_lang = next((l for l in installed if l.code == ARGOS_TO_LANG), None)
        if from_lang is None or to_lang is None:
            raise RuntimeError(f"Language not found: {ARGOS_FROM_LANG}→{ARGOS_TO_LANG}")
        translation = from_lang.get_translation(to_lang)
        _argos_translate_fn = translation.translate
    return _argos_translate_fn


def _argos_translate_batch(texts: list[str]) -> list[str]:
    fn = _get_argos_fn()
    return [fn(t) for t in texts]


# ── OpenAI ────────────────────────────────────────────────────────────────────

_BATCH_SYSTEM = (
    "You are a manga translator. "
    "Translate each dialogue line into natural Thai. "
    "Keep tone, emotion, and casual speech style. "
    "You will receive a JSON array of strings. "
    "Return a JSON array of translated strings in the same order. "
    "Return only the JSON array, no explanation."
)


def _openai_translate_batch(texts: list[str]) -> list[str]:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": _BATCH_SYSTEM},
            {"role": "user", "content": json.dumps(texts, ensure_ascii=False)},
        ],
        temperature=0.3,
    )
    result = json.loads(response.choices[0].message.content.strip())
    if isinstance(result, list) and len(result) == len(texts):
        return result
    raise ValueError(f"Unexpected OpenAI response: {result}")


# ── Anthropic ─────────────────────────────────────────────────────────────────

def _claude_translate_batch(texts: list[str]) -> list[str]:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2048,
        system=_BATCH_SYSTEM,
        messages=[{"role": "user", "content": json.dumps(texts, ensure_ascii=False)}],
    )
    result = json.loads(message.content[0].text.strip())
    if isinstance(result, list) and len(result) == len(texts):
        return result
    raise ValueError(f"Unexpected Claude response: {result}")


# ── Public API ────────────────────────────────────────────────────────────────

def translate_batch(texts: list[str], backend: str = TRANSLATOR_BACKEND) -> list[str]:
    """
    Translate a list of strings. Cached. Falls back to original on error.
    backend: "argos" | "openai" | "claude"
    """
    results = [""] * len(texts)
    uncached_idx: list[int] = []
    uncached_txt: list[str] = []

    for i, t in enumerate(texts):
        if t in _cache:
            results[i] = _cache[t]
        else:
            uncached_idx.append(i)
            uncached_txt.append(t)

    if uncached_txt:
        try:
            if backend == "claude":
                translated = _claude_translate_batch(uncached_txt)
            elif backend == "openai":
                translated = _openai_translate_batch(uncached_txt)
            else:
                translated = _argos_translate_batch(uncached_txt)

            for idx, orig, trans in zip(uncached_idx, uncached_txt, translated):
                _cache[orig] = trans
                results[idx] = trans

        except Exception as e:
            print(f"  [translator] Error ({backend}): {e} — keeping original")
            for idx, orig in zip(uncached_idx, uncached_txt):
                results[idx] = orig

    return results


def translate_one(text: str, backend: str = TRANSLATOR_BACKEND) -> str:
    return translate_batch([text], backend)[0]
