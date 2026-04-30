"""
Translator — supports argostranslate (free/offline), OpenAI, and Anthropic.
Default backend: argos (en→th, no API key needed).
Caches results in memory. Retries on failure. Chunks large batches.
"""
from __future__ import annotations
import json
import time
from config import (
    TRANSLATOR_BACKEND,
    ARGOS_FROM_LANG, ARGOS_TO_LANG,
    OPENAI_MODEL, OPENAI_API_KEY,
    CLAUDE_MODEL, ANTHROPIC_API_KEY,
)

_cache: dict[str, str] = {}
_argos_translate_fn = None  # lazy-loaded

MAX_BATCH_SIZE = 20   # chunk large batches to limit blast radius
MAX_RETRIES = 3
RETRY_DELAY = 2.0     # seconds, doubles each attempt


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
    raw = response.choices[0].message.content.strip()
    # Handle markdown-wrapped JSON (```json ... ```)
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    result = json.loads(raw)
    if isinstance(result, list) and len(result) == len(texts):
        return result
    raise ValueError(f"Unexpected OpenAI response length: got {len(result)}, expected {len(texts)}")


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
    raw = message.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    result = json.loads(raw)
    if isinstance(result, list) and len(result) == len(texts):
        return result
    raise ValueError(f"Unexpected Claude response length: got {len(result)}, expected {len(texts)}")


# ── Internal helpers ──────────────────────────────────────────────────────────

def _call_with_retry(fn, texts: list[str]) -> list[str]:
    """Call a translation function with exponential backoff retry."""
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(texts)
        except Exception as e:
            last_error = e
            if attempt < MAX_RETRIES:
                wait = RETRY_DELAY * (2 ** (attempt - 1))
                print(f"  [translator] Attempt {attempt}/{MAX_RETRIES} failed: {e} — retrying in {wait:.1f}s")
                time.sleep(wait)
    raise last_error  # type: ignore[misc]


def _get_backend_fn(backend: str):
    if backend == "claude":
        return _claude_translate_batch
    elif backend == "openai":
        return _openai_translate_batch
    else:
        return _argos_translate_batch


# ── Public API ────────────────────────────────────────────────────────────────

def translate_batch(texts: list[str], backend: str = TRANSLATOR_BACKEND) -> list[str]:
    """
    Translate a list of strings. Cached. Chunked. Retried.
    Falls back to original text on persistent failure.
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

    if not uncached_txt:
        return results

    fn = _get_backend_fn(backend)

    # Process in chunks to limit blast radius on failure
    for chunk_start in range(0, len(uncached_txt), MAX_BATCH_SIZE):
        chunk_end = min(chunk_start + MAX_BATCH_SIZE, len(uncached_txt))
        chunk_texts = uncached_txt[chunk_start:chunk_end]
        chunk_indices = uncached_idx[chunk_start:chunk_end]

        try:
            translated = _call_with_retry(fn, chunk_texts)
            for idx, orig, trans in zip(chunk_indices, chunk_texts, translated):
                _cache[orig] = trans
                results[idx] = trans
        except Exception as e:
            print(f"  [translator] Chunk failed after {MAX_RETRIES} retries ({backend}): {e} — keeping original")
            for idx, orig in zip(chunk_indices, chunk_texts):
                results[idx] = orig

    return results


def translate_one(text: str, backend: str = TRANSLATOR_BACKEND) -> str:
    return translate_batch([text], backend)[0]
