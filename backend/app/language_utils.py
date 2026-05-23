"""Arabic-English text normalization and language detection utilities."""

from __future__ import annotations

import re
from typing import Literal


Language = Literal["arabic", "english", "mixed", "unknown"]
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
TATWEEL = "\u0640"


def normalize_arabic(text: str, normalize_taa_marbuta: bool = False) -> str:
    """Normalize common Arabic variants while preserving readable punctuation."""
    normalized = text.replace(TATWEEL, "")
    normalized = re.sub("[إأآٱا]", "ا", normalized)
    normalized = normalized.replace("ى", "ي")
    normalized = normalized.replace("ؤ", "و").replace("ئ", "ي")
    if normalize_taa_marbuta:
        normalized = normalized.replace("ة", "ه")
    normalized = re.sub(r"[\u064B-\u065F\u0670]", "", normalized)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def detect_language(text: str) -> Language:
    """Detect whether text is Arabic, English, mixed, or unknown."""
    arabic_chars = len(ARABIC_RE.findall(text))
    latin_chars = len(LATIN_RE.findall(text))
    if arabic_chars == 0 and latin_chars == 0:
        return "unknown"
    if arabic_chars and latin_chars:
        return "mixed"
    return "arabic" if arabic_chars else "english"


def dominant_language(text: str, override: str = "auto") -> Language:
    """Choose response language from UI override and detected text language."""
    normalized_override = override.lower()
    if normalized_override in {"arabic", "english"}:
        return normalized_override  # type: ignore[return-value]
    language = detect_language(text)
    if language == "mixed":
        arabic_chars = len(ARABIC_RE.findall(text))
        latin_chars = len(LATIN_RE.findall(text))
        return "arabic" if arabic_chars >= latin_chars else "english"
    return language


def normalize_for_retrieval(text: str) -> str:
    """Normalize mixed Arabic-English text before indexing or querying."""
    text = normalize_arabic(text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()
