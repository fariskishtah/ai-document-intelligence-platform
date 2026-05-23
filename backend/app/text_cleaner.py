from __future__ import annotations

import re

from app.language_utils import normalize_for_retrieval


def clean_text(text: str) -> str:
    """Normalize extracted text while preserving paragraph and heading structure."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"(\w)-\n(\w)", r"\1\2", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines())
    return normalize_for_retrieval(cleaned.strip())
