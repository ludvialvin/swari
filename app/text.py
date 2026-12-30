"""Text preparation: normalisation, sentence splitting and chunking.

Long inputs are split into sentence-sized chunks because neural TTS models have
a fixed input window (and degrade when it is exceeded).
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+|(?<=[;:])\s+|\n+")
_CLAUSE_SPLIT = re.compile(r"(?<=[,–—-])\s+")

#: Characters worth keeping; everything else that is a control/format char goes.
_KEEP_PUNCT = set(".,!?;:'\"()[]-–—…«»“”‘’/&%$€@#*+=<>")


def normalize_text(text: str) -> str:
    """Collapse whitespace and strip characters the models cannot voice."""
    if not text:
        return ""
    cleaned_chars: list[str] = []
    for char in unicodedata.normalize("NFC", text):
        if char in "\n\r\t":
            cleaned_chars.append(" ")
            continue
        category = unicodedata.category(char)
        if category.startswith("C"):
            continue
        if category.startswith(("L", "N", "P", "S", "Z", "M")):
            cleaned_chars.append(char)
    cleaned = _WHITESPACE.sub(" ", "".join(cleaned_chars)).strip()
    return cleaned


def split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_SPLIT.split(text) if part and part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _hard_wrap(piece: str, max_chars: int) -> list[str]:
    """Wrap a clause on word boundaries, slicing words that exceed the budget.

    A single token longer than ``max_chars`` (a URL, a base64 blob, a very long
    compound) has to be cut mid-word; otherwise the model would receive an input
    longer than its window.
    """
    words: list[str] = []
    for word in piece.split(" "):
        while len(word) > max_chars:
            words.append(word[:max_chars])
            word = word[max_chars:]
        words.append(word)

    chunks: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars or not current:
            current = candidate
            continue
        chunks.append(current)
        current = word
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, max_chars: int = 280) -> list[str]:
    """Split text into chunks no longer than ``max_chars``.

    Splitting prefers sentence boundaries, then clause boundaries, and only
    falls back to hard wrapping when a single clause is still too long.
    """
    normalized = normalize_text(text)
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    units: list[str] = []
    for sentence in split_sentences(normalized):
        if len(sentence) <= max_chars:
            units.append(sentence)
            continue
        units.extend(_CLAUSE_SPLIT.split(sentence))

    chunks: list[str] = []
    current = ""
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        if len(unit) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_wrap(unit, max_chars))
            continue
        candidate = f"{current} {unit}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks


def summarize(text: str, limit: int = 80) -> str:
    flat = _WHITESPACE.sub(" ", text or "").strip()
    return flat if len(flat) <= limit else f"{flat[: limit - 1].rstrip()}…"
