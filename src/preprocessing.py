"""Text cleaning preserving numbers, dates, punctuation, and stop words (Milestone 2 Step 2)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .models import Document, Segment

_HYPHEN_WRAP = re.compile(r"([A-Za-z])-\n([a-z])")
_MULTI_SPACE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_LINE_WRAP = re.compile(r"(?<![.!?:;\n])\n(?=[a-z])")


def clean_text(text: str) -> str:
    """Normalise Unicode/whitespace and repair line-break hyphenation."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")  # soft hyphen
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_WRAP.sub(r"\1\2", text)
    text = _LINE_WRAP.sub(" ", text)
    lines = [_MULTI_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    return _MULTI_NEWLINE.sub("\n\n", "\n".join(lines)).strip()


def _strip_repeated_edges(segments: list[Segment]) -> list[Segment]:
    """Remove identical header/footer lines repeated across 3+ PDF pages."""
    if len(segments) < 3 or any(s.page is None for s in segments):
        return segments
    first_lines: Counter[str] = Counter()
    last_lines: Counter[str] = Counter()
    for seg in segments:
        lines = [line.strip() for line in seg.text.splitlines() if line.strip()]
        if lines:
            first_lines[lines[0]] += 1
            last_lines[lines[-1]] += 1

    threshold = max(3, len(segments) // 2 + 1)
    bad_headers = {line for line, count in first_lines.items() if count >= threshold and len(line) < 120}
    bad_footers = {line for line, count in last_lines.items() if count >= threshold and len(line) < 120}
    if not bad_headers and not bad_footers:
        return segments

    cleaned: list[Segment] = []
    for seg in segments:
        lines = seg.text.splitlines()
        if lines and lines[0].strip() in bad_headers:
            lines = lines[1:]
        if lines and lines[-1].strip() in bad_footers:
            lines = lines[:-1]
        cleaned.append(Segment(
            text="\n".join(lines).strip(),
            page=seg.page,
            section=seg.section,
            original_text=seg.original_text,
        ))
    return cleaned


def preprocess_document(document: Document) -> Document:
    """Clean all segments of a document while preserving source metadata and original text."""
    segments = [
        Segment(
            text=clean_text(seg.text),
            page=seg.page,
            section=seg.section,
            original_text=seg.original_text if seg.original_text is not None else seg.text,
        )
        for seg in document.segments
        if seg.text.strip()
    ]
    segments = _strip_repeated_edges(segments)
    segments = [seg for seg in segments if seg.text]
    return Document(name=document.name, file_type=document.file_type, segments=segments)
