"""End-to-end retrieve-then-read pipeline and UI helpers."""

from __future__ import annotations

import hashlib
import html
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_document
from .config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS, DEFAULT_THRESHOLD, TOP_K
from .extraction import ExtractionError, extract_document
from .models import Passage
from .preprocessing import preprocess_document
from .reader import SpanPrediction
from .retrieval import RetrievalResult


@dataclass
class Candidate:
    retrieved: RetrievalResult
    span: SpanPrediction


@dataclass
class QAResult:
    question: str
    method: str
    threshold: float
    candidates: list[Candidate]
    best: Candidate | None
    latency_ms: float
    retrieval_ms: float = 0.0
    reader_ms: float = 0.0

    @property
    def answered(self) -> bool:
        return self.best is not None and self.best.span.margin > self.threshold

    @property
    def answer(self) -> str:
        return self.best.span.text if self.answered else ""


class QAPipeline:
    """Shared retrieve-then-read QA pipeline applying one reader, k, and threshold across retrievers."""

    def __init__(self, index, reader, threshold: float = DEFAULT_THRESHOLD, min_dense_score: float = 0.20):
        self.index = index
        self.reader = reader
        self.threshold = threshold
        self.min_dense_score = min_dense_score

    def ask(self, question: str, method: str = "sbert", k: int = TOP_K) -> QAResult:
        query = question.strip()
        if not query:
            raise ValueError("Question cannot be empty")
        t_ret0 = time.perf_counter()
        hits = self.index.retriever(method).search(query, k)
        if method == "sbert" and self.min_dense_score > 0.0:
            hits = [h for h in hits if h.score >= self.min_dense_score]
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
        t_read0 = time.perf_counter()
        candidates = [Candidate(hit, self.reader.read(query, hit.passage.text)) for hit in hits]
        reader_ms = (time.perf_counter() - t_read0) * 1000.0
        usable = [c for c in candidates if c.span.text.strip() and math.isfinite(c.span.margin)]
        best = max(usable, key=lambda c: c.span.margin, default=None)
        return QAResult(
            query, method, self.threshold, candidates, best,
            retrieval_ms + reader_ms, retrieval_ms, reader_ms,
        )


def load_threshold(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    if not math.isfinite(float(data["threshold"])):
        raise ValueError(f"Non-finite threshold in '{p}'")
    return data


def files_signature(files: list[tuple[str, bytes]]) -> str:
    parts = sorted(f"{name}\0{hashlib.sha256(data).hexdigest()}" for name, data in files)
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def process_uploads(
    files: list[tuple[str, bytes]],
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> tuple[list[Passage], dict[str, str]]:
    """Extract, clean, and chunk uploaded files in memory."""
    passages: list[Passage] = []
    errors: dict[str, str] = {}
    seen: set[str] = set()
    for name, data in files:
        if name.lower() in seen:
            errors[name] = "Skipped duplicate filename"
            continue
        try:
            doc = preprocess_document(extract_document(data, name=name))
            passages.extend(chunk_document(doc, chunk_size, overlap))
            seen.add(name.lower())
        except ExtractionError as exc:
            errors[name] = str(exc)
    return passages, errors


def highlight_html(text: str, start: int, end: int) -> str:
    """Render passage text safely as HTML with the extracted span highlighted."""
    if not 0 <= start <= end <= len(text):
        raise ValueError("Highlight offsets out of bounds")
    before, ans, after = (html.escape(s) for s in (text[:start], text[start:end], text[end:]))
    return (
        f'<div style="white-space:pre-wrap;line-height:1.6">'
        f'{before}<mark style="background:#ffe58f;color:#111">{ans}</mark>{after}</div>'
    )
