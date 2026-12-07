"""Sentence-aware overlapping passage chunking with provenance IDs (Milestone 2 Step 2)."""

from __future__ import annotations

import hashlib
import re
import statistics
from typing import Callable

from .config import (
    CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS, MAX_QUESTION_TOKENS, MAX_SEQUENCE_TOKENS,
)
from .models import Document, Passage

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking decimals or section numbers like 1.2."""
    parts: list[str] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        for sent in _SENTENCE_BREAK.split(block):
            sent = sent.strip()
            if sent:
                parts.append(sent)
    return parts


def _passage_id(document_name: str, chunk_index: int, text: str) -> str:
    digest = hashlib.sha256(f"{document_name}\0{text}".encode("utf-8")).hexdigest()[:12]
    return f"{document_name}#{chunk_index}:{digest}"


def chunk_document(
    document: Document,
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[Passage]:
    """Split a cleaned document into sentence-aware overlapping passages."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")

    units: list[tuple[list[str], int | None, str | None, str | None]] = []
    for seg in document.segments:
        raw_seg = seg.original_text if seg.original_text is not None else seg.text
        for sent in split_sentences(seg.text):
            words = sent.split()
            if not words:
                continue
            # Split oversized single sentences cleanly so no chunk exceeds chunk_size.
            for start in range(0, len(words), chunk_size):
                units.append((words[start:start + chunk_size], seg.page, seg.section, raw_seg))

    if not units:
        return []

    passages: list[Passage] = []
    idx = 0
    chunk_num = 0
    while idx < len(units):
        words: list[str] = []
        pages: list[int] = []
        raw_parts: list[str] = []
        section: str | None = units[idx][2]
        end = idx
        while end < len(units):
            unit_words, page, unit_sec, raw_seg = units[end]
            if words and len(words) + len(unit_words) > chunk_size:
                break
            words.extend(unit_words)
            if page is not None:
                pages.append(page)
            if section is None and unit_sec is not None:
                section = unit_sec
            if raw_seg and (not raw_parts or raw_parts[-1] != raw_seg):
                raw_parts.append(raw_seg)
            end += 1

        text = " ".join(words)
        passages.append(Passage(
            passage_id=_passage_id(document.name, chunk_num, text),
            document_name=document.name,
            text=text,
            word_count=len(words),
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
            section=section,
            chunk_index=chunk_num,
            original_text="\n\n".join(raw_parts) if raw_parts else None,
        ))
        chunk_num += 1
        if end >= len(units):
            break

        # Step backwards by overlap words so neighbouring passages share context.
        if overlap == 0:
            idx = end
        else:
            carried = 0
            back = end
            while back > idx + 1 and carried + len(units[back - 1][0]) <= overlap:
                back -= 1
                carried += len(units[back][0])
            idx = back if back < end else end

    return passages


def validate_chunk_tokens(
    passages: list[Passage],
    count_embedding_tokens: Callable[[str], int],
    embedding_max_tokens: int,
    count_reader_tokens: Callable[[str], int],
    max_seq_tokens: int = MAX_SEQUENCE_TOKENS,
    max_question_tokens: int = MAX_QUESTION_TOKENS,
) -> dict:
    """Validate passage word counts against actual embedding and reader tokenizer budgets."""
    if not passages:
        raise ValueError("Cannot validate empty passage list")
    reader_budget = max_seq_tokens - max_question_tokens - 3  # [CLS], [SEP], [SEP]
    words = [p.word_count for p in passages]
    emb_tokens = [count_embedding_tokens(p.text) for p in passages]
    bert_tokens = [count_reader_tokens(p.text) for p in passages]
    return {
        "passages": len(passages),
        "word_count": {"min": min(words), "mean": round(statistics.mean(words), 1), "max": max(words)},
        "embedding_tokens": {
            "budget": embedding_max_tokens,
            "mean": round(statistics.mean(emb_tokens), 1),
            "max": max(emb_tokens),
            "exceeding_budget": sum(1 for t in emb_tokens if t > embedding_max_tokens),
        },
        "reader_tokens": {
            "budget": reader_budget,
            "mean": round(statistics.mean(bert_tokens), 1),
            "max": max(bert_tokens),
            "exceeding_budget": sum(1 for t in bert_tokens if t > reader_budget),
        },
    }
