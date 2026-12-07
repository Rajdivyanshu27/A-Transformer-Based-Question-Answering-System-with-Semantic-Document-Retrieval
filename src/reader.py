"""BERT extractive QA reader with overlapping token windows and abstention margin (Milestone 2 Step 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import (
    MAX_ANSWER_TOKENS, MAX_QUESTION_TOKENS, MAX_SEQUENCE_TOKENS,
    PRETRAINED_QA_MODEL, WINDOW_STRIDE_TOKENS,
)


class ReaderError(Exception):
    """Raised when the reader fails to load or process input."""


@dataclass
class WindowOutput:
    start_logits: np.ndarray
    end_logits: np.ndarray
    offsets: list[tuple[int, int] | None]
    cls_index: int = 0


@dataclass
class SpanPrediction:
    text: str
    start: int
    end: int
    span_score: float
    null_score: float

    @property
    def margin(self) -> float:
        return self.span_score - self.null_score


def select_span(
    context: str, windows: Sequence[WindowOutput], max_answer_tokens: int = MAX_ANSWER_TOKENS,
) -> SpanPrediction:
    """Pick the highest-scoring valid passage span across all windows and compute [CLS] margin."""
    if not windows:
        raise ReaderError("Tokenizer produced zero windows")
    null_score = min(float(w.start_logits[w.cls_index] + w.end_logits[w.cls_index]) for w in windows)
    best: tuple[float, int, int] | None = None
    for window in windows:
        usable = [i for i, off in enumerate(window.offsets) if off is not None and off[1] > off[0]]
        allowed = set(usable)
        for first in usable:
            for last in range(first, first + max_answer_tokens):
                if last not in allowed:
                    continue
                score = float(window.start_logits[first] + window.end_logits[last])
                if best is None or score > best[0]:
                    best = (score, window.offsets[first][0], window.offsets[last][1])
    if best is None:
        return SpanPrediction("", 0, 0, float("-inf"), null_score)
    score, start, end = best
    return SpanPrediction(context[start:end], start, end, score, null_score)


class BertReader:
    """Extractive reader compatible with any Hugging Face QuestionAnswering checkpoint (CPU or CUDA)."""

    def __init__(self, model_name: str = PRETRAINED_QA_MODEL, batch_size: int = 8, device: str | None = None):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            self._model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        except Exception as exc:
            raise ReaderError(f"Could not load QA model '{model_name}': {exc}") from exc
        self._torch = torch
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device).eval()
        self.model_name = model_name
        self.batch_size = batch_size

    def _windows(self, question: str, context: str) -> list[WindowOutput]:
        q_len = len(self._tokenizer(question, add_special_tokens=False)["input_ids"])
        if q_len > MAX_QUESTION_TOKENS:
            raise ReaderError(f"Question exceeds {MAX_QUESTION_TOKENS} tokens ({q_len})")
        encoded = self._tokenizer(
            question, context,
            truncation="only_second",
            max_length=MAX_SEQUENCE_TOKENS,
            stride=WINDOW_STRIDE_TOKENS,
            padding=True,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )
        keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in encoded]
        starts, ends = [], []
        count = len(encoded["input_ids"])
        for first in range(0, count, self.batch_size):
            batch = {
                k: self._torch.tensor(encoded[k][first:first + self.batch_size], device=self._device)
                for k in keys
            }
            with self._torch.inference_mode():
                out = self._model(**batch)
            starts.extend(out.start_logits.detach().cpu().numpy())
            ends.extend(out.end_logits.detach().cpu().numpy())

        windows: list[WindowOutput] = []
        for idx in range(count):
            seq = encoded.sequence_ids(idx)
            offsets = [tuple(off) if s == 1 else None for off, s in zip(encoded["offset_mapping"][idx], seq)]
            cls_index = list(encoded["input_ids"][idx]).index(self._tokenizer.cls_token_id)
            windows.append(WindowOutput(starts[idx], ends[idx], offsets, cls_index))
        return windows

    def read(self, question: str, context: str) -> SpanPrediction:
        return select_span(context, self._windows(question, context))
