"""BM25, TF-IDF, and Sentence-BERT + FAISS passage retrieval (Milestone 2 Step 3)."""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .chunking import chunk_document
from .config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS, EMBEDDING_MODEL_NAME, TOP_K
from .extraction import SUPPORTED_EXTENSIONS, ExtractionError, extract_document
from .models import Passage
from .preprocessing import preprocess_document

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
PRIMARY_METHODS = ("bm25", "sbert")
ALL_METHODS = ("bm25", "sbert", "tfidf")
_INDEX_FILES = ("passages.jsonl", "dense.faiss", "windows.json")


class RetrievalError(Exception):
    """Raised when retrieval or index loading fails."""


@dataclass
class RetrievalResult:
    passage: Passage
    score: float
    rank: int


def tokenize(text: str) -> list[str]:
    """Lower-case word/number tokeniser shared by BM25 and TF-IDF."""
    return _TOKEN.findall(unicodedata.normalize("NFC", text).casefold())


class Retriever(ABC):
    name: str

    def __init__(self, passages: list[Passage]):
        if not passages:
            raise RetrievalError("Cannot index an empty list of passages")
        if len({p.passage_id for p in passages}) != len(passages):
            raise RetrievalError("Passage IDs must be unique")
        self.passages = list(passages)

    def search(self, query: str, k: int = TOP_K) -> list[RetrievalResult]:
        if k <= 0:
            raise ValueError("k must be positive")
        if not query or not query.strip():
            return []
        return [
            RetrievalResult(self.passages[idx], float(score), rank)
            for rank, (idx, score) in enumerate(self._rank(query.strip(), k), start=1)
        ]

    @abstractmethod
    def _rank(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return up to k (passage_index, score) pairs sorted best first."""


class BM25Retriever(Retriever):
    """Primary lexical baseline using rank_bm25."""

    name = "bm25"

    def __init__(self, passages: list[Passage]):
        super().__init__(passages)
        from rank_bm25 import BM25Okapi

        corpus = [tokenize(p.text) for p in self.passages]
        if not any(corpus):
            raise RetrievalError("Passages contain no indexable tokens for BM25")
        self._vocabularies = [set(tokens) for tokens in corpus]
        self._bm25 = BM25Okapi(corpus)

    def _rank(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = tokenize(query)
        if not terms:
            return []
        scores = self._bm25.get_scores(terms)
        matches = [i for i, words in enumerate(self._vocabularies) if words.intersection(terms)]
        matches.sort(key=lambda i: (-scores[i], i))
        return [(i, scores[i]) for i in matches[:k]]


class TfidfRetriever(Retriever):
    """Optional secondary lexical baseline using scikit-learn TF-IDF cosine similarity."""

    name = "tfidf"

    def __init__(self, passages: list[Passage]):
        super().__init__(passages)
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        try:
            self._matrix = self._vectorizer.fit_transform([p.text for p in self.passages])
        except ValueError as exc:
            raise RetrievalError("Passages contain no indexable tokens for TF-IDF") from exc
        if self._matrix.shape[1] == 0:
            raise RetrievalError("Passages contain no indexable tokens for TF-IDF")

    def _rank(self, query: str, k: int) -> list[tuple[int, float]]:
        if not tokenize(query):
            return []
        q_vec = self._vectorizer.transform([query])
        if q_vec.nnz == 0:
            return []
        scores = (self._matrix @ q_vec.T).toarray().ravel()
        matches = [(i, float(scores[i])) for i in range(len(self.passages)) if scores[i] > 0.0]
        matches.sort(key=lambda item: (-item[1], item[0]))
        return matches[:k]


class Encoder(Protocol):
    model_name: str
    max_tokens: int

    def count_tokens(self, text: str) -> int: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceBertEncoder:
    """Sentence-BERT encoder returning L2-normalised vectors (CPU or CUDA)."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME, batch_size: int = 32, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = SentenceTransformer(model_name, device=target_device)
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_tokens = int(self._model.max_seq_length)

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )


def split_into_windows(
    text: str, count_tokens: Callable[[str], int], max_tokens: int, overlap: int = 20,
) -> list[str]:
    """Split long passages into token-bounded overlapping windows for dense embedding."""
    if count_tokens(text) <= max_tokens:
        return [text]
    words = text.split()
    windows: list[str] = []
    start = 0
    while start < len(words):
        low, high = start + 1, len(words)
        while low < high:
            mid = (low + high + 1) // 2
            if count_tokens(" ".join(words[start:mid])) <= max_tokens:
                low = mid
            else:
                high = mid - 1
        windows.append(" ".join(words[start:low]))
        if low >= len(words):
            break
        start = low - min(overlap, (low - start) // 2)
    return windows


def _normalise(vectors: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.ascontiguousarray(arr / np.maximum(norms, 1e-12), dtype=np.float32)


class DenseRetriever(Retriever):
    """Semantic retriever storing L2-normalised Sentence-BERT vectors in FAISS."""

    name = "sbert"

    def __init__(self, passages: list[Passage], encoder: Encoder, *, _prebuilt=None):
        super().__init__(passages)
        self.encoder = encoder
        if _prebuilt is not None:
            self.index, self.window_owners = _prebuilt
        else:
            self.index, self.window_owners = self._build()
        self._max_windows = int(np.bincount(self.window_owners).max())

    def _build(self):
        import faiss

        windows: list[str] = []
        owners: list[int] = []
        for idx, passage in enumerate(self.passages):
            parts = split_into_windows(passage.text, self.encoder.count_tokens, self.encoder.max_tokens)
            windows.extend(parts)
            owners.extend([idx] * len(parts))
        vectors = _normalise(self.encoder.encode(windows))
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return index, owners

    @classmethod
    def from_prebuilt(cls, passages: list[Passage], encoder: Encoder, index, owners: list[int]) -> "DenseRetriever":
        if index.ntotal != len(owners) or set(owners) != set(range(len(passages))):
            raise RetrievalError("Saved FAISS index does not match passages")
        return cls(passages, encoder, _prebuilt=(index, list(owners)))

    def _rank(self, query: str, k: int) -> list[tuple[int, float]]:
        q_vec = _normalise(self.encoder.encode([query]))
        wanted = min(k * self._max_windows, self.index.ntotal)
        scores, positions = self.index.search(q_vec, wanted)
        best: dict[int, float] = {}
        for score, pos in zip(scores[0], positions[0]):
            if pos >= 0:
                owner = self.window_owners[int(pos)]
                best[owner] = max(float(score), best.get(owner, float("-inf")))
        return sorted(best.items(), key=lambda item: (-item[1], item[0]))[:k]


def find_documents(paths: list[str | Path]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            found.extend(sorted(c for c in p.rglob("*") if c.is_file() and c.suffix.lower() in SUPPORTED_EXTENSIONS))
        else:
            found.append(p)
    return found


def process_paths(
    paths: list[str | Path],
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> tuple[list[Passage], dict[str, str]]:
    """Extract, clean, and chunk all supported documents under paths."""
    passages: list[Passage] = []
    errors: dict[str, str] = {}
    seen_names: set[str] = set()
    for path in find_documents(paths):
        if path.name.lower() in seen_names:
            errors[str(path)] = f"Skipped duplicate filename '{path.name}'"
            continue
        try:
            doc = preprocess_document(extract_document(path))
            passages.extend(chunk_document(doc, chunk_size, overlap))
            seen_names.add(path.name.lower())
        except ExtractionError as exc:
            errors[str(path)] = str(exc)
    return passages, errors


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class RetrievalIndex:
    """Shared BM25, TF-IDF, and FAISS Sentence-BERT index over one passage list."""

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, manifest: dict):
        self.bm25 = bm25
        self.dense = dense
        self.manifest = manifest
        self._tfidf: TfidfRetriever | None = None

    @property
    def passages(self) -> list[Passage]:
        return self.bm25.passages

    @property
    def tfidf(self) -> TfidfRetriever:
        if self._tfidf is None:
            self._tfidf = TfidfRetriever(self.passages)
        return self._tfidf

    def retriever(self, method: str) -> Retriever:
        if method not in ALL_METHODS:
            raise ValueError(f"method must be one of {ALL_METHODS}")
        if method == "bm25":
            return self.bm25
        if method == "tfidf":
            return self.tfidf
        return self.dense

    @classmethod
    def build(cls, passages: list[Passage], encoder: Encoder) -> "RetrievalIndex":
        t0 = time.perf_counter()
        bm25 = BM25Retriever(passages)
        bm25_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        dense = DenseRetriever(passages, encoder)
        dense_s = time.perf_counter() - t0
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embedding_model": encoder.model_name,
            "embedding_max_tokens": encoder.max_tokens,
            "document_count": len({p.document_name for p in passages}),
            "passage_count": len(passages),
            "vector_count": len(dense.window_owners),
            "indexing_seconds": {"bm25": round(bm25_s, 4), "sbert": round(dense_s, 4)},
            "chunking": None,
            "sources": None,
        }
        return cls(bm25, dense, manifest)

    @classmethod
    def from_documents(
        cls,
        paths: list[str | Path],
        encoder: Encoder,
        chunk_size: int = CHUNK_SIZE_WORDS,
        overlap: int = CHUNK_OVERLAP_WORDS,
    ) -> tuple["RetrievalIndex", dict[str, str]]:
        passages, errors = process_paths(paths, chunk_size, overlap)
        if not passages:
            raise RetrievalError("No passages were extracted from the provided documents")
        index = cls.build(passages, encoder)
        index.manifest["chunking"] = {"chunk_size": chunk_size, "overlap": overlap}
        index.manifest["sources"] = sorted({p.document_name for p in passages})
        return index, errors

    def save(self, directory: str | Path) -> None:
        import faiss

        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "passages.jsonl").write_text(
            "\n".join(json.dumps(p.to_dict()) for p in self.passages) + "\n", encoding="utf-8")
        (out / "dense.faiss").write_bytes(faiss.serialize_index(self.dense.index).tobytes())
        (out / "windows.json").write_text(json.dumps(self.dense.window_owners), encoding="utf-8")
        self.manifest["files"] = {name: _sha256_bytes((out / name).read_bytes()) for name in _INDEX_FILES}
        (out / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, encoder: Encoder) -> "RetrievalIndex":
        import faiss

        root = Path(directory)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise RetrievalError(f"No index found at '{root}'. Build it first.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["embedding_model"] != encoder.model_name
                or manifest["embedding_max_tokens"] != encoder.max_tokens):
            raise RetrievalError("Index embedding model differs from active encoder. Rebuild the index.")
        for name in _INDEX_FILES:
            p = root / name
            if not p.is_file() or _sha256_bytes(p.read_bytes()) != manifest["files"][name]:
                raise RetrievalError(f"Index file '{name}' is missing or corrupted.")
        passages = [
            Passage.from_dict(json.loads(line))
            for line in (root / "passages.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        faiss_bytes = np.frombuffer((root / "dense.faiss").read_bytes(), dtype=np.uint8).copy()
        faiss_index = faiss.deserialize_index(faiss_bytes)
        owners = json.loads((root / "windows.json").read_text(encoding="utf-8"))
        dense = DenseRetriever.from_prebuilt(passages, encoder, faiss_index, owners)
        return cls(BM25Retriever(passages), dense, manifest)
