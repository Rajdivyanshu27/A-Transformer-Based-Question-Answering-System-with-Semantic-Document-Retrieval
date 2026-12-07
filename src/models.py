"""Core dataclasses shared across extraction, chunking, retrieval, and QA."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Segment:
    """One extracted page (PDF) or section block (DOCX/TXT)."""

    text: str
    page: int | None = None
    section: str | None = None
    original_text: str | None = None


@dataclass
class Document:
    """Extracted document ready for preprocessing and chunking."""

    name: str
    file_type: str
    segments: list[Segment]


@dataclass
class Passage:
    """One chunked passage with full source provenance."""

    passage_id: str
    document_name: str
    text: str
    word_count: int
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    chunk_index: int = 0
    original_text: str | None = None

    @property
    def page_label(self) -> str:
        if self.page_start is None:
            return "n/a"
        if self.page_end is None or self.page_end == self.page_start:
            return str(self.page_start)
        return f"{self.page_start}-{self.page_end}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Passage":
        return cls(**data)
