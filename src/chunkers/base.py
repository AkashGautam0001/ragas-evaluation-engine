"""
src/chunkers/base.py
────────────────────────────────────────────────────────────────
Every chunker implements this ABC.  Callers only depend on the
abstract interface — swap strategies without touching the rest
of the pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """
    Immutable value-object that flows through the whole pipeline.

    Fields
    ------
    text        : The actual chunk text sent for embedding
    metadata    : Arbitrary key/value bag (source, page, strategy, ...)
    chunk_index : Position in the document (0-based)
    token_count : Approximate token length (filled by chunker)
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_index: int = 0
    token_count: int = 0

    def __post_init__(self):
        if not self.text.strip():
            raise ValueError("Chunk text must not be empty.")


class BaseChunker(ABC):
    """
    Abstract base for all chunking strategies.

    Subclasses implement `chunk(text, **kwargs) -> list[Chunk]`.
    """

    name: str = "base"

    @abstractmethod
    def chunk(self, text: str, source: str = "unknown", **kwargs) -> list[Chunk]:
        """
        Split *text* into a list of Chunk objects.

        Parameters
        ----------
        text   : Full document text
        source : Where the text came from (filename, URL, …)
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


def resolve_chunk_sizes(
    chunk_size: int | None,
    chunk_overlap: int | None,
    default_size: int,
    default_overlap: int,
) -> tuple[int, int]:
    """
    Apply defaults and validate chunk size / overlap.

    Uses ``is None`` rather than ``or`` so an explicit ``chunk_overlap=0``
    is respected instead of silently replaced by the default.
    """
    size = default_size if chunk_size is None else chunk_size
    overlap = default_overlap if chunk_overlap is None else chunk_overlap

    if size <= 0:
        raise ValueError(f"chunk_size must be > 0 (got {size})")
    if overlap < 0:
        raise ValueError(f"chunk_overlap must be >= 0 (got {overlap})")
    if overlap >= size:
        raise ValueError(f"chunk_overlap must be < chunk_size (got {overlap} >= {size})")
    return size, overlap
