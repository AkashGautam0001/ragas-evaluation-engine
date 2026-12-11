"""
────────────────────────────────────────────────────────────────
Load raw text from PDF, TXT, Markdown, or DOCX files.

Design principle: this module ONLY extracts text.
Chunking is handled by the chunker layer.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Reads a file and returns its plain text content.

    Supported formats: .txt, .md, .pdf, .docx

    Usage
    -----
    loader = DocumentLoader()
    text = loader.load("my_report.pdf")
    """

    def load(self, path: str | Path) -> str:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Document not found: {p}")

        suffix = p.suffix.lower()

        if suffix in {".txt", ".md", ".rst"}:
            return self._load_text(p)
        elif suffix == ".pdf":
            return self._load_pdf(p)
        elif suffix == ".docx":
            return self._load_docx(p)
        else:
            raise ValueError(f"Unsupported format: {suffix!r}. Use txt, md, pdf, or docx.")

    # ── format handlers ───────────────────────────────────────

    @staticmethod
    def _load_text(p: Path) -> str:
        return p.read_text(encoding="utf-8", errors="replace")

    @staticmethod
    def _load_pdf(p: Path) -> str:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("Install pypdf: pip install -r requirements.txt") from exc

        reader = PdfReader(str(p))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {i+1}]\n{text}")

        full = "\n\n".join(pages)
        logger.info("Loaded PDF %r — %d pages, %d chars", p.name, len(reader.pages), len(full))
        return full

    @staticmethod
    def _load_docx(p: Path) -> str:
        try:
            from docx import Document
        except ImportError as exc:
            raise ImportError("Install python-docx: pip install -r requirements.txt") from exc

        doc = Document(str(p))
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        full = "\n\n".join(paragraphs)
        logger.info("Loaded DOCX %r — %d paragraphs, %d chars", p.name, len(paragraphs), len(full))
        return full
