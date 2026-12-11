"""Tests for DocumentLoader (TXT / MD / DOCX / PDF)."""

import pytest

from src.retrieval.document_loader import DocumentLoader


@pytest.fixture
def loader():
    return DocumentLoader()


@pytest.mark.parametrize("suffix", [".txt", ".md", ".rst", ".TXT"])
def test_text_formats(loader, tmp_path, suffix):
    path = tmp_path / f"doc{suffix}"
    path.write_text("Héllo\n\nwörld", encoding="utf-8")
    assert loader.load(path) == "Héllo\n\nwörld"


def test_invalid_utf8_does_not_crash(loader, tmp_path):
    path = tmp_path / "bad.txt"
    path.write_bytes(b"ok \xff\xfe bytes")
    assert loader.load(path).startswith("ok ")


def test_docx(loader, tmp_path):
    from docx import Document

    doc = Document()
    doc.add_paragraph("First paragraph.")
    doc.add_paragraph("")
    doc.add_paragraph("Second paragraph.")
    path = tmp_path / "doc.docx"
    doc.save(path)
    assert loader.load(path) == "First paragraph.\n\nSecond paragraph."


def test_pdf_without_text_returns_empty(loader, tmp_path):
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    path = tmp_path / "blank.pdf"
    with open(path, "wb") as fh:
        writer.write(fh)
    assert loader.load(path) == ""


def test_missing_file(loader, tmp_path):
    with pytest.raises(FileNotFoundError):
        loader.load(tmp_path / "nope.txt")


def test_unsupported_format(loader, tmp_path):
    path = tmp_path / "data.xlsx"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unsupported format"):
        loader.load(path)
