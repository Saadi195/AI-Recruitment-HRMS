from pathlib import Path

import pymupdf
import pytest

from ai_engine.cv_parser.pdf_extractor import extract_text_from_pdf
from run_extraction import main


def create_pdf(path: Path, pages: list[str]) -> None:
    with pymupdf.open() as document:
        for text in pages:
            page = document.new_page()
            page.insert_text((72, 72), text)
        document.save(path)


def test_extracts_text_from_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "cv.pdf"
    create_pdf(pdf_path, ["Candidate profile"])

    assert extract_text_from_pdf(pdf_path) == "Candidate profile"


def test_preserves_page_order(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multi-page.pdf"
    create_pdf(pdf_path, ["First page", "Second page"])

    assert extract_text_from_pdf(pdf_path) == "First page\n\nSecond page"


def test_returns_empty_string_for_pdf_without_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "empty.pdf"
    create_pdf(pdf_path, [""])

    assert extract_text_from_pdf(pdf_path) == ""


def test_rejects_non_pdf_file(tmp_path: Path) -> None:
    text_path = tmp_path / "cv.txt"
    text_path.write_text("Candidate profile", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a PDF file"):
        extract_text_from_pdf(text_path)


def test_reports_missing_pdf(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        extract_text_from_pdf(tmp_path / "missing.pdf")


def test_reports_invalid_pdf_content(tmp_path: Path) -> None:
    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_text("not a real PDF", encoding="utf-8")

    with pytest.raises(pymupdf.FileDataError):
        extract_text_from_pdf(invalid_pdf)


def test_command_line_entry_point_prints_extracted_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = tmp_path / "cv.pdf"
    create_pdf(pdf_path, ["Command line output"])

    # Printing raw CV text is now an explicit opt-in (--show-text); see
    # test_command_line_default_prints_only_a_summary for the privacy-safe default.
    main([str(pdf_path), "--show-text"])

    assert capsys.readouterr().out == "Command line output\n"
