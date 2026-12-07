"""Regression tests for PDF size/page limits and corrupted or encrypted PDFs."""

from pathlib import Path

import pymupdf
import pytest
import spacy

import run_cv_pipeline
import run_extraction
from ai_engine.cv_parser.ocr_engine import OCRProcessingError, extract_ocr_blocks
from ai_engine.cv_parser.pdf_extractor import (
    CorruptedPDFError,
    EncryptedPDFError,
    PDFLimits,
    PDFTooLargeError,
    PDFTooManyPagesError,
    PDFValidationError,
    extract_text_blocks,
    extract_text_from_pdf,
)
from ai_engine.cv_parser.pipeline import process_cv


def create_pdf(path: Path, pages: list[str]) -> Path:
    with pymupdf.open() as document:
        for text in pages:
            document.new_page().insert_text((72, 72), text)
        document.save(path)
    return path


def create_encrypted_pdf(path: Path) -> Path:
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Confidential candidate text")
        document.save(
            path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-password",
            user_pw="user-password",
        )
    return path


# ---- size limit ---------------------------------------------------------------------
def test_default_limits_are_10_mb_and_30_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CV_MAX_PDF_SIZE_MB", raising=False)
    monkeypatch.delenv("CV_MAX_PDF_PAGES", raising=False)

    limits = PDFLimits.from_environment()

    assert limits.max_size_bytes == 10 * 1024 * 1024
    assert limits.max_pages == 30


def test_file_over_10_mb_is_rejected_before_it_is_parsed(tmp_path: Path) -> None:
    oversized = tmp_path / "huge.pdf"
    oversized.write_bytes(b"%PDF-1.4\n" + b"0" * (10 * 1024 * 1024 + 1))

    with pytest.raises(PDFTooLargeError, match="limit is 10 MB"):
        extract_text_blocks(oversized)


def test_configurable_size_limit_accepts_and_rejects(tmp_path: Path) -> None:
    pdf_path = create_pdf(tmp_path / "cv.pdf", ["Small CV"])
    size_mb = pdf_path.stat().st_size / 1024 / 1024

    assert extract_text_from_pdf(pdf_path, PDFLimits(max_size_mb=size_mb * 2)) == "Small CV"
    with pytest.raises(PDFTooLargeError):
        extract_text_from_pdf(pdf_path, PDFLimits(max_size_mb=size_mb / 2))


def test_size_limit_can_be_set_with_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = create_pdf(tmp_path / "cv.pdf", ["Small CV"])
    monkeypatch.setenv("CV_MAX_PDF_SIZE_MB", "0.0001")

    with pytest.raises(PDFTooLargeError):
        extract_text_from_pdf(pdf_path)


def test_invalid_limit_settings_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        PDFLimits(max_size_mb=0)
    with pytest.raises(ValueError):
        PDFLimits(max_pages=0)
    monkeypatch.setenv("CV_MAX_PDF_PAGES", "many")
    with pytest.raises(ValueError, match="CV_MAX_PDF_PAGES"):
        PDFLimits.from_environment()


# ---- page limit ---------------------------------------------------------------------
def test_pdf_over_default_30_page_limit_is_rejected(tmp_path: Path) -> None:
    pdf_path = create_pdf(tmp_path / "long.pdf", [f"Page {i}" for i in range(31)])

    with pytest.raises(PDFTooManyPagesError, match="31 pages; the limit is 30"):
        extract_text_blocks(pdf_path)


def test_pdf_with_exactly_30_pages_is_accepted(tmp_path: Path) -> None:
    pdf_path = create_pdf(tmp_path / "thirty.pdf", [f"Page {i}" for i in range(30)])

    assert len(extract_text_blocks(pdf_path)) == 30


def test_configurable_page_limit(tmp_path: Path) -> None:
    pdf_path = create_pdf(tmp_path / "three.pdf", ["a", "b", "c"])

    assert len(extract_text_blocks(pdf_path, PDFLimits(max_pages=3))) == 3
    with pytest.raises(PDFTooManyPagesError):
        extract_text_blocks(pdf_path, PDFLimits(max_pages=2))


def test_limits_are_enforced_by_the_full_pipeline_and_the_ocr_engine(tmp_path: Path) -> None:
    pdf_path = create_pdf(tmp_path / "two.pdf", ["First page text", "Second page text"])
    strict = PDFLimits(max_pages=1)

    with pytest.raises(PDFTooManyPagesError):
        process_cv(pdf_path, language_model=spacy.blank("en"), limits=strict)
    with pytest.raises(PDFTooManyPagesError):
        extract_ocr_blocks(pdf_path, limits=strict)


# ---- encrypted and corrupted PDFs ---------------------------------------------------
def test_password_protected_pdf_gets_a_clear_error(tmp_path: Path) -> None:
    pdf_path = create_encrypted_pdf(tmp_path / "locked.pdf")

    with pytest.raises(EncryptedPDFError, match="password-protected"):
        extract_text_blocks(pdf_path)
    with pytest.raises(EncryptedPDFError):
        extract_ocr_blocks(pdf_path)


def test_corrupted_pdf_is_reported_and_stays_compatible_with_filedataerror(
    tmp_path: Path,
) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\nthis is not a real pdf body")

    with pytest.raises(CorruptedPDFError):
        extract_text_blocks(broken)
    with pytest.raises(pymupdf.FileDataError):
        extract_text_blocks(broken)


def test_empty_file_and_image_renamed_to_pdf_are_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    image_pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    image_pixmap.set_rect(image_pixmap.irect, (255, 0, 0))
    fake = tmp_path / "picture.pdf"
    fake.write_bytes(image_pixmap.tobytes("png"))

    with pytest.raises(CorruptedPDFError):
        extract_text_blocks(empty)
    with pytest.raises(CorruptedPDFError):
        extract_text_blocks(fake)


def test_truncated_pdf_never_crashes_with_an_unexpected_error(tmp_path: Path) -> None:
    good = create_pdf(tmp_path / "good.pdf", ["Some candidate text " * 20])
    truncated = tmp_path / "truncated.pdf"
    truncated.write_bytes(good.read_bytes()[: good.stat().st_size // 2])

    try:
        extract_text_blocks(truncated)
    except PDFValidationError:
        pass  # A clear, handled error is acceptable. PyMuPDF may also repair the file.


def test_corrupted_pdf_in_ocr_is_not_reported_as_a_timeout(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\ngarbage")

    with pytest.raises(CorruptedPDFError) as error_info:
        extract_ocr_blocks(broken)

    assert not isinstance(error_info.value, OCRProcessingError)
    assert "timed out" not in str(error_info.value)


@pytest.mark.parametrize("kind", ["too_large", "too_many_pages", "encrypted", "corrupted", "missing"])
def test_error_messages_never_contain_the_file_name(tmp_path: Path, kind: str) -> None:
    name = "Jane_Q_Candidate_CV.pdf"
    path = tmp_path / name
    limits = PDFLimits()
    if kind == "too_large":
        path.write_bytes(b"%PDF-1.4\n" + b"0" * 2048)
        limits = PDFLimits(max_size_mb=0.001)
    elif kind == "too_many_pages":
        create_pdf(path, ["a", "b"])
        limits = PDFLimits(max_pages=1)
    elif kind == "encrypted":
        create_encrypted_pdf(path)
    elif kind == "corrupted":
        path.write_bytes(b"not a pdf")

    with pytest.raises((OSError, ValueError, RuntimeError)) as error_info:
        extract_text_blocks(path, limits)

    assert "Jane" not in str(error_info.value)
    assert "Candidate" not in str(error_info.value)


# ---- command-line tools keep personal data out of the terminal -----------------------
def test_pipeline_cli_reports_limit_errors_without_traceback_or_file_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = create_pdf(tmp_path / "Jane_Candidate.pdf", ["a", "b", "c"])

    exit_code = run_cv_pipeline.main([str(pdf_path), "--max-pages", "2"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "3 pages; the limit is 2" in captured.err
    assert "Jane" not in captured.err + captured.out
    assert "Traceback" not in captured.err


def test_pipeline_cli_never_prints_cv_content(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = tmp_path / "cv.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text(
            (72, 72), "ZANE UNIQUEPERSON zane.unique@example.org +1 555 010 0142 Python"
        )
        document.save(pdf_path)
    output_path = tmp_path / "profile.json"

    exit_code = run_cv_pipeline.main([str(pdf_path), "--output", str(output_path)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert output_path.is_file()
    everything_printed = captured.out + captured.err
    for secret in ("UNIQUEPERSON", "zane.unique", "010 0142"):
        assert secret not in everything_printed
    assert "Security flags:" in captured.out


def test_command_line_default_prints_only_a_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = create_pdf(tmp_path / "Jane_Candidate.pdf", ["Private candidate sentence"])

    run_extraction.main([str(pdf_path)])

    captured = capsys.readouterr()
    assert "Private" not in captured.out + captured.err
    assert "Jane" not in captured.out + captured.err
    assert "text blocks: 1" in captured.out


def test_show_text_is_an_explicit_opt_in_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = create_pdf(tmp_path / "cv.pdf", ["Private candidate sentence"])

    run_extraction.main([str(pdf_path), "--show-text"])

    captured = capsys.readouterr()
    assert "Private candidate sentence" in captured.out
    assert "WARNING" in captured.err and "Private" not in captured.err


def test_pipeline_cli_rejects_a_zero_limit_instead_of_ignoring_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = create_pdf(tmp_path / "cv.pdf", ["Candidate"])

    exit_code = run_cv_pipeline.main([str(pdf_path), "--max-pages", "0"])

    assert exit_code == 1
    assert "max_pages must be at least 1" in capsys.readouterr().err
