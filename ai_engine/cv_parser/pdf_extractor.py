"""Text extraction for PDFs that already contain embedded text.

CV files are untrusted input, so every PDF is checked against a file-size limit
and a page limit before any text is extracted. Error messages never include the
file name or the document content, because CV file names often contain the
candidate's name.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import os
from os import PathLike
from pathlib import Path

import pymupdf


DEFAULT_MAX_PDF_SIZE_MB = 10.0
DEFAULT_MAX_PDF_PAGES = 30
MAX_SIZE_ENV_VARIABLE = "CV_MAX_PDF_SIZE_MB"
MAX_PAGES_ENV_VARIABLE = "CV_MAX_PDF_PAGES"


class PDFValidationError(ValueError):
    """Base class for PDFs that are rejected before or during extraction."""


class PDFTooLargeError(PDFValidationError):
    """The PDF file is bigger than the configured size limit."""


class PDFTooManyPagesError(PDFValidationError):
    """The PDF has more pages than the configured limit."""


class EncryptedPDFError(PDFValidationError):
    """The PDF needs a password, so its text cannot be read."""


class CorruptedPDFError(PDFValidationError, pymupdf.FileDataError):
    """The file is damaged, empty, or is not really a PDF."""


@dataclass(frozen=True)
class PDFLimits:
    """Safety limits applied to every uploaded CV."""

    max_size_mb: float = DEFAULT_MAX_PDF_SIZE_MB
    max_pages: int = DEFAULT_MAX_PDF_PAGES

    def __post_init__(self) -> None:
        if self.max_size_mb <= 0:
            raise ValueError("max_size_mb must be greater than zero")
        if self.max_pages < 1:
            raise ValueError("max_pages must be at least 1")

    @property
    def max_size_bytes(self) -> int:
        return int(self.max_size_mb * 1024 * 1024)

    @classmethod
    def from_environment(cls) -> "PDFLimits":
        """Read limits from CV_MAX_PDF_SIZE_MB and CV_MAX_PDF_PAGES, if set."""
        try:
            size = float(os.environ.get(MAX_SIZE_ENV_VARIABLE, DEFAULT_MAX_PDF_SIZE_MB))
            pages = int(os.environ.get(MAX_PAGES_ENV_VARIABLE, DEFAULT_MAX_PDF_PAGES))
        except ValueError as error:
            raise ValueError(
                f"{MAX_SIZE_ENV_VARIABLE} must be a number and "
                f"{MAX_PAGES_ENV_VARIABLE} must be a whole number"
            ) from error
        return cls(max_size_mb=size, max_pages=pages)


@dataclass(frozen=True)
class PDFTextBlock:
    """A text block and its location in the source document."""

    page_number: int
    block_id: str
    text: str
    bbox: tuple[float, float, float, float]
    source: str = "digital"
    raw_text: str | None = None


def validate_pdf_path(
    pdf_path: str | PathLike[str], limits: PDFLimits | None = None
) -> Path:
    """Validate the path, extension and file size, then return the path."""
    limits = limits or PDFLimits.from_environment()
    path = Path(pdf_path)

    if path.suffix.lower() != ".pdf":
        raise PDFValidationError("Expected a PDF file (.pdf extension required)")
    if not path.is_file():
        raise FileNotFoundError("PDF file not found")

    size_bytes = path.stat().st_size
    if size_bytes > limits.max_size_bytes:
        raise PDFTooLargeError(
            f"PDF is {size_bytes / 1024 / 1024:.1f} MB; "
            f"the limit is {limits.max_size_mb:g} MB"
        )

    return path


@contextmanager
def open_pdf(
    pdf_path: str | PathLike[str], limits: PDFLimits | None = None
) -> Iterator[pymupdf.Document]:
    """Open a validated PDF, enforcing size, page, password and format checks."""
    limits = limits or PDFLimits.from_environment()
    path = validate_pdf_path(pdf_path, limits)

    try:
        document = pymupdf.open(path)
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise CorruptedPDFError("PDF is corrupted, empty, or unreadable") from error

    with document:
        if document.needs_pass:
            raise EncryptedPDFError(
                "PDF is password-protected; remove the password and upload it again"
            )
        if not document.is_pdf:
            raise CorruptedPDFError("File has a .pdf extension but is not a PDF document")
        if document.page_count > limits.max_pages:
            raise PDFTooManyPagesError(
                f"PDF has {document.page_count} pages; the limit is {limits.max_pages}"
            )
        yield document


def page_text_blocks(
    page: pymupdf.Page, page_number: int
) -> list[tuple[PDFTextBlock, dict]]:
    """Return every non-empty text block on a page with its span-level details.

    This is the ONLY place block ids are created. Both text extraction and the
    hidden-text security analysis call it, so an id always means the same block.
    Images are excluded before numbering (TEXTFLAGS_BLOCKS), so a photo can never
    shift the numbers of the text blocks after it. The ids are identical to those
    of ``page.get_text("blocks")``.
    """
    results: list[tuple[PDFTextBlock, dict]] = []
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_BLOCKS)["blocks"]
    for block_index, block in enumerate(blocks):
        if block.get("type") != 0:
            continue
        text = "\n".join(
            "".join(span["text"] for span in line["spans"]) for line in block["lines"]
        ).strip()
        if text:
            results.append(
                (
                    PDFTextBlock(
                        page_number=page_number,
                        block_id=f"p{page_number}-b{block_index}",
                        text=text,
                        bbox=tuple(float(value) for value in block["bbox"]),  # type: ignore[arg-type]
                    ),
                    block,
                )
            )
    return results


def extract_text_blocks(
    pdf_path: str | PathLike[str], limits: PDFLimits | None = None
) -> list[PDFTextBlock]:
    """Extract positioned text blocks from a digital PDF."""
    extracted_blocks: list[PDFTextBlock] = []

    with open_pdf(pdf_path, limits) as document:
        try:
            for page_index, page in enumerate(document):
                extracted_blocks.extend(
                    block for block, _ in page_text_blocks(page, page_index + 1)
                )
        except pymupdf.FileDataError as error:
            raise CorruptedPDFError("PDF content could not be read") from error

    return extracted_blocks


def extract_text_from_pdf(
    pdf_path: str | PathLike[str], limits: PDFLimits | None = None
) -> str:
    """Return embedded text from a PDF, preserving page order."""
    blocks = extract_text_blocks(pdf_path, limits)
    pages: dict[int, list[str]] = {}
    for block in blocks:
        pages.setdefault(block.page_number, []).append(block.text)

    return "\n\n".join("\n".join(pages[page]) for page in sorted(pages))
