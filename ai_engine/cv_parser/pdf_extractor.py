"""Text extraction for PDFs that already contain embedded text."""

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class PDFTextBlock:
    """A text block and its location in the source document."""

    page_number: int
    block_id: str
    text: str
    bbox: tuple[float, float, float, float]
    source: str = "digital"
    raw_text: str | None = None


def validate_pdf_path(pdf_path: str | PathLike[str]) -> Path:
    """Validate and return a PDF path."""
    path = Path(pdf_path)

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    return path


def extract_text_blocks(pdf_path: str | PathLike[str]) -> list[PDFTextBlock]:
    """Extract positioned text blocks from a digital PDF."""
    path = validate_pdf_path(pdf_path)
    extracted_blocks: list[PDFTextBlock] = []

    with pymupdf.open(path) as document:
        for page_index, page in enumerate(document):
            for block_index, block in enumerate(page.get_text("blocks")):
                text = str(block[4]).strip()
                if text and block[6] == 0:
                    extracted_blocks.append(
                        PDFTextBlock(
                            page_number=page_index + 1,
                            block_id=f"p{page_index + 1}-b{block_index}",
                            text=text,
                            bbox=tuple(float(value) for value in block[:4]),
                        )
                    )

    return extracted_blocks


def extract_text_from_pdf(pdf_path: str | PathLike[str]) -> str:
    """Return embedded text from a PDF, preserving page order."""
    blocks = extract_text_blocks(pdf_path)
    pages: dict[int, list[str]] = {}
    for block in blocks:
        pages.setdefault(block.page_number, []).append(block.text)

    return "\n\n".join("\n".join(pages[page]) for page in sorted(pages))
