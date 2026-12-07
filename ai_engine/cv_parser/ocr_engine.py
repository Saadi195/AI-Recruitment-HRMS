"""Selective Tesseract OCR with PDF-space evidence coordinates."""

from collections import defaultdict
from collections.abc import Collection
import math
import os
from os import PathLike
from pathlib import Path
import shutil

import pymupdf
import pytesseract
from PIL import Image
from pytesseract import Output

from ai_engine.cv_parser.pdf_extractor import PDFLimits, PDFTextBlock, open_pdf


class OCRProcessingError(RuntimeError):
    """Raised when OCR cannot process a required page."""


# A page this large would need gigabytes of memory at 300 DPI, so DPI is lowered.
MAX_OCR_PIXELS = 40_000_000
MINIMUM_OCR_DPI = 36


def configure_tesseract() -> None:
    """Find Tesseract: TESSERACT_CMD, then PATH, then the standard Windows folder."""
    configured = os.environ.get("TESSERACT_CMD")
    if configured and Path(configured).is_file():
        pytesseract.pytesseract.tesseract_cmd = configured
        return

    current = pytesseract.pytesseract.tesseract_cmd
    if Path(current).is_file() or shutil.which(current):
        return

    standard_path = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if standard_path.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(standard_path)


def safe_ocr_dpi(page: pymupdf.Page, requested_dpi: int) -> int:
    """Lower the DPI for oversized pages so the page image stays a safe size."""
    width_inches = page.rect.width / 72
    height_inches = page.rect.height / 72
    pixels_at_requested_dpi = width_inches * height_inches * requested_dpi**2
    if pixels_at_requested_dpi <= MAX_OCR_PIXELS:
        return requested_dpi
    capped_dpi = int(math.sqrt(MAX_OCR_PIXELS / (width_inches * height_inches)))
    return max(MINIMUM_OCR_DPI, capped_dpi)


def page_requires_ocr(page: pymupdf.Page, minimum_text_characters: int = 20) -> bool:
    """Return true when a page has too little embedded text to be useful."""
    return len(page.get_text().strip()) < minimum_text_characters


def _ocr_page(
    page: pymupdf.Page,
    page_number: int,
    dpi: int,
    timeout: int,
    minimum_confidence: float,
) -> list[PDFTextBlock]:
    pixmap = page.get_pixmap(dpi=safe_ocr_dpi(page, dpi), alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    try:
        data = pytesseract.image_to_data(
            image,
            output_type=Output.DICT,
            timeout=timeout,
            config="--psm 6",
        )
    except RuntimeError as error:
        # pytesseract reports a timeout as a plain RuntimeError.
        raise OCRProcessingError("Tesseract OCR timed out on a page") from error
    scale_x = page.rect.width / pixmap.width
    scale_y = page.rect.height / pixmap.height
    lines: dict[tuple[int, int, int], list[int]] = defaultdict(list)

    for index, text in enumerate(data["text"]):
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            confidence = -1
        if text.strip() and confidence >= minimum_confidence:
            key = (
                int(data["block_num"][index]),
                int(data["par_num"][index]),
                int(data["line_num"][index]),
            )
            lines[key].append(index)

    blocks: list[PDFTextBlock] = []
    for block_index, indexes in enumerate(lines.values()):
        left = min(int(data["left"][index]) for index in indexes)
        top = min(int(data["top"][index]) for index in indexes)
        right = max(
            int(data["left"][index]) + int(data["width"][index]) for index in indexes
        )
        bottom = max(
            int(data["top"][index]) + int(data["height"][index]) for index in indexes
        )
        blocks.append(
            PDFTextBlock(
                page_number=page_number,
                block_id=f"p{page_number}-ocr-{block_index}",
                text=" ".join(str(data["text"][index]).strip() for index in indexes),
                bbox=_unrotated_bbox(
                    page,
                    pymupdf.Rect(
                        page.rect.x0 + left * scale_x,
                        page.rect.y0 + top * scale_y,
                        page.rect.x0 + right * scale_x,
                        page.rect.y0 + bottom * scale_y,
                    ),
                ),
                source="ocr",
            )
        )
    return blocks


def _unrotated_bbox(
    page: pymupdf.Page, display_rect: pymupdf.Rect
) -> tuple[float, float, float, float]:
    """Convert a box measured on the rendered (rotated) page into the unrotated page
    coordinates that PyMuPDF uses for embedded text, so OCR and digital evidence share
    one coordinate system even on rotated pages."""
    rect = (display_rect * page.derotation_matrix).normalize()
    return (rect.x0, rect.y0, rect.x1, rect.y1)


def extract_ocr_blocks(
    pdf_path: str | PathLike[str],
    *,
    dpi: int = 300,
    timeout: int = 30,
    minimum_text_characters: int = 20,
    minimum_confidence: float = 0,
    limits: PDFLimits | None = None,
    force_pages: Collection[int] = (),
) -> list[PDFTextBlock]:
    """OCR pages without sufficient embedded text, plus any page in ``force_pages``.

    ``force_pages`` is used for searchable scans: their embedded text layer is not
    trusted, so the trusted text is regenerated from what is actually visible.
    """
    configure_tesseract()
    ocr_blocks: list[PDFTextBlock] = []

    # Opening happens outside the Tesseract error handling so that a damaged,
    # encrypted or oversized PDF keeps its own accurate error message.
    with open_pdf(pdf_path, limits) as document:
        try:
            for page_index, page in enumerate(document):
                if page_index + 1 in force_pages or page_requires_ocr(
                    page, minimum_text_characters
                ):
                    ocr_blocks.extend(
                        _ocr_page(
                            page,
                            page_index + 1,
                            dpi,
                            timeout,
                            minimum_confidence,
                        )
                    )
        except pytesseract.TesseractNotFoundError as error:
            raise OCRProcessingError("Tesseract OCR is not installed or configured") from error
        except pytesseract.TesseractError as error:
            raise OCRProcessingError("Tesseract OCR failed on a page") from error

    return ocr_blocks
