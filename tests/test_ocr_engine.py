from io import BytesIO
from pathlib import Path
import zlib

import pymupdf
import pytest
import pytesseract
from PIL import Image, ImageDraw, ImageFont

from ai_engine.cv_parser.ocr_engine import OCRProcessingError, extract_ocr_blocks


def create_scanned_pdf(path: Path) -> None:
    image = Image.new("RGB", (600, 300), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 36)
    draw.text((20, 30), "PYTHON DEVELOPER", fill="black", font=font)
    draw.text((20, 100), "SKILLS", fill="black", font=font)
    draw.text((20, 170), "Python C++", fill="black", font=font)
    image_stream = zlib.compress(image.tobytes())
    content_stream = b"q 300 0 0 150 0 0 cm /Im0 Do Q"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 150] "
            b"/Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>"
        ),
        b"<< /Length " + str(len(content_stream)).encode() + b" >>\nstream\n"
        + content_stream
        + b"\nendstream",
        (
            b"<< /Type /XObject /Subtype /Image /Width 600 /Height 300 "
            b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length "
            + str(len(image_stream)).encode()
            + b" >>\nstream\n"
            + image_stream
            + b"\nendstream"
        ),
    ]
    pdf = BytesIO(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, object_data in enumerate(objects, start=1):
        offsets.append(pdf.tell())
        pdf.write(f"{number} 0 obj\n".encode() + object_data + b"\nendobj\n")
    xref = pdf.tell()
    pdf.write(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.write(f"{offset:010d} 00000 n \n".encode())
    pdf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(pdf.getvalue())


def fake_ocr_data() -> dict[str, list[object]]:
    return {
        "text": ["Python", "Developer"],
        "conf": ["95", "90"],
        "left": [10, 70],
        "top": [20, 20],
        "width": [50, 80],
        "height": [15, 15],
        "block_num": [1, 1],
        "par_num": [1, 1],
        "line_num": [1, 1],
    }


def test_scanned_pdf_uses_ocr_and_preserves_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "scan.pdf"
    create_scanned_pdf(pdf_path)
    monkeypatch.setattr(pytesseract, "image_to_data", lambda *args, **kwargs: fake_ocr_data())

    blocks = extract_ocr_blocks(pdf_path, dpi=100)

    assert blocks[0].text == "Python Developer"
    assert blocks[0].source == "ocr"
    assert blocks[0].page_number == 1
    assert blocks[0].bbox[0] >= 0
    assert blocks[0].bbox[2] <= 300


def test_digital_pdf_skips_unnecessary_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "digital.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "This digital page has enough embedded text.")
        document.save(pdf_path)
    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda *args, **kwargs: pytest.fail("OCR should not run for a digital page"),
    )

    assert extract_ocr_blocks(pdf_path) == []


def test_ocr_timeout_becomes_meaningful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "scan.pdf"
    create_scanned_pdf(pdf_path)

    def timeout(*args: object, **kwargs: object) -> object:
        raise RuntimeError("timeout")

    monkeypatch.setattr(pytesseract, "image_to_data", timeout)

    with pytest.raises(OCRProcessingError, match="timed out"):
        extract_ocr_blocks(pdf_path)


def test_real_tesseract_reads_image_only_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "real-scan.pdf"
    create_scanned_pdf(pdf_path)

    try:
        blocks = extract_ocr_blocks(pdf_path, dpi=150)
    except OCRProcessingError as error:
        pytest.skip(str(error))

    assert any("Python" in block.text for block in blocks)
    assert all(block.source == "ocr" and block.page_number == 1 for block in blocks)
