"""Command-line inference for a resume category model.

For a PDF, the text is taken from the secure CV pipeline (``process_cv``) and only its
trusted ``cleaned_text`` is classified. Text hidden in the PDF (white or covered text,
invisible scan layers) is quarantined by the pipeline and cannot change the prediction.
Error messages never contain the CV's file name or text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_engine.cv_parser.ocr_engine import OCRProcessingError
from ai_engine.cv_parser.pdf_extractor import PDFValidationError
from ai_engine.cv_parser.pipeline import process_cv
from ai_engine.screening.classifier import ResumeClassifier


def trusted_pdf_text(pdf_path: Path) -> str:
    """Return only the trusted text of a CV PDF (hidden or uncertain text excluded)."""
    return process_cv(pdf_path).cleaned_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", type=Path)
    source.add_argument("--pdf", type=Path, help="CV PDF (digital or scanned); only trusted text is classified")
    parser.add_argument("--model", type=Path, default=Path("models/best_model.joblib"))
    args = parser.parse_args()
    try:
        if args.file:
            text = args.file.read_text(encoding="utf-8")
        elif args.pdf:
            text = trusted_pdf_text(args.pdf)
        else:
            text = args.text
    except (PDFValidationError, OCRProcessingError) as error:
        # These messages are written without file names or CV content.
        parser.error(f"could not read the CV: {error}")
    except (OSError, UnicodeDecodeError):
        parser.error("could not read the input file")
    except Exception as error:
        # Other errors could quote CV text, so only the error type is shown.
        parser.error(f"could not read the CV: unexpected {type(error).__name__}")
    try:
        classifier = ResumeClassifier(args.model)
        result = classifier.predict(text)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
