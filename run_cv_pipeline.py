"""Command-line entry point for the structured CV pipeline.

The output JSON contains the candidate's personal data, so it is written to
``datasets/processed/`` (ignored by Git). Nothing from the CV is printed to the
terminal: only the output path and counts are shown. The default output file is
named after a fingerprint of the file's contents, not after the CV's file name,
because CV file names usually contain the candidate's name.
"""

import argparse
from collections.abc import Sequence
import hashlib
from pathlib import Path
import sys

from pydantic import ValidationError

from ai_engine.cv_parser.ocr_engine import OCRProcessingError
from ai_engine.cv_parser.pdf_extractor import PDFLimits, PDFValidationError
from ai_engine.cv_parser.pipeline import process_cv, save_profile


def default_output_path(pdf_path: Path) -> Path:
    """datasets/processed/cv_<first 12 hex digits of SHA-256>_profile.json"""
    fingerprint = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:12]
    return Path("datasets/processed") / f"cv_{fingerprint}_profile.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract a structured profile from a CV PDF.")
    parser.add_argument("pdf_path", type=Path, help="Path to the CV PDF")
    parser.add_argument("--output", type=Path, help="Output JSON path")
    parser.add_argument(
        "--max-size-mb",
        type=float,
        help="Maximum PDF size in MB (default 10, or CV_MAX_PDF_SIZE_MB)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        help="Maximum PDF page count (default 30, or CV_MAX_PDF_PAGES)",
    )
    arguments = parser.parse_args(argv)

    try:
        defaults = PDFLimits.from_environment()
        limits = PDFLimits(
            max_size_mb=(
                defaults.max_size_mb if arguments.max_size_mb is None else arguments.max_size_mb
            ),
            max_pages=defaults.max_pages if arguments.max_pages is None else arguments.max_pages,
        )
        profile = process_cv(arguments.pdf_path, limits=limits)
        output_path = save_profile(
            profile,
            arguments.output or default_output_path(arguments.pdf_path),
        )
    except ValidationError:
        # Pydantic errors quote the offending CV text, so the details are not printed.
        print("CV processing failed: extracted data did not match the schema", file=sys.stderr)
        return 1
    except (PDFValidationError, OCRProcessingError, FileNotFoundError, ValueError) as error:
        # These messages are written without file names or CV content.
        print(f"CV processing failed: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        # Other errors (for example validation errors) can quote CV text, so only
        # the error type is shown.
        print(f"CV processing failed: unexpected {type(error).__name__}", file=sys.stderr)
        return 1

    print(f"Structured profile saved to: {output_path}")
    print(
        f"Security flags: {len(profile.security_flags)} "
        "(flags are advisory; human review is always required)"
    )
    print(f"Quarantined text items (excluded from scoring): {len(profile.quarantined_evidence)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
