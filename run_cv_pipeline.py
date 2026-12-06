"""Command-line entry point for the structured CV pipeline."""

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

from ai_engine.cv_parser.pipeline import process_cv, save_profile


def default_output_path(pdf_path: Path) -> Path:
    return Path("datasets/processed") / f"{pdf_path.stem}_profile.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract a structured profile from a CV PDF.")
    parser.add_argument("pdf_path", type=Path, help="Path to the CV PDF")
    parser.add_argument("--output", type=Path, help="Output JSON path")
    arguments = parser.parse_args(argv)

    try:
        profile = process_cv(arguments.pdf_path)
        output_path = save_profile(
            profile,
            arguments.output or default_output_path(arguments.pdf_path),
        )
    except Exception as error:
        print(f"CV processing failed: {error}", file=sys.stderr)
        return 1

    print(f"Structured profile saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
