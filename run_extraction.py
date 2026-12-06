"""Command-line entry point for embedded PDF text extraction."""

import argparse
from collections.abc import Sequence

from ai_engine.cv_parser.pdf_extractor import extract_text_from_pdf


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract embedded text from a PDF.")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    arguments = parser.parse_args(argv)

    print(extract_text_from_pdf(arguments.pdf_path))


if __name__ == "__main__":
    main()
