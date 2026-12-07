"""Command-line entry point for embedded PDF text extraction.

By default only summary counts are printed, so no personal data reaches the terminal
or any log. Use ``--show-text`` to deliberately print the raw extracted CV text
(including any hidden text) on your own screen.
"""

import argparse
from collections.abc import Sequence
import sys

from ai_engine.cv_parser.pdf_extractor import (
    PDFValidationError,
    extract_text_blocks,
    extract_text_from_pdf,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract embedded text from a PDF.")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument(
        "--show-text",
        action="store_true",
        help="Print the raw extracted CV text (contains personal data; local use only)",
    )
    arguments = parser.parse_args(argv)

    try:
        if arguments.show_text:
            text = extract_text_from_pdf(arguments.pdf_path)
            print("WARNING: printing raw CV text that may contain personal data.", file=sys.stderr)
            print(text)
            return 0
        blocks = extract_text_blocks(arguments.pdf_path)
    except (PDFValidationError, FileNotFoundError) as error:
        # These messages contain no file name and no CV text; no traceback is shown.
        print(f"Text extraction failed: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"Text extraction failed: unexpected {type(error).__name__}", file=sys.stderr)
        return 1

    pages = {block.page_number for block in blocks}
    characters = sum(len(block.text) for block in blocks)
    print(f"Pages with text: {len(pages)}, text blocks: {len(blocks)}, characters: {characters}")
    print("Use --show-text to print the extracted text.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
