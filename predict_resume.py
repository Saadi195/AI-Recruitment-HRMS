"""Command-line inference for a resume category model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_engine.cv_parser.pdf_extractor import extract_text_from_pdf
from ai_engine.screening.classifier import ResumeClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", type=Path)
    source.add_argument("--pdf", type=Path, help="Digital PDF with embedded text")
    parser.add_argument("--model", type=Path, default=Path("models/best_model.joblib"))
    args = parser.parse_args()
    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.pdf:
        text = extract_text_from_pdf(args.pdf)
    else:
        text = args.text
    try:
        classifier = ResumeClassifier(args.model)
        result = classifier.predict(text)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
