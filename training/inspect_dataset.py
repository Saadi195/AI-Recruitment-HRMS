"""Privacy-safe inspection of labeled resume CSV files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def detect_columns(frame: pd.DataFrame) -> tuple[str, str]:
    """Return the supported resume text and target columns."""
    text_column = "Resume_str" if "Resume_str" in frame.columns else "Resume" if "Resume" in frame.columns else None
    if text_column is None or "Category" not in frame.columns:
        raise ValueError("Dataset must contain Category and either Resume_str or Resume columns")
    return text_column, "Category"


def inspect_dataset(dataset_path: str | Path, report_path: str | Path | None = None) -> dict:
    """Inspect a dataset without including resume contents or contact details."""
    path = Path(dataset_path)
    frame = pd.read_csv(path)
    text_column, target_column = detect_columns(frame)
    text = frame[text_column].fillna("").astype(str)
    labels = frame[target_column].fillna("").astype(str).str.strip()
    duplicate_mask = text.duplicated(keep=False) & text.ne("")
    duplicate_groups = frame.loc[duplicate_mask].assign(_text=text[duplicate_mask]).groupby("_text")[target_column].nunique()
    lengths = text.str.len()
    distribution = labels.value_counts().sort_index()
    nonzero_distribution = distribution[distribution > 0]
    imbalance_ratio = (
        float(nonzero_distribution.max() / nonzero_distribution.min()) if not nonzero_distribution.empty else None
    )
    category_mentions = {
        category: int(text.str.contains(re.escape(category), case=False, regex=True).sum())
        for category in distribution.index
        if category
    }
    report = {
        "dataset_path": str(path),
        "original_rows": int(len(frame)),
        "columns": list(frame.columns),
        "text_column": text_column,
        "target_column": target_column,
        "missing_values": {column: int(value) for column, value in frame.isna().sum().items()},
        "empty_resume_rows": int(text.str.strip().eq("").sum()),
        "empty_label_rows": int(labels.eq("").sum()),
        "number_of_categories": int(labels[labels.ne("")].nunique()),
        "category_distribution": {str(key): int(value) for key, value in distribution.items()},
        "exact_duplicate_rows_beyond_first": int(text.duplicated().sum()),
        "exact_duplicate_groups": int(duplicate_groups.size),
        "conflicting_label_duplicate_groups": int((duplicate_groups > 1).sum()),
        "resume_length_characters": {
            "minimum": int(lengths.min()) if len(lengths) else 0,
            "median": float(lengths.median()) if len(lengths) else 0.0,
            "mean": float(lengths.mean()) if len(lengths) else 0.0,
            "maximum": int(lengths.max()) if len(lengths) else 0,
        },
        "class_imbalance": {
            "largest_to_smallest_ratio": imbalance_ratio,
            "warning": bool(imbalance_ratio is not None and imbalance_ratio >= 2.0),
        },
        "possible_label_leakage": {
            "category_phrase_mentions": category_mentions,
            "note": "A category phrase in a resume may be legitimate job history; this is a warning, not proof of leakage.",
        },
        "privacy_warning": (
            "Resume text may contain names, contact details and demographic data. No resume text or contact value is stored in this report."
        ),
    }
    if report_path:
        output = Path(report_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--report", type=Path, default=Path("evaluation/reports/dataset_inspection.json"))
    args = parser.parse_args()
    report = inspect_dataset(args.dataset, args.report)
    print(f"Inspected {report['original_rows']} rows across {report['number_of_categories']} categories")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()

