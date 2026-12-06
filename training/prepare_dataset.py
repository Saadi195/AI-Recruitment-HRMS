"""Clean resume text and create leakage-resistant dataset splits."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from training.inspect_dataset import detect_columns

RANDOM_SEED = 42
URL_PATTERN = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_CANDIDATE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d().\s-]{6,}\d(?!\w)")
HTML_PATTERN = re.compile(r"<[^>]+>")
PRIVATE_LINE_PATTERN = re.compile(
    r"(?im)^\s*(?:name|date\s+of\s+birth|dob|age|gender|sex|marital\s+status|nationality|religion)\s*[:\-].*$"
)


def _remove_phone(match: re.Match[str]) -> str:
    value = match.group(0)
    return " " if sum(character.isdigit() for character in value) >= 9 else value


def clean_resume_text(value: object) -> str:
    """Normalize text and remove reliable personal identifiers from model features."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(str(value)))
    text = HTML_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    text = EMAIL_PATTERN.sub(" ", text)
    text = PHONE_CANDIDATE_PATTERN.sub(_remove_phone, text)
    text = PRIVATE_LINE_PATTERN.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_label(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().upper()


def _union_find_groups(texts: list[str], threshold: float = 0.98) -> tuple[list[int], int]:
    """Group near-identical resumes using character n-gram cosine similarity."""
    count = len(texts)
    if count < 2:
        return list(range(count)), 0
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=2, max_features=12_000)
    matrix = vectorizer.fit_transform(texts)
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
    neighbors.fit(matrix)
    distances, indices = neighbors.radius_neighbors(matrix, radius=1.0 - threshold, return_distance=True)
    parent = list(range(count))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    pairs = 0
    for left, (row_distances, row_indices) in enumerate(zip(distances, indices)):
        for distance, right in zip(row_distances, row_indices):
            if left < int(right) and distance <= 1.0 - threshold:
                union(left, int(right))
                pairs += 1
    roots = [find(index) for index in range(count)]
    return roots, pairs


def prepare_dataset(
    dataset_path: str | Path,
    output_path: str | Path | None = None,
    report_path: str | Path | None = None,
    *,
    detect_near_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Return cleaned rows, excluding missing, duplicate and conflicting examples."""
    source = pd.read_csv(dataset_path)
    text_column, target_column = detect_columns(source)
    working = pd.DataFrame(
        {
            "source_id": source["ID"].astype(str) if "ID" in source else source.index.astype(str),
            "text": source[text_column].map(clean_resume_text),
            "label": source[target_column].map(normalize_label),
        }
    )
    missing_mask = working["text"].eq("") | working["label"].eq("")
    valid = working.loc[~missing_mask].copy()
    label_counts_by_text = valid.groupby("text")["label"].nunique()
    conflicting_texts = set(label_counts_by_text[label_counts_by_text > 1].index)
    conflicting_rows = int(valid["text"].isin(conflicting_texts).sum())
    valid = valid.loc[~valid["text"].isin(conflicting_texts)].copy()
    duplicate_rows = int(valid.duplicated("text").sum())
    valid = valid.drop_duplicates("text", keep="first").reset_index(drop=True)

    roots, near_duplicate_pairs = (
        _union_find_groups(valid["text"].tolist()) if detect_near_duplicates else (list(range(len(valid))), 0)
    )
    root_to_group: dict[int, str] = {}
    group_ids: list[str] = []
    for index, root in enumerate(roots):
        if root not in root_to_group:
            digest = hashlib.sha256(valid.iloc[root]["text"].encode("utf-8")).hexdigest()[:16]
            root_to_group[root] = digest
        group_ids.append(root_to_group[root])
    valid["group_id"] = group_ids
    report = {
        "original_rows": int(len(source)),
        "removed_missing_or_empty_rows": int(missing_mask.sum()),
        "conflicting_label_groups_removed": int(len(conflicting_texts)),
        "conflicting_label_rows_removed": conflicting_rows,
        "exact_duplicate_rows_removed": duplicate_rows,
        "near_duplicate_pairs_detected": int(near_duplicate_pairs),
        "near_duplicate_groups": int((valid.groupby("group_id").size() > 1).sum()),
        "cleaned_rows": int(len(valid)),
        "categories": int(valid["label"].nunique()),
        "category_distribution": {str(key): int(value) for key, value in valid["label"].value_counts().sort_index().items()},
        "privacy_processing": "URLs, emails, phone numbers and explicitly labeled demographic/personal fields removed from features.",
        "source_grouping": "Unique source IDs were retained for audit only; duplicate-derived group IDs control split leakage.",
    }
    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        valid.to_csv(output, index=False)
    if report_path:
        output = Path(report_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return valid, report


def split_dataset(
    frame: pd.DataFrame,
    output_directory: str | Path | None = None,
    report_path: str | Path | None = None,
    *,
    random_seed: int = RANDOM_SEED,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Create 70/15/15 group-aware splits, stratifying group labels where possible."""
    required = {"text", "label", "group_id"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Cleaned dataset must contain columns: {sorted(required)}")
    group_rows = []
    for group_id, group in frame.groupby("group_id", sort=True):
        group_rows.append({"group_id": group_id, "stratum": group["label"].mode().iloc[0]})
    groups = pd.DataFrame(group_rows)
    counts = groups["stratum"].value_counts()
    can_stratify_first = len(counts) > 1 and int(counts.min()) >= 4
    train_groups, remainder_groups = train_test_split(
        groups,
        test_size=0.30,
        random_state=random_seed,
        stratify=groups["stratum"] if can_stratify_first else None,
    )
    remainder_counts = remainder_groups["stratum"].value_counts()
    can_stratify_second = len(remainder_counts) > 1 and int(remainder_counts.min()) >= 2
    validation_groups, test_groups = train_test_split(
        remainder_groups,
        test_size=0.50,
        random_state=random_seed,
        stratify=remainder_groups["stratum"] if can_stratify_second else None,
    )
    group_sets = {
        "train": set(train_groups["group_id"]),
        "validation": set(validation_groups["group_id"]),
        "test": set(test_groups["group_id"]),
    }
    splits = {
        name: frame[frame["group_id"].isin(group_ids)].sample(frac=1, random_state=random_seed).reset_index(drop=True)
        for name, group_ids in group_sets.items()
    }
    overlap = {
        "train_validation": len(group_sets["train"] & group_sets["validation"]),
        "train_test": len(group_sets["train"] & group_sets["test"]),
        "validation_test": len(group_sets["validation"] & group_sets["test"]),
    }
    report = {
        "random_seed": random_seed,
        "target_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "sizes": {name: int(len(split)) for name, split in splits.items()},
        "actual_proportions": {name: float(len(split) / len(frame)) for name, split in splits.items()},
        "category_distributions": {
            name: {str(key): int(value) for key, value in split["label"].value_counts().sort_index().items()}
            for name, split in splits.items()
        },
        "group_overlap": overlap,
        "stratification": {
            "first_split": can_stratify_first,
            "second_split": can_stratify_second,
            "note": "Group-level stratification is disabled only when class counts are too small for a valid split.",
        },
    }
    if any(overlap.values()):
        raise RuntimeError(f"Duplicate-group leakage detected: {overlap}")
    if output_directory:
        directory = Path(output_directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name, split in splits.items():
            split.to_csv(directory / f"{name}.csv", index=False)
    if report_path:
        output = Path(report_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return splits, report

