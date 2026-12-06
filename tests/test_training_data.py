import pandas as pd
import pytest

from training.inspect_dataset import detect_columns
from training.prepare_dataset import clean_resume_text, prepare_dataset, split_dataset


def _write_dataset(tmp_path, rows):
    path = tmp_path / "resumes.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_schema_validation_supports_both_text_columns():
    assert detect_columns(pd.DataFrame(columns=["Resume_str", "Category"])) == ("Resume_str", "Category")
    assert detect_columns(pd.DataFrame(columns=["Resume", "Category"])) == ("Resume", "Category")
    with pytest.raises(ValueError):
        detect_columns(pd.DataFrame(columns=["text", "label"]))


def test_cleaning_removes_contacts_but_preserves_technical_skills():
    cleaned = clean_resume_text(
        "Name: Jane Doe\nEmail jane@example.com phone +1 (555) 123-4567 C++ C# .NET Node.js SQL 2020-2024"
    )
    assert "Jane Doe" not in cleaned
    assert "jane@example.com" not in cleaned
    assert "555" not in cleaned
    assert all(skill in cleaned for skill in ["C++", "C#", ".NET", "Node.js", "SQL", "2020-2024"])


def test_prepare_removes_missing_duplicates_and_conflicting_labels(tmp_path):
    path = _write_dataset(
        tmp_path,
        [
            {"Resume_str": "Python SQL", "Category": "IT"},
            {"Resume_str": "Python SQL", "Category": "IT"},
            {"Resume_str": "same ambiguous", "Category": "IT"},
            {"Resume_str": "same ambiguous", "Category": "HR"},
            {"Resume_str": "", "Category": "HR"},
            {"Resume_str": "Recruiting payroll", "Category": "HR"},
        ],
    )
    cleaned, report = prepare_dataset(path, detect_near_duplicates=False)
    assert len(cleaned) == 2
    assert report["removed_missing_or_empty_rows"] == 1
    assert report["exact_duplicate_rows_removed"] == 1
    assert report["conflicting_label_groups_removed"] == 1


def test_splits_are_reproducible_and_have_no_group_overlap():
    rows = []
    for label in ["IT", "HR", "SALES"]:
        for index in range(20):
            rows.append({"text": f"{label} unique resume {index}", "label": label, "group_id": f"{label}-{index}"})
    frame = pd.DataFrame(rows)
    first, first_report = split_dataset(frame)
    second, second_report = split_dataset(frame)
    assert first_report["sizes"] == {"train": 42, "validation": 9, "test": 9}
    assert first_report["group_overlap"] == {"train_validation": 0, "train_test": 0, "validation_test": 0}
    assert first["train"]["group_id"].tolist() == second["train"]["group_id"].tolist()
    assert first_report == second_report

