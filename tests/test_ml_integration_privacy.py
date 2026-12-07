"""The category classifier must see the same kind of text at prediction as in training,
and the ML files added by the team must follow the project's privacy rules.

Uses only invented data (example.com, 555-01xx numbers).
"""

from pathlib import Path
import re
import shutil
import subprocess

import pandas as pd
import pytest

from ai_engine.preprocessing import resume_cleaner
from ai_engine.preprocessing.resume_cleaner import clean_resume_text
from ai_engine.screening import classifier as classifier_module
from ai_engine.screening.classifier import ResumeClassifier
from training import prepare_dataset

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EMAIL_LIKE = re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}")
MESSY_RESUME = (
    "<p>Backend developer</p>\nName: Jordan Testwell\nGender: unknown\n"
    "Contact: jordan.testwell@example.com | +1 555 010 0199 | https://example.com/jordan\n"
    "Skills: Python, C++, C#, .NET, Node.js, SQL\nExperience: 5 years of backend work."
)


class _Spy:
    """Stands in for a trained scikit-learn pipeline and records what it is asked to classify."""

    class _Final:
        classes_ = ["HR", "SOFTWARE"]

    def __init__(self) -> None:
        self.seen: list[str] = []
        self.named_steps = {"classifier": self._Final()}

    def predict(self, texts):
        self.seen.extend(texts)
        return ["SOFTWARE"]


@pytest.fixture
def spy_classifier(tmp_path, monkeypatch):
    spy = _Spy()
    model_file = tmp_path / "model.joblib"
    model_file.write_bytes(b"placeholder")
    monkeypatch.setattr(classifier_module.joblib, "load", lambda path: spy)
    return ResumeClassifier(model_file, tmp_path / "no-metadata.json"), spy


def test_prediction_text_is_cleaned_like_training_text(spy_classifier) -> None:
    classifier, spy = spy_classifier

    classifier.predict(MESSY_RESUME)

    (seen,) = spy.seen
    for private in ("jordan", "testwell", "example.com", "555", "<p>", "gender", "http"):
        assert private not in seen.lower(), f"{private!r} reached the model"
    # Technical terms that the model relies on survive the cleaning.
    for term in ("Python", "C++", "C#", ".NET", "Node.js", "SQL", "5 years"):
        assert term in seen


def test_prediction_input_equals_training_input_for_the_same_resume(spy_classifier, tmp_path) -> None:
    """Run the training-side cleaning on a one-row CSV and compare it with the prediction input."""
    classifier, spy = spy_classifier
    csv_path = tmp_path / "one_resume.csv"
    pd.DataFrame({"ID": ["1"], "Resume_str": [MESSY_RESUME], "Category": ["SOFTWARE"]}).to_csv(csv_path, index=False)
    cleaned, _ = prepare_dataset.prepare_dataset(csv_path, detect_near_duplicates=False)

    classifier.predict(MESSY_RESUME)

    assert spy.seen == [cleaned.loc[0, "text"]]


def test_training_and_prediction_share_one_cleaning_function() -> None:
    assert prepare_dataset.clean_resume_text is resume_cleaner.clean_resume_text
    assert classifier_module.clean_resume_text is resume_cleaner.clean_resume_text


def test_text_that_is_only_personal_data_is_rejected_as_empty(spy_classifier) -> None:
    classifier, spy = spy_classifier

    with pytest.raises(ValueError, match="must not be empty"):
        classifier.predict("jordan.testwell@example.com")

    assert spy.seen == []


@pytest.mark.parametrize("missing", [None, float("nan"), "", "   "])
def test_cleaner_treats_missing_values_as_empty_text(missing) -> None:
    assert clean_resume_text(missing) == ""


# ---- Git rules for the files the team added ------------------------------------------
@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
@pytest.mark.parametrize(
    "path, ignored",
    [
        ("evaluation/reports/classification_report.csv", False),  # one row per category
        ("evaluation/reports/model_comparison.csv", False),
        ("evaluation/reports/test_metrics.json", False),
        ("evaluation/plots/test_confusion_matrix.png", False),
        ("docs/ml_training_report.md", False),
        ("training/prepare_dataset.py", False),
        ("datasets/raw/Resume/Resume.csv", True),
        ("datasets/processed/cleaned_resumes.csv", True),
        ("datasets/splits/train.csv", True),
        ("models/best_model.joblib", True),
        ("models/smoke/best_model.joblib", True),
        ("evaluation/smoke/reports/test_metrics.json", True),
        ("evaluation/reports/test_predictions.csv", True),
    ],
)
def test_ml_files_are_tracked_or_ignored_as_intended(path: str, ignored: bool) -> None:
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=REPOSITORY_ROOT, capture_output=True)

    assert (result.returncode == 0) is ignored, f"{path}: ignored={result.returncode == 0}, expected {ignored}"


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_no_tracked_file_is_matched_by_an_ignore_rule() -> None:
    """A tracked file that an ignore rule matches means the rules and the repository disagree."""
    result = subprocess.run(
        ["git", "ls-files", "-ci", "--exclude-standard"], cwd=REPOSITORY_ROOT, capture_output=True, text=True
    )

    assert result.returncode == 0
    assert result.stdout.split() == []


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_tracked_reports_contain_no_contact_details_or_absolute_paths() -> None:
    listing = subprocess.run(
        ["git", "ls-files", "evaluation", "docs"], cwd=REPOSITORY_ROOT, capture_output=True, text=True
    ).stdout.split()
    text_files = [name for name in listing if name.endswith((".json", ".csv", ".md"))]
    if not text_files:
        pytest.skip("no tracked report files (not a Git checkout)")

    for name in text_files:
        content = (REPOSITORY_ROOT / name).read_text(encoding="utf-8")
        assert not EMAIL_LIKE.search(content), f"{name} contains an e-mail address"
        assert "C:\\" not in content and "/Users/" not in content, f"{name} contains an absolute path"
