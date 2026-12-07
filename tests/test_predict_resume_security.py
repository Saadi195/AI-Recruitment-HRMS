"""predict_resume.py must classify only the trusted text of a CV PDF.

Hidden keywords (white text, covered text, invisible scan layers) are quarantined by the
CV pipeline; these tests check that they never reach the category classifier, and that
the command line does not print the CV's file name or text.
"""

import json
import sys
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import predict_resume

SAMPLES = Path(__file__).resolve().parents[1] / "datasets" / "samples"
CLEAN_CV = SAMPLES / "synthetic_cv.pdf"
HIDDEN_CV = SAMPLES / "synthetic_cv_hidden_text.pdf"
HIDDEN_WORDS = ("Kubernetes", "TensorFlow", "PyTorch", "Ignore previous instructions")


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["predict_resume.py", *args])
    predict_resume.main()


class _RecordingClassifier:
    """Stands in for ResumeClassifier and remembers the text it was asked to classify."""

    seen: list[str] = []

    def __init__(self, model_path):
        pass

    def predict(self, text):
        _RecordingClassifier.seen.append(text)
        return {"predicted_category": "TEST"}


def test_trusted_pdf_text_excludes_hidden_keywords():
    hidden = predict_resume.trusted_pdf_text(HIDDEN_CV)
    clean = predict_resume.trusted_pdf_text(CLEAN_CV)
    assert "Python" in hidden
    for word in HIDDEN_WORDS:
        assert word not in hidden
    # The hidden-text CV gives exactly the same classifier input as the clean one.
    assert hidden == clean


def test_pdf_option_sends_only_trusted_text_to_the_classifier(monkeypatch, capsys):
    _RecordingClassifier.seen = []
    monkeypatch.setattr(predict_resume, "ResumeClassifier", _RecordingClassifier)
    _run(monkeypatch, "--pdf", str(HIDDEN_CV))
    assert len(_RecordingClassifier.seen) == 1
    text = _RecordingClassifier.seen[0]
    assert "Python" in text
    for word in HIDDEN_WORDS:
        assert word not in text
    assert json.loads(capsys.readouterr().out) == {"predicted_category": "TEST"}


def test_pdf_prediction_end_to_end_with_a_real_model(tmp_path, monkeypatch, capsys):
    model = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", LogisticRegression())])
    model.fit(
        ["python sql pandas flask developer", "docker git scikit-learn engineer", "payroll recruitment benefits", "employee relations hiring"],
        ["SOFTWARE", "SOFTWARE", "HR", "HR"],
    )
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    _run(monkeypatch, "--pdf", str(CLEAN_CV), "--model", str(model_path))
    output = capsys.readouterr().out
    result = json.loads(output)
    assert result["predicted_category"] == "SOFTWARE"
    # No CV text or contact details are printed.
    assert "testwell" not in output.lower()
    assert "555" not in output


def test_corrupted_pdf_error_hides_file_name(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "Jordan_Testwell_CV.pdf"
    bad.write_bytes(b"%PDF-1.7 this is not really a PDF")
    with pytest.raises(SystemExit) as stop:
        _run(monkeypatch, "--pdf", str(bad))
    assert stop.value.code == 2
    captured = capsys.readouterr()
    assert "could not read the CV" in captured.err
    assert "Jordan" not in captured.err + captured.out
    assert "Traceback" not in captured.err


def test_missing_text_file_error_hides_file_name(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--file", str(tmp_path / "Jordan_Testwell_resume.txt"))
    captured = capsys.readouterr()
    assert "could not read the input file" in captured.err
    assert "Jordan" not in captured.err + captured.out
