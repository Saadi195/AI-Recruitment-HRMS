import json

import joblib
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ai_engine.screening.classifier import ResumeClassifier
from training.evaluate_models import calculate_metrics
from training.train_models import train_and_select


def _training_frames():
    training_rows = []
    validation_rows = []
    examples = {
        "SOFTWARE": ["Python Django SQL API", "Java Spring backend", "C++ systems developer", "Node.js web developer"],
        "HR": ["recruitment payroll benefits", "talent acquisition interviews", "employee relations HR", "human resources policies"],
        "FINANCE": ["accounting audit ledger", "financial analysis budgets", "tax reporting finance", "accounts payable Excel"],
    }
    for label, texts in examples.items():
        for repeat in range(3):
            for text in texts:
                row = {"text": f"{text} experience {repeat}", "label": label, "group_id": f"{label}-{repeat}-{text}"}
                (validation_rows if repeat == 2 else training_rows).append(row)
    return pd.DataFrame(training_rows), pd.DataFrame(validation_rows)


def test_small_training_serialization_loading_and_unseen_prediction(tmp_path):
    train, validation = _training_frames()
    models, comparison, best_name, metadata, _ = train_and_select(train, validation, tmp_path / "models", quick=True)
    assert set(comparison["model"]) == {"dummy_majority", "logistic_regression", "linear_svm", "random_forest"}
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    loaded = ResumeClassifier(tmp_path / "models" / "best_model.joblib", metadata_path)
    result = loaded.predict("Python API developer with Django and PostgreSQL")
    assert result["predicted_category"] in {"SOFTWARE", "HR", "FINANCE"}
    assert result["model_name"] == best_name
    assert "probability" not in result or 0 <= result["probability"] <= 1
    assert joblib.load(tmp_path / "models" / "best_model.joblib").predict(["payroll recruitment"]).size == 1


def test_empty_input_is_rejected(tmp_path):
    train, validation = _training_frames()
    _, _, _, metadata, _ = train_and_select(train, validation, tmp_path / "models", quick=True)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    classifier = ResumeClassifier(tmp_path / "models" / "best_model.joblib", metadata_path)
    with pytest.raises(ValueError, match="must not be empty"):
        classifier.predict("   ")


def test_evaluation_metrics_are_computed_correctly():
    metrics, rows = calculate_metrics(["A", "A", "B", "B"], ["A", "B", "B", "B"], ["A", "B"])
    assert metrics["accuracy"] == 0.75
    assert metrics["macro_recall"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert rows["support"].sum() == 4


def test_binary_svm_score_is_for_the_predicted_class(tmp_path):
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", LinearSVC(random_state=42))])
    pipeline.fit(["python software", "django api", "payroll hiring", "employee benefits"], ["IT", "IT", "HR", "HR"])
    model_path = tmp_path / "binary.joblib"
    joblib.dump(pipeline, model_path)
    classifier = ResumeClassifier(model_path, tmp_path / "missing-metadata.json")
    result = classifier.predict("payroll and hiring")
    assert result["predicted_category"] == "HR"
    assert result["decision_score"] > 0
