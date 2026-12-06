"""Train and select CPU-friendly resume category classifiers."""

from __future__ import annotations

import hashlib
import platform
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from training.evaluate_models import calculate_metrics

RANDOM_SEED = 42
TOKEN_PATTERN = r"(?u)(?:\b\w[\w.+#-]*\b|\b\w[\w.+#-]*[+#]|\.\w+)"


def build_pipeline(classifier, *, quick: bool = False) -> Pipeline:
    max_features = 5_000 if quick else 20_000
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_features,
                    sublinear_tf=True,
                    token_pattern=TOKEN_PATTERN,
                    lowercase=True,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def model_definitions(*, quick: bool = False) -> dict[str, object]:
    return {
        "dummy_majority": DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED),
        "logistic_regression": LogisticRegression(
            max_iter=400 if quick else 1_000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        "linear_svm": LinearSVC(class_weight="balanced", random_state=RANDOM_SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=40 if quick else 200,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }


def _fingerprint(frame: pd.DataFrame) -> str:
    ordered = frame[["text", "label"]].sort_values(["label", "text"])
    return hashlib.sha256(ordered.to_csv(index=False).encode("utf-8")).hexdigest()


def train_and_select(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    model_directory: str | Path,
    *,
    quick: bool = False,
) -> tuple[dict[str, Pipeline], pd.DataFrame, str, dict, dict[str, dict]]:
    """Train models, evaluate validation performance and save trusted local pipelines."""
    directory = Path(model_directory)
    directory.mkdir(parents=True, exist_ok=True)
    pipelines: dict[str, Pipeline] = {}
    validation_details: dict[str, dict] = {}
    comparison_rows: list[dict] = []
    labels = sorted(train["label"].unique())

    for name, estimator in model_definitions(quick=quick).items():
        pipeline = build_pipeline(estimator, quick=quick)
        started = time.perf_counter()
        pipeline.fit(train["text"], train["label"])
        training_time = time.perf_counter() - started
        started = time.perf_counter()
        predictions = pipeline.predict(validation["text"])
        prediction_time = time.perf_counter() - started
        metrics, _ = calculate_metrics(validation["label"].tolist(), predictions.tolist(), labels)
        metrics["training_time_seconds"] = training_time
        metrics["prediction_time_seconds"] = prediction_time
        validation_details[name] = metrics
        comparison_rows.append(
            {
                "model": name,
                "validation_accuracy": metrics["accuracy"],
                "validation_balanced_accuracy": metrics["balanced_accuracy"],
                "validation_macro_precision": metrics["macro_precision"],
                "validation_macro_recall": metrics["macro_recall"],
                "validation_macro_f1": metrics["macro_f1"],
                "validation_weighted_f1": metrics["weighted_f1"],
                "training_time_seconds": training_time,
                "prediction_time_seconds": prediction_time,
            }
        )
        pipelines[name] = pipeline
        if name != "dummy_majority":
            joblib.dump(pipeline, directory / f"{name}.joblib")

    comparison = pd.DataFrame(comparison_rows).sort_values("validation_macro_f1", ascending=False).reset_index(drop=True)
    candidates = comparison[comparison["model"] != "dummy_majority"]
    best_name = str(candidates.iloc[0]["model"])
    joblib.dump(pipelines[best_name], directory / "best_model.joblib")
    metadata = {
        "selected_model": best_name,
        "selection_metric": "validation_macro_f1",
        "class_labels": labels,
        "random_seed": RANDOM_SEED,
        "feature_configuration": {
            "type": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "max_features": 5_000 if quick else 20_000,
            "sublinear_tf": True,
            "token_pattern": TOKEN_PATTERN,
            "fit_data": "training split only",
        },
        "model_hyperparameters": {
            name: pipeline.named_steps["classifier"].get_params(deep=False) for name, pipeline in pipelines.items()
        },
        "dependency_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "dataset_fingerprint_sha256": _fingerprint(pd.concat([train, validation], ignore_index=True)),
        "quick_smoke_run": quick,
        "artifact_warning": "Load only trusted local joblib files; joblib deserialization can execute code.",
    }
    return pipelines, comparison, best_name, metadata, validation_details

