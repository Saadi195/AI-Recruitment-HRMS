"""Evaluation metrics and plots for resume category models."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def calculate_metrics(y_true, y_pred, labels: list[str] | None = None) -> tuple[dict, pd.DataFrame]:
    """Calculate aggregate and per-class classification metrics."""
    labels = labels or sorted(set(y_true) | set(y_pred))
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    per_class = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    rows = [
        {
            "category": label,
            "precision": per_class[label]["precision"],
            "recall": per_class[label]["recall"],
            "f1_score": per_class[label]["f1-score"],
            "support": int(per_class[label]["support"]),
        }
        for label in labels
    ]
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_labels": labels,
    }
    return metrics, pd.DataFrame(rows)


def save_evaluation_plots(
    inspection: dict,
    preprocessing: dict,
    split_report: dict,
    comparison: pd.DataFrame,
    test_metrics: dict,
    classification_rows: pd.DataFrame,
    output_directory: str | Path,
) -> list[Path]:
    """Save the requested privacy-safe aggregate plots."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def finish(name: str) -> None:
        path = output / name
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        saved.append(path)

    distribution = pd.Series(inspection["category_distribution"]).sort_values()
    distribution.plot.barh(figsize=(9, 7), title="Original dataset category distribution")
    plt.xlabel("Resumes")
    finish("dataset_category_distribution.png")

    before_after = pd.DataFrame(
        {
            "Before cleaning": inspection["category_distribution"],
            "After cleaning": preprocessing["category_distribution"],
        }
    ).fillna(0)
    before_after.plot.bar(figsize=(12, 6), title="Category distribution before and after cleaning")
    plt.ylabel("Resumes")
    finish("dataset_before_after_cleaning.png")

    split_distribution = pd.DataFrame(split_report["category_distributions"]).fillna(0)
    split_distribution.plot.bar(figsize=(12, 6), title="Train, validation and test category distribution")
    plt.ylabel("Resumes")
    finish("split_category_distribution.png")

    comparison.set_index("model")["validation_accuracy"].plot.bar(title="Validation accuracy by model")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    finish("validation_model_accuracy.png")

    comparison.set_index("model")[["validation_macro_precision", "validation_macro_recall", "validation_macro_f1"]].plot.bar(
        figsize=(9, 5), title="Validation macro metrics by model"
    )
    plt.ylabel("Score")
    plt.ylim(0, 1)
    finish("validation_precision_recall_f1.png")

    matrix = np.asarray(test_metrics["confusion_matrix"])
    plt.figure(figsize=(11, 9))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Selected model confusion matrix (held-out test)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(range(len(test_metrics["class_labels"])), test_metrics["class_labels"], rotation=90, fontsize=6)
    plt.yticks(range(len(test_metrics["class_labels"])), test_metrics["class_labels"], fontsize=6)
    plt.colorbar()
    finish("test_confusion_matrix.png")

    classification_rows.sort_values("f1_score").plot.barh(
        x="category", y="f1_score", legend=False, figsize=(9, 7), title="Per-category F1 (held-out test)"
    )
    plt.xlabel("F1 score")
    plt.xlim(0, 1)
    finish("test_per_category_f1.png")

    comparison.set_index("model")["training_time_seconds"].plot.bar(title="Model training time")
    plt.ylabel("Seconds")
    finish("model_training_time.png")
    return saved


def write_json(data: dict, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")
