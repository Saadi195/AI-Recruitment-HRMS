"""Run inspection, cleaning, splitting, training, evaluation and visualization."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from training.evaluate_models import calculate_metrics, save_evaluation_plots, write_json
from training.inspect_dataset import inspect_dataset
from training.prepare_dataset import prepare_dataset, split_dataset
from training.train_models import train_and_select


def resolve_dataset(path: Path) -> Path:
    if path.is_file():
        return path
    nested = path.parent / path.stem / path.name
    if nested.is_file():
        print(f"Dataset path {path} was not found; using discovered file {nested}")
        return nested
    raise FileNotFoundError(f"Dataset not found: {path}")


def run_pipeline(dataset: Path, *, quick: bool = False) -> dict:
    dataset = resolve_dataset(dataset)
    report_dir = Path("evaluation/smoke/reports" if quick else "evaluation/reports")
    plot_dir = Path("evaluation/smoke/plots" if quick else "evaluation/plots")
    model_dir = Path("models/smoke" if quick else "models")
    processed_path = Path("datasets/processed/cleaned_resumes_smoke.csv" if quick else "datasets/processed/cleaned_resumes.csv")
    split_dir = Path("datasets/splits/smoke" if quick else "datasets/splits")
    print(f"[1/6] Inspecting {dataset}")
    inspection = inspect_dataset(dataset, report_dir / "dataset_inspection.json")
    print("[2/6] Cleaning resumes and grouping near duplicates")
    cleaned, preprocessing = prepare_dataset(
        dataset,
        processed_path,
        report_dir / "preprocessing_report.json",
        detect_near_duplicates=not quick,
    )
    if quick:
        cleaned = cleaned.groupby("label", group_keys=False).head(12).reset_index(drop=True)
    print("[3/6] Creating group-aware 70/15/15 splits")
    splits, split_report = split_dataset(cleaned, split_dir, report_dir / "split_report.json")
    print("[4/6] Training baseline and three classifiers")
    pipelines, comparison, best_name, metadata, validation = train_and_select(
        splits["train"], splits["validation"], model_dir, quick=quick
    )
    comparison.to_csv(report_dir / "model_comparison.csv", index=False)
    write_json(validation, report_dir / "validation_metrics.json")
    print(f"[5/6] Evaluating selected model ({best_name}) once on untouched test data")
    started = time.perf_counter()
    test_predictions = pipelines[best_name].predict(splits["test"]["text"])
    test_prediction_time = time.perf_counter() - started
    test_metrics, class_report = calculate_metrics(
        splits["test"]["label"].tolist(), test_predictions.tolist(), sorted(cleaned["label"].unique())
    )
    test_metrics["model"] = best_name
    test_metrics["prediction_time_seconds"] = test_prediction_time
    test_metrics["selection_was_based_on"] = "validation_macro_f1_only"
    class_report.to_csv(report_dir / "classification_report.csv", index=False)
    write_json(test_metrics, report_dir / "test_metrics.json")
    metadata["dataset_fingerprint_sha256"] = __import__("hashlib").sha256(dataset.read_bytes()).hexdigest()
    write_json(metadata, report_dir / "model_metadata.json")
    print("[6/6] Generating aggregate plots")
    plots = save_evaluation_plots(
        inspection, preprocessing, split_report, comparison, test_metrics, class_report, plot_dir
    )
    result = {
        "quick": quick,
        "dataset": str(dataset),
        "original_rows": inspection["original_rows"],
        "cleaned_rows": preprocessing["cleaned_rows"],
        "categories": preprocessing["categories"],
        "split_sizes": split_report["sizes"],
        "selected_model": best_name,
        "test_metrics": {key: value for key, value in test_metrics.items() if key != "confusion_matrix"},
        "plots": [str(path) for path in plots],
        "model_directory": str(model_dir),
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/raw/Resume.csv"))
    parser.add_argument("--quick", action="store_true", help="Smoke run with separate, non-final artifacts")
    args = parser.parse_args()
    run_pipeline(args.dataset, quick=args.quick)


if __name__ == "__main__":
    main()
