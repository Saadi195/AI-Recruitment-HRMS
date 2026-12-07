"""Trusted-local inference for professional resume category classification."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np

from ai_engine.preprocessing.resume_cleaner import clean_resume_text


class ResumeClassifier:
    """Load a trusted local scikit-learn pipeline and predict a professional category."""

    def __init__(self, model_path: str | Path = "models/best_model.joblib", metadata_path: str | Path = "evaluation/reports/model_metadata.json"):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}. Run run_training_pipeline.py first.")
        if self.model_path.suffix != ".joblib":
            raise ValueError("Expected a trusted local .joblib model artifact")
        self.pipeline = joblib.load(self.model_path)
        metadata_file = Path(metadata_path)
        self.metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.is_file() else {}

    def predict(self, text: str) -> dict:
        # Same cleaning as in training (links, e-mails, phone numbers, labelled personal
        # fields removed), so the model sees input that looks like what it learned from.
        cleaned = clean_resume_text(text)
        if not cleaned:
            raise ValueError("Resume text must not be empty")
        started = time.perf_counter()
        predicted = str(self.pipeline.predict([cleaned])[0])
        elapsed = time.perf_counter() - started
        classifier = self.pipeline.named_steps["classifier"]
        result = {
            "predicted_category": predicted,
            "model_name": self.metadata.get("selected_model", classifier.__class__.__name__),
            "inference_time_seconds": elapsed,
            "notice": "Professional category prediction only; this is not a hiring or job-suitability decision.",
        }
        classes = list(classifier.classes_)
        class_index = classes.index(predicted)
        if hasattr(self.pipeline, "predict_proba"):
            result["probability"] = float(self.pipeline.predict_proba([cleaned])[0][class_index])
        elif hasattr(self.pipeline, "decision_function"):
            scores = np.asarray(self.pipeline.decision_function([cleaned]))
            if scores.ndim > 1:
                decision_score = scores[0][class_index]
            else:
                decision_score = scores[0] if class_index == 1 else -scores[0]
            result["decision_score"] = float(decision_score)
        return result
