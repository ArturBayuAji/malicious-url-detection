"""Load the selected URL classifier and predict a single URL."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from malicious_url_detector.features.url_features import (
    FEATURE_COLUMNS,
    extract_url_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "final_evaluation"
    / "stratified_random"
    / "random_forest_balanced.joblib"
)
DEFAULT_DECISION_THRESHOLD = 0.55
POSITIVE_CLASS = 1


class URLPredictionError(RuntimeError):
    """Raised when the trained model cannot be used for URL prediction."""


@dataclass(frozen=True, slots=True)
class URLPrediction:
    """Prediction output for one submitted URL."""

    url: str
    label: str
    malicious_probability: float
    decision_threshold: float

    @property
    def is_malicious(self) -> bool:
        """Whether the malicious score meets or exceeds the decision threshold."""
        return self.malicious_probability >= self.decision_threshold


class URLPredictor:
    """Apply the training-time feature contract and selected classifier."""

    def __init__(self, estimator: Any, decision_threshold: float = DEFAULT_DECISION_THRESHOLD) -> None:
        self._validate_threshold(decision_threshold)
        self._validate_estimator(estimator)
        self._estimator = estimator
        self.decision_threshold = float(decision_threshold)
        classes = list(estimator.classes_)
        self._positive_class_index = classes.index(POSITIVE_CLASS)

    @staticmethod
    def _validate_threshold(threshold: float) -> None:
        if isinstance(threshold, bool):
            raise URLPredictionError("Decision threshold must be a number between 0 and 1.")
        try:
            value = float(threshold)
        except (TypeError, ValueError) as exc:
            raise URLPredictionError(
                "Decision threshold must be a number between 0 and 1."
            ) from exc
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise URLPredictionError("Decision threshold must be between 0 and 1 inclusive.")

    @staticmethod
    def _validate_estimator(estimator: Any) -> None:
        if not callable(getattr(estimator, "predict_proba", None)):
            raise URLPredictionError("The selected model must implement predict_proba().")

        classes = getattr(estimator, "classes_", None)
        if classes is None or POSITIVE_CLASS not in list(classes):
            raise URLPredictionError(
                "The selected model does not expose the required positive class (1 = malicious)."
            )

        expected_features = list(FEATURE_COLUMNS)
        model_features = getattr(estimator, "feature_names_in_", None)
        if model_features is not None and list(model_features) != expected_features:
            raise URLPredictionError(
                "Model feature names or order do not match FEATURE_COLUMNS. "
                "Use the model trained with the current feature-extraction pipeline."
            )

        feature_count = getattr(estimator, "n_features_in_", None)
        if feature_count is not None and int(feature_count) != len(expected_features):
            raise URLPredictionError(
                f"Model expects {feature_count} features; {len(expected_features)} are required."
            )

    def predict(self, url: str) -> URLPrediction:
        """Predict one URL using the exact ordered feature set used in training."""
        if not isinstance(url, str):
            raise URLPredictionError("URL input must be a string.")
        cleaned_url = url.strip()
        if not cleaned_url:
            raise URLPredictionError("URL must not be empty or whitespace-only.")

        try:
            feature_record = extract_url_features(cleaned_url)
            feature_row = {
                column: feature_record[column]
                for column in FEATURE_COLUMNS
            }
            feature_frame = pd.DataFrame(
                [feature_row],
                columns=FEATURE_COLUMNS,
            ).astype("int64")
        except (KeyError, TypeError, ValueError) as exc:
            raise URLPredictionError(f"Could not extract URL features: {exc}") from exc

        try:
            probability_matrix = np.asarray(
                self._estimator.predict_proba(feature_frame),
                dtype=float,
            )
        except Exception as exc:  # noqa: BLE001 - convert estimator failures to an app-level error.
            raise URLPredictionError(f"The model could not score this URL: {exc}") from exc

        expected_shape = (1, len(self._estimator.classes_))
        if probability_matrix.shape != expected_shape:
            raise URLPredictionError(
                f"Model returned probability shape {probability_matrix.shape}; "
                f"expected {expected_shape}."
            )

        malicious_probability = float(
            probability_matrix[0, self._positive_class_index]
        )
        if (
            not math.isfinite(malicious_probability)
            or not 0.0 <= malicious_probability <= 1.0
        ):
            raise URLPredictionError("The model returned an invalid malicious probability.")

        is_malicious = malicious_probability >= self.decision_threshold
        return URLPrediction(
            url=cleaned_url,
            label="Malicious" if is_malicious else "Benign",
            malicious_probability=malicious_probability,
            decision_threshold=self.decision_threshold,
        )


def load_url_predictor(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> URLPredictor:
    """Load the selected trusted Joblib artifact and return a ready predictor."""
    path = Path(model_path).expanduser()
    if not path.is_file():
        raise URLPredictionError(
            f"Model artifact was not found: {path}. "
            "Run the final model evaluation pipeline before starting the app."
        )

    try:
        estimator = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - report artifact-loading failures consistently.
        raise URLPredictionError(f"Could not load model artifact {path}: {exc}") from exc

    return URLPredictor(estimator, decision_threshold=decision_threshold)
