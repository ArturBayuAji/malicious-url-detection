"""Tests for the selected-model inference interface."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from malicious_url_detector.features.url_features import FEATURE_COLUMNS
from malicious_url_detector.models.predictor import (
    DEFAULT_DECISION_THRESHOLD,
    URLPredictionError,
    URLPredictor,
    load_url_predictor,
)


class FixedProbabilityEstimator:
    """Small deterministic estimator for decision-threshold unit tests."""

    classes_ = np.asarray([0, 1])
    feature_names_in_ = np.asarray(FEATURE_COLUMNS, dtype=object)
    n_features_in_ = len(FEATURE_COLUMNS)

    def __init__(self, malicious_probability: float) -> None:
        self.malicious_probability = malicious_probability
        self.received_columns: list[str] | None = None

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        self.received_columns = list(features.columns)
        return np.asarray([[1.0 - self.malicious_probability, self.malicious_probability]])


def test_default_threshold_matches_selected_validation_candidate() -> None:
    assert DEFAULT_DECISION_THRESHOLD == 0.55


def test_probability_at_threshold_is_classified_as_malicious() -> None:
    estimator = FixedProbabilityEstimator(0.55)
    predictor = URLPredictor(estimator)

    result = predictor.predict("https://example.com/path")

    assert result.label == "Malicious"
    assert result.is_malicious is True
    assert result.malicious_probability == pytest.approx(0.55)
    assert estimator.received_columns == list(FEATURE_COLUMNS)


def test_probability_below_threshold_is_classified_as_benign() -> None:
    predictor = URLPredictor(FixedProbabilityEstimator(0.5499))

    result = predictor.predict("example.com")

    assert result.label == "Benign"
    assert result.is_malicious is False


def test_prediction_strips_outer_whitespace() -> None:
    predictor = URLPredictor(FixedProbabilityEstimator(0.2))

    result = predictor.predict("  https://example.com  ")

    assert result.url == "https://example.com"


@pytest.mark.parametrize("url", ["", "   ", None, 123])
def test_invalid_url_input_is_rejected(url: object) -> None:
    predictor = URLPredictor(FixedProbabilityEstimator(0.2))

    with pytest.raises(URLPredictionError):
        predictor.predict(url)  # type: ignore[arg-type]


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf"), True, "bad"])
def test_invalid_threshold_is_rejected(threshold: object) -> None:
    with pytest.raises(URLPredictionError):
        URLPredictor(FixedProbabilityEstimator(0.2), decision_threshold=threshold)  # type: ignore[arg-type]


def test_model_with_wrong_feature_order_is_rejected() -> None:
    estimator = FixedProbabilityEstimator(0.2)
    estimator.feature_names_in_ = np.asarray(list(reversed(FEATURE_COLUMNS)))

    with pytest.raises(URLPredictionError, match="feature names or order"):
        URLPredictor(estimator)


def test_model_without_malicious_class_is_rejected() -> None:
    estimator = FixedProbabilityEstimator(0.2)
    estimator.classes_ = np.asarray([0])

    with pytest.raises(URLPredictionError, match="positive class"):
        URLPredictor(estimator)


def test_invalid_probability_output_is_rejected() -> None:
    estimator = FixedProbabilityEstimator(float("nan"))
    predictor = URLPredictor(estimator)

    with pytest.raises(URLPredictionError, match="invalid malicious probability"):
        predictor.predict("https://example.com")


def test_missing_model_artifact_is_reported(tmp_path) -> None:
    with pytest.raises(URLPredictionError, match="was not found"):
        load_url_predictor(tmp_path / "missing.joblib")


def test_load_url_predictor_loads_a_trusted_joblib_artifact(tmp_path) -> None:
    features = pd.DataFrame(
        [
            [0] * len(FEATURE_COLUMNS),
            [1] * len(FEATURE_COLUMNS),
        ],
        columns=FEATURE_COLUMNS,
    )
    labels = np.asarray([0, 1])
    estimator = DummyClassifier(strategy="prior").fit(features, labels)
    artifact_path = tmp_path / "test_model.joblib"

    import joblib

    joblib.dump(estimator, artifact_path)
    predictor = load_url_predictor(artifact_path, decision_threshold=0.55)

    result = predictor.predict("https://example.com")

    assert result.label == "Benign"
    assert result.malicious_probability == pytest.approx(0.5)
