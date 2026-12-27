from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from malicious_url_detector.features.url_features import FEATURE_COLUMNS, METADATA_COLUMNS
from malicious_url_detector.models.training import (
    ModelTrainingError,
    build_baseline_models,
    calculate_binary_metrics,
    run_model_training,
    train_evaluate_one_model,
)

BINARY_FEATURES = {
    "has_explicit_scheme",
    "is_http",
    "is_https",
    "scheme_other",
    "has_host",
    "is_ip_address",
    "has_query",
    "has_fragment",
    "has_internal_whitespace",
    "has_non_ascii",
    "parse_error",
    "invalid_port",
}


def make_feature_frame(source_rows: list[int]) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    count = len(source_rows)
    target = np.arange(count, dtype=np.int64) % 2
    frame = pd.DataFrame(
        {
            "source_row": np.asarray(source_rows, dtype=np.int64),
            "source_label": np.where(target == 0, "legitimate", "phishing"),
            "target": target,
        }
    )
    for column in FEATURE_COLUMNS:
        if column in BINARY_FEATURES:
            frame[column] = rng.integers(0, 2, size=count, dtype=np.int64)
        else:
            frame[column] = rng.integers(0, 100, size=count, dtype=np.int64)
    frame["url_length"] = rng.integers(10, 250, size=count, dtype=np.int64)
    return frame.loc[:, [*METADATA_COLUMNS, *FEATURE_COLUMNS]]


def test_baseline_models_have_expected_estimators_and_scaling() -> None:
    models = build_baseline_models(rf_n_estimators=5, rf_max_depth=4)

    assert set(models) == {"logistic_regression", "random_forest"}
    assert isinstance(models["logistic_regression"], Pipeline)
    assert list(models["logistic_regression"].named_steps) == ["scaler", "classifier"]
    assert models["random_forest"].n_estimators == 5
    assert models["random_forest"].class_weight is None


def test_baseline_model_configuration_rejects_invalid_values() -> None:
    with pytest.raises(ModelTrainingError, match="rf_n_estimators"):
        build_baseline_models(rf_n_estimators=0)
    with pytest.raises(ModelTrainingError, match="rf_max_depth"):
        build_baseline_models(rf_max_depth=0)
    with pytest.raises(ModelTrainingError, match="rf_min_samples_leaf"):
        build_baseline_models(rf_min_samples_leaf=0)


def test_metric_calculation_uses_malicious_as_positive_class() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_score = np.array([0.1, 0.8, 0.7, 0.9])

    metrics = calculate_binary_metrics(y_true, y_pred, y_score)

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision_malicious"] == pytest.approx(0.5)
    assert metrics["recall_malicious"] == pytest.approx(0.5)
    assert metrics["f1_malicious"] == pytest.approx(0.5)
    assert metrics["specificity_benign"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"] == {
        "labels": ["benign_0", "malicious_1"],
        "tn": 1,
        "fp": 1,
        "fn": 1,
        "tp": 1,
    }


def test_metric_calculation_rejects_invalid_score_shape() -> None:
    with pytest.raises(ModelTrainingError, match="one-dimensional"):
        calculate_binary_metrics([0, 1], [0, 1], np.array([[0.1], [0.9]]))


def test_training_uses_only_17_features_and_returns_metrics() -> None:
    train_df = make_feature_frame(list(range(100)))
    test_df = make_feature_frame(list(range(100, 140)))
    model = build_baseline_models(rf_n_estimators=5, rf_max_depth=4)["logistic_regression"]

    fitted, result = train_evaluate_one_model(
        model,
        train_df,
        test_df,
        scenario="unit_test",
        model_name="logistic_regression",
    )

    assert list(fitted.feature_names_in_) == list(FEATURE_COLUMNS)
    assert result["feature_count"] == 17
    assert result["positive_class"] == "malicious (target=1)"
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    assert 0.0 <= result["metrics"]["roc_auc"] <= 1.0
    assert sum(result["metrics"]["confusion_matrix"][key] for key in ("tn", "fp", "fn", "tp")) == len(test_df)


def test_logistic_scaler_is_fitted_on_training_partition_only() -> None:
    train_df = make_feature_frame(list(range(100)))
    test_df = make_feature_frame(list(range(100, 140)))
    train_df["url_length"] = 20
    test_df["url_length"] = 900
    model = build_baseline_models(rf_n_estimators=3)["logistic_regression"]

    fitted, _ = train_evaluate_one_model(
        model,
        train_df,
        test_df,
        scenario="unit_test",
        model_name="logistic_regression",
    )

    # url_length is the first FEATURE_COLUMNS entry. If the scaler had been
    # fit on train+test, this mean would be much larger than 20.
    assert fitted.named_steps["scaler"].mean_[0] == pytest.approx(20.0)


def test_training_rejects_train_test_source_row_overlap() -> None:
    train_df = make_feature_frame(list(range(100)))
    test_df = make_feature_frame(list(range(99, 139)))
    model = build_baseline_models(rf_n_estimators=3)["logistic_regression"]

    with pytest.raises(ModelTrainingError, match="overlap"):
        train_evaluate_one_model(
            model,
            train_df,
            test_df,
            scenario="unit_test",
            model_name="logistic_regression",
        )


def test_run_model_training_writes_four_model_results(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"

    for scenario in ("stratified_random", "source_order_holdout"):
        scenario_dir = splits_dir / scenario
        scenario_dir.mkdir(parents=True)
        train_df = make_feature_frame(list(range(100)))
        test_df = make_feature_frame(list(range(100, 140)))
        train_df.to_csv(scenario_dir / "train.csv", index=False)
        test_df.to_csv(scenario_dir / "test.csv", index=False)

    summary = run_model_training(
        splits_dir=splits_dir,
        model_dir=model_dir,
        results_dir=results_dir,
        rf_n_estimators=3,
        rf_max_depth=4,
        rf_min_samples_leaf=1,
    )

    metrics = pd.read_csv(results_dir / "metrics.csv")
    saved_summary = json.loads((results_dir / "training_summary.json").read_text(encoding="utf-8"))

    assert len(metrics) == 4
    assert set(metrics["scenario"]) == {"stratified_random", "source_order_holdout"}
    assert set(metrics["model"]) == {"logistic_regression", "random_forest"}
    assert summary["feature_count"] == 17
    assert saved_summary["evaluation_policy"]["test_data_used_for_fitting"] is False
    assert (model_dir / "stratified_random" / "logistic_regression.joblib").is_file()
    assert (model_dir / "stratified_random" / "random_forest.joblib").is_file()
    assert (model_dir / "source_order_holdout" / "logistic_regression.joblib").is_file()
    assert (model_dir / "source_order_holdout" / "random_forest.joblib").is_file()


def test_training_fails_when_split_files_are_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing split files"):
        run_model_training(
            splits_dir=tmp_path / "missing",
            model_dir=tmp_path / "models",
            results_dir=tmp_path / "results",
            rf_n_estimators=2,
        )
