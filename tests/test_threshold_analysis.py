from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from malicious_url_detector.features.url_features import FEATURE_COLUMNS, METADATA_COLUMNS
from malicious_url_detector.models.threshold_analysis import (
    ThresholdAnalysisError,
    run_threshold_analysis,
    validate_thresholds,
)

BINARY_FEATURES = {
    "has_explicit_scheme", "is_http", "is_https", "scheme_other", "has_host",
    "is_ip_address", "has_query", "has_fragment", "has_internal_whitespace",
    "has_non_ascii", "parse_error", "invalid_port",
}


def make_feature_frame(count: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    target = np.arange(count, dtype=np.int64) % 2
    frame = pd.DataFrame(
        {
            "source_row": np.arange(count, dtype=np.int64),
            "source_label": np.where(target == 0, "legitimate", "phishing"),
            "target": target,
        }
    )
    for feature in FEATURE_COLUMNS:
        if feature in BINARY_FEATURES:
            frame[feature] = rng.integers(0, 2, size=count, dtype=np.int64)
        else:
            frame[feature] = rng.integers(0, 100, size=count, dtype=np.int64)
    frame["url_length"] = rng.integers(10, 250, size=count, dtype=np.int64)
    return frame.loc[:, [*METADATA_COLUMNS, *FEATURE_COLUMNS]]


def test_default_threshold_grid_has_19_values_and_baseline() -> None:
    values = validate_thresholds(np.round(np.arange(0.05, 0.951, 0.05), 2))
    assert len(values) == 19
    assert values[0] == 0.05
    assert values[-1] == 0.95
    assert 0.5 in values


def test_thresholds_are_sorted_and_normalized() -> None:
    assert validate_thresholds([0.75, 0.5, 0.25]) == (0.25, 0.5, 0.75)


def test_thresholds_must_include_baseline_point() -> None:
    with pytest.raises(ThresholdAnalysisError, match="include 0.5"):
        validate_thresholds([0.2, 0.4, 0.6])


def test_thresholds_reject_out_of_range_values() -> None:
    with pytest.raises(ThresholdAnalysisError, match="between 0 and 1"):
        validate_thresholds([0.2, 1.2])


def test_thresholds_reject_duplicates() -> None:
    with pytest.raises(ThresholdAnalysisError, match="duplicates"):
        validate_thresholds([0.25, 0.5, 0.5])


def test_thresholds_reject_empty_values() -> None:
    with pytest.raises(ThresholdAnalysisError, match="must not be empty"):
        validate_thresholds([])


def test_threshold_analysis_reads_train_only_and_writes_expected_rows(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    results_dir = tmp_path / "results"
    train_frame = make_feature_frame()

    # Deliberately create no test.csv: threshold analysis must not need it.
    for scenario in ("stratified_random", "source_order_holdout"):
        scenario_dir = splits_dir / scenario
        scenario_dir.mkdir(parents=True)
        train_frame.to_csv(scenario_dir / "train.csv", index=False)

    summary = run_threshold_analysis(
        splits_dir=splits_dir,
        results_dir=results_dir,
        thresholds=[0.25, 0.5, 0.75],
        rf_n_estimators=3,
        rf_max_depth=4,
        rf_min_samples_leaf=1,
    )
    metrics = pd.read_csv(results_dir / "threshold_metrics.csv")
    saved_summary = json.loads((results_dir / "threshold_summary.json").read_text(encoding="utf-8"))

    assert len(metrics) == 2 * 2 * 2 * 3
    assert set(metrics["scenario"]) == {"stratified_random", "source_order_holdout"}
    assert set(metrics["model"]) == {"logistic_regression", "random_forest"}
    assert set(metrics["class_weight"]) == {"none", "balanced"}
    assert set(metrics["threshold"]) == {0.25, 0.5, 0.75}
    assert (metrics["feature_count"] == len(FEATURE_COLUMNS)).all()
    assert summary["evaluation_policy"]["outer_test_files_read"] is False
    assert saved_summary["evaluation_policy"]["model_artifacts_saved"] is False
    assert saved_summary["evaluation_policy"]["row_level_predictions_saved"] is False
    for row in metrics.itertuples(index=False):
        assert row.tn + row.fp + row.fn + row.tp == row.validation_records


def test_threshold_analysis_fails_when_outer_train_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing outer training split"):
        run_threshold_analysis(
            splits_dir=tmp_path / "missing",
            results_dir=tmp_path / "results",
            thresholds=[0.25, 0.5, 0.75],
        )
