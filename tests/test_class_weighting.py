from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from malicious_url_detector.features.url_features import FEATURE_COLUMNS, METADATA_COLUMNS
from malicious_url_detector.models.class_weighting import (
    ClassWeightExperimentError,
    _build_experiment_models,
    create_training_validation_split,
    run_class_weight_experiment,
)

BINARY_FEATURES = {
    "has_explicit_scheme", "is_http", "is_https", "scheme_other", "has_host",
    "is_ip_address", "has_query", "has_fragment", "has_internal_whitespace",
    "has_non_ascii", "parse_error", "invalid_port",
}


def make_feature_frame(source_rows: list[int]) -> pd.DataFrame:
    rng = np.random.default_rng(7)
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


def test_inner_split_is_reproducible_stratified_and_disjoint() -> None:
    outer_train = make_feature_frame(list(range(200)))
    inner_train_a, validation_a = create_training_validation_split(outer_train, random_state=42)
    inner_train_b, validation_b = create_training_validation_split(outer_train, random_state=42)

    assert len(inner_train_a) == 160
    assert len(validation_a) == 40
    assert inner_train_a["source_row"].tolist() == inner_train_b["source_row"].tolist()
    assert validation_a["source_row"].tolist() == validation_b["source_row"].tolist()
    assert set(inner_train_a.source_row).isdisjoint(set(validation_a.source_row))
    assert inner_train_a.target.value_counts().to_dict() == {0: 80, 1: 80}
    assert validation_a.target.value_counts().to_dict() == {0: 20, 1: 20}


def test_inner_split_rejects_invalid_validation_size() -> None:
    outer_train = make_feature_frame(list(range(20)))
    with pytest.raises(ClassWeightExperimentError, match="validation_size"):
        create_training_validation_split(outer_train, validation_size=1.0)


def test_inner_split_rejects_empty_partition() -> None:
    empty = make_feature_frame([])
    with pytest.raises(ClassWeightExperimentError, match="must not be empty"):
        create_training_validation_split(empty)


def test_inner_split_requires_both_classes_with_enough_records() -> None:
    outer_train = make_feature_frame(list(range(20)))
    outer_train["target"] = 0
    outer_train["source_label"] = "legitimate"
    with pytest.raises(ClassWeightExperimentError, match="must contain both target classes"):
        create_training_validation_split(outer_train)


def test_experiment_model_builder_sets_requested_class_weights() -> None:
    unweighted = _build_experiment_models(
        "none", random_state=42, rf_n_estimators=3, rf_max_depth=4, rf_min_samples_leaf=1
    )
    balanced = _build_experiment_models(
        "balanced", random_state=42, rf_n_estimators=3, rf_max_depth=4, rf_min_samples_leaf=1
    )

    assert isinstance(unweighted["logistic_regression"], Pipeline)
    assert isinstance(balanced["logistic_regression"], Pipeline)
    assert unweighted["logistic_regression"].named_steps["classifier"].class_weight is None
    assert balanced["logistic_regression"].named_steps["classifier"].class_weight == "balanced"
    assert isinstance(unweighted["random_forest"], RandomForestClassifier)
    assert isinstance(balanced["random_forest"], RandomForestClassifier)
    assert unweighted["random_forest"].class_weight is None
    assert balanced["random_forest"].class_weight == "balanced"


def test_experiment_model_builder_rejects_unknown_weight_option() -> None:
    with pytest.raises(ClassWeightExperimentError, match="class_weight must be one of"):
        _build_experiment_models(
            "auto", random_state=42, rf_n_estimators=3, rf_max_depth=4, rf_min_samples_leaf=1  # type: ignore[arg-type]
        )


def test_experiment_uses_only_outer_train_files_and_writes_eight_rows(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    results_dir = tmp_path / "results"

    # Intentionally create train.csv only. The experiment must not require or read test.csv.
    for scenario in ("stratified_random", "source_order_holdout"):
        scenario_dir = splits_dir / scenario
        scenario_dir.mkdir(parents=True)
        make_feature_frame(list(range(200))).to_csv(scenario_dir / "train.csv", index=False)

    summary = run_class_weight_experiment(
        splits_dir=splits_dir,
        results_dir=results_dir,
        rf_n_estimators=3,
        rf_max_depth=4,
        rf_min_samples_leaf=1,
    )

    metrics = pd.read_csv(results_dir / "validation_metrics.csv")
    saved_summary = json.loads((results_dir / "class_weight_summary.json").read_text(encoding="utf-8"))

    assert len(metrics) == 8
    assert set(metrics["scenario"]) == {"stratified_random", "source_order_holdout"}
    assert set(metrics["model"]) == {"logistic_regression", "random_forest"}
    assert set(metrics["class_weight"]) == {"none", "balanced"}
    assert (metrics["feature_count"] == 17).all()
    assert (metrics["validation_threshold"] == 0.5).all()
    assert summary["evaluation_policy"]["outer_test_files_read"] is False
    assert summary["evaluation_policy"]["model_artifacts_saved"] is False
    assert saved_summary["evaluation_policy"]["validation_created_from_outer_training_only"] is True
    assert not list(results_dir.glob("*.joblib"))

    for row in metrics.itertuples(index=False):
        assert row.tn + row.fp + row.fn + row.tp == row.validation_records


def test_experiment_fails_if_outer_training_file_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing outer training split"):
        run_class_weight_experiment(
            splits_dir=tmp_path / "missing",
            results_dir=tmp_path / "results",
            rf_n_estimators=2,
        )


def test_experiment_does_not_create_outputs_for_invalid_split_data(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    scenario_dir = splits_dir / "stratified_random"
    scenario_dir.mkdir(parents=True)
    make_feature_frame(list(range(100))).to_csv(scenario_dir / "train.csv", index=False)

    with pytest.raises(FileNotFoundError, match="Missing outer training split"):
        run_class_weight_experiment(
            splits_dir=splits_dir,
            results_dir=tmp_path / "results",
            rf_n_estimators=2,
        )
