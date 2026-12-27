from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from malicious_url_detector.features.url_features import build_feature_dataset  # noqa: E402
from malicious_url_detector.models.final_evaluation import (  # noqa: E402
    EXPECTED_SCENARIOS,
    EXPECTED_THRESHOLDS,
    FinalEvaluationError,
    run_final_model_evaluation,
    select_final_candidates,
)


def make_partition(start_row: int, n_per_class: int = 30) -> pd.DataFrame:
    rows = []
    for index in range(n_per_class):
        rows.append(
            {
                "source_row": start_row + index,
                "source_label": "legitimate",
                "target": 0,
                "url": f"https://benign-{index}.example.test/account/page",
            }
        )
    for index in range(n_per_class):
        rows.append(
            {
                "source_row": start_row + n_per_class + index,
                "source_label": "phishing",
                "target": 1,
                "url": f"http://192.0.2.{(index % 200) + 1}/login?session={index}",
            }
        )
    return build_feature_dataset(pd.DataFrame(rows))


def make_validation_metrics() -> pd.DataFrame:
    rows = []
    candidate_settings = {
        "stratified_random": ("random_forest", "balanced", 0.55, 0.93),
        "source_order_holdout": ("random_forest", "balanced", 0.70, 0.92),
    }
    for scenario in EXPECTED_SCENARIOS:
        selected_model, selected_weight, selected_threshold, selected_f1 = candidate_settings[scenario]
        for model in ("logistic_regression", "random_forest"):
            for class_weight in ("none", "balanced"):
                is_selected = model == selected_model and class_weight == selected_weight
                for threshold in EXPECTED_THRESHOLDS:
                    distance = abs(threshold - selected_threshold)
                    f1 = selected_f1 - distance * 0.02 if is_selected else 0.80 - distance * 0.01
                    rows.append(
                        {
                            "scenario": scenario,
                            "model": model,
                            "class_weight": class_weight,
                            "threshold": threshold,
                            "feature_count": 17,
                            "precision_malicious": 0.90,
                            "recall_malicious": min(0.99, f1 + 0.03),
                            "f1_malicious": f1,
                        }
                    )
    return pd.DataFrame(rows)


def test_select_final_candidates_uses_validation_f1_only() -> None:
    selected = select_final_candidates(make_validation_metrics())
    assert selected["stratified_random"]["model"] == "random_forest"
    assert selected["stratified_random"]["class_weight"] == "balanced"
    assert selected["stratified_random"]["threshold"] == pytest.approx(0.55)
    assert selected["source_order_holdout"]["model"] == "random_forest"
    assert selected["source_order_holdout"]["class_weight"] == "balanced"
    assert selected["source_order_holdout"]["threshold"] == pytest.approx(0.70)


def test_select_final_candidates_rejects_missing_configuration() -> None:
    metrics = make_validation_metrics()
    metrics = metrics.loc[
        ~(
            metrics["scenario"].eq("stratified_random")
            & metrics["model"].eq("random_forest")
            & metrics["class_weight"].eq("balanced")
        )
    ]
    with pytest.raises(FinalEvaluationError, match="complete 2×2×2"):
        select_final_candidates(metrics)


def test_select_final_candidates_rejects_incomplete_threshold_grid() -> None:
    metrics = make_validation_metrics().iloc[1:].copy()
    with pytest.raises(FinalEvaluationError, match="19 unique thresholds"):
        select_final_candidates(metrics)


def test_select_final_candidates_rejects_nonfinite_metric() -> None:
    metrics = make_validation_metrics()
    metrics.loc[0, "f1_malicious"] = np.nan
    with pytest.raises(FinalEvaluationError, match="missing required values"):
        select_final_candidates(metrics)


def test_final_evaluation_runs_and_saves_two_candidates(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    for scenario_index, scenario in enumerate(EXPECTED_SCENARIOS):
        scenario_dir = splits_dir / scenario
        scenario_dir.mkdir(parents=True)
        train = make_partition(start_row=scenario_index * 10_000, n_per_class=30)
        test_start = scenario_index * 10_000 + 5_000
        test = make_partition(start_row=test_start, n_per_class=10)
        train.to_csv(scenario_dir / "train.csv", index=False)
        test.to_csv(scenario_dir / "test.csv", index=False)

    if "source_order_holdout" in EXPECTED_SCENARIOS:
        source_train = pd.read_csv(splits_dir / "source_order_holdout" / "train.csv")
        source_test = pd.read_csv(splits_dir / "source_order_holdout" / "test.csv")
        assert source_train["source_row"].max() < source_test["source_row"].min()

    validation_path = tmp_path / "threshold_metrics.csv"
    make_validation_metrics().to_csv(validation_path, index=False)

    summary = run_final_model_evaluation(
        splits_dir=splits_dir,
        validation_metrics_path=validation_path,
        model_dir=tmp_path / "models",
        results_dir=tmp_path / "results",
        rf_n_estimators=5,
        rf_max_depth=5,
        rf_min_samples_leaf=1,
    )

    assert summary["feature_count"] == 17
    assert summary["candidate_selection"]["outer_test_used_for_selection"] is False
    policy = summary["training_and_evaluation_policy"]
    assert policy["refit_on_complete_outer_training_partition"] is True
    assert policy["outer_test_used_for_final_evaluation_only"] is True
    assert len(summary["scenarios"]) == 2

    metrics = pd.read_csv(tmp_path / "results" / "final_metrics.csv")
    assert len(metrics) == 2
    assert set(metrics["scenario"]) == set(EXPECTED_SCENARIOS)
    assert metrics["feature_count"].eq(17).all()
    assert (metrics[["tn", "fp", "fn", "tp"]].sum(axis=1) == metrics["test_records"]).all()
    for scenario in EXPECTED_SCENARIOS:
        artifact = Path(summary["scenarios"][scenario]["model_artifact"])
        assert artifact.is_file()


def test_final_evaluation_rejects_source_order_overlap(tmp_path: Path) -> None:
    # Exercise the source-order guard through a malformed source-order partition.
    from malicious_url_detector.models.final_evaluation import _validate_outer_partitions

    train = make_partition(start_row=100, n_per_class=10)
    test = make_partition(start_row=110, n_per_class=10)
    # Shift a test source_row into the training range without making it duplicate
    # inside the test frame; the range condition should reject this arrangement.
    test.loc[test.index[0], "source_row"] = 105
    with pytest.raises(FinalEvaluationError, match="source_row overlap|every training source_row"):
        _validate_outer_partitions(train, test, scenario="source_order_holdout")


def test_final_evaluation_rejects_missing_validation_file(tmp_path: Path) -> None:
    from malicious_url_detector.models.final_evaluation import run_final_model_evaluation

    with pytest.raises(FileNotFoundError, match="Missing validation metrics"):
        run_final_model_evaluation(
            validation_metrics_path=tmp_path / "missing.csv",
            splits_dir=tmp_path / "splits",
            model_dir=tmp_path / "models",
            results_dir=tmp_path / "results",
        )


def test_candidate_threshold_is_fixed_in_summary(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    for index, scenario in enumerate(EXPECTED_SCENARIOS):
        scenario_dir = splits_dir / scenario
        scenario_dir.mkdir(parents=True)
        make_partition(index * 1000, 12).to_csv(scenario_dir / "train.csv", index=False)
        make_partition(index * 1000 + 500, 5).to_csv(scenario_dir / "test.csv", index=False)
    validation_path = tmp_path / "threshold_metrics.csv"
    make_validation_metrics().to_csv(validation_path, index=False)

    summary = run_final_model_evaluation(
        splits_dir=splits_dir,
        validation_metrics_path=validation_path,
        model_dir=tmp_path / "models",
        results_dir=tmp_path / "results",
        rf_n_estimators=3,
        rf_max_depth=3,
        rf_min_samples_leaf=1,
    )
    for scenario, expected in {
        "stratified_random": 0.55,
        "source_order_holdout": 0.70,
    }.items():
        assert summary["scenarios"][scenario]["decision_threshold"] == pytest.approx(expected)
