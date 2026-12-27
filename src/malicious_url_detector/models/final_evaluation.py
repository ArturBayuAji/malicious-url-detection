"""Final held-out evaluation using model/threshold choices made on validation data.

For each saved split scenario, this module selects the best validation row from
threshold_metrics.csv, refits that candidate on the complete outer training
partition, and evaluates it once on the corresponding outer test partition.
The outer test data is not used for candidate selection, fitting, or threshold
tuning. Aggregate metrics are saved; row-level predictions are not persisted.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from malicious_url_detector.data.splitting import build_xy
from malicious_url_detector.features.url_features import FEATURE_COLUMNS
from malicious_url_detector.models.class_weighting import (
    CLASS_WEIGHT_OPTIONS,
    EXPECTED_SCENARIOS,
    ClassWeightExperimentError,
    _build_experiment_models,
    _positive_class_scores,
)
from malicious_url_detector.models.training import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_RF_MAX_DEPTH,
    DEFAULT_RF_MIN_SAMPLES_LEAF,
    DEFAULT_RF_N_ESTIMATORS,
    ModelTrainingError,
    calculate_binary_metrics,
)

LOGGER = logging.getLogger("malicious_url_detector.final_evaluation")
EXPECTED_MODELS = ("logistic_regression", "random_forest")
EXPECTED_THRESHOLDS = tuple(float(value) for value in np.round(np.arange(0.05, 0.951, 0.05), 2))
VALIDATION_METRIC_COLUMNS = {
    "scenario",
    "model",
    "class_weight",
    "threshold",
    "feature_count",
    "precision_malicious",
    "recall_malicious",
    "f1_malicious",
}


class FinalEvaluationError(ValueError):
    """Raised when validation results or saved partitions are invalid."""


def select_final_candidates(validation_metrics: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Choose one model/configuration/threshold per scenario using validation F1.

    Tie-break order: higher recall, then higher precision, then lower threshold,
    then deterministic model/class-weight names. No outer test metric is read.
    """
    missing = VALIDATION_METRIC_COLUMNS.difference(validation_metrics.columns)
    if missing:
        raise FinalEvaluationError(
            f"Validation metrics are missing required columns: {sorted(missing)}"
        )
    if validation_metrics.empty:
        raise FinalEvaluationError("Validation metrics must not be empty.")

    metrics = validation_metrics.copy()
    if metrics[list(VALIDATION_METRIC_COLUMNS)].isna().any().any():
        raise FinalEvaluationError("Validation metrics contain missing required values.")

    if not set(metrics["scenario"].astype(str)).issubset(set(EXPECTED_SCENARIOS)):
        raise FinalEvaluationError("Validation metrics contain an unexpected split scenario.")
    if not set(metrics["model"].astype(str)).issubset(set(EXPECTED_MODELS)):
        raise FinalEvaluationError("Validation metrics contain an unexpected model.")
    if not set(metrics["class_weight"].astype(str)).issubset(set(CLASS_WEIGHT_OPTIONS)):
        raise FinalEvaluationError("Validation metrics contain an unsupported class_weight value.")

    for column in ("threshold", "precision_malicious", "recall_malicious", "f1_malicious"):
        metrics[column] = pd.to_numeric(metrics[column], errors="coerce")
        if not np.isfinite(metrics[column].to_numpy(dtype=float)).all():
            raise FinalEvaluationError(f"Validation metric {column!r} contains non-finite values.")

    if not metrics["threshold"].between(0.0, 1.0).all():
        raise FinalEvaluationError("Validation thresholds must be between 0 and 1.")
    for column in ("precision_malicious", "recall_malicious", "f1_malicious"):
        if not metrics[column].between(0.0, 1.0).all():
            raise FinalEvaluationError(f"Validation metric {column!r} must be between 0 and 1.")

    if not metrics["feature_count"].astype(int).eq(len(FEATURE_COLUMNS)).all():
        raise FinalEvaluationError("Validation results do not use the expected 17 features.")

    # Require all scenarios and model/weight combinations to be represented.
    expected_configs = {
        (scenario, model, weight)
        for scenario in EXPECTED_SCENARIOS
        for model in EXPECTED_MODELS
        for weight in CLASS_WEIGHT_OPTIONS
    }
    actual_configs = set(
        zip(metrics["scenario"].astype(str), metrics["model"].astype(str), metrics["class_weight"].astype(str))
    )
    if actual_configs != expected_configs:
        raise FinalEvaluationError(
            "Validation results do not contain the complete 2×2×2 scenario/model/class-weight coverage."
        )

    for config, group in metrics.groupby(["scenario", "model", "class_weight"], sort=False):
        thresholds = sorted(group["threshold"].astype(float).tolist())
        if len(thresholds) != len(EXPECTED_THRESHOLDS) or not np.allclose(
            thresholds, EXPECTED_THRESHOLDS, rtol=0.0, atol=1e-10
        ):
            raise FinalEvaluationError(
                f"Configuration {config} must contain the expected 19 unique thresholds."
            )

    selected: dict[str, dict[str, Any]] = {}
    for scenario in EXPECTED_SCENARIOS:
        scenario_rows = metrics.loc[metrics["scenario"].astype(str).eq(scenario)].copy()
        scenario_rows = scenario_rows.sort_values(
            by=["f1_malicious", "recall_malicious", "precision_malicious", "threshold", "model", "class_weight"],
            ascending=[False, False, False, True, True, True],
            kind="mergesort",
        )
        winner = scenario_rows.iloc[0]
        selected[scenario] = {
            "scenario": scenario,
            "model": str(winner["model"]),
            "class_weight": str(winner["class_weight"]),
            "threshold": float(winner["threshold"]),
            "validation_precision_malicious": float(winner["precision_malicious"]),
            "validation_recall_malicious": float(winner["recall_malicious"]),
            "validation_f1_malicious": float(winner["f1_malicious"]),
            "validation_feature_count": int(winner["feature_count"]),
            "selection_rule": "maximum validation F1; tie-break by recall, precision, lower threshold",
        }
    return selected


def _validate_outer_partitions(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    scenario: str,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    if train_df.empty or test_df.empty:
        raise FinalEvaluationError(f"{scenario}: outer train and test partitions must be non-empty.")
    try:
        X_train, y_train = build_xy(train_df)
        X_test, y_test = build_xy(test_df)
    except (ValueError, KeyError, ModelTrainingError) as exc:
        raise FinalEvaluationError(f"{scenario}: invalid outer split schema: {exc}") from exc

    if list(X_train.columns) != list(FEATURE_COLUMNS) or list(X_test.columns) != list(FEATURE_COLUMNS):
        raise FinalEvaluationError("Outer train/test must contain the exact 17-feature schema.")
    if set(y_train.astype(int).unique()) != {0, 1}:
        raise FinalEvaluationError(f"{scenario}: outer training data must contain both classes.")
    if set(y_test.astype(int).unique()) != {0, 1}:
        raise FinalEvaluationError(f"{scenario}: outer test data must contain both classes.")

    train_rows = set(train_df["source_row"].astype(int))
    test_rows = set(test_df["source_row"].astype(int))
    overlap = train_rows.intersection(test_rows)
    if overlap:
        raise FinalEvaluationError(f"{scenario}: outer train/test source_row overlap detected.")

    if scenario == "source_order_holdout":
        if int(train_df["source_row"].max()) >= int(test_df["source_row"].min()):
            raise FinalEvaluationError(
                "source_order_holdout must keep every training source_row before every test source_row."
            )

    forbidden = {"target", "source_row", "source_label", "url"}
    if forbidden.intersection(X_train.columns) or forbidden.intersection(X_test.columns):
        raise FinalEvaluationError("Target, metadata, or raw URL leaked into model features.")

    return X_train, y_train, X_test, y_test


def run_final_model_evaluation(
    *,
    splits_dir: str | Path = "data/processed/splits",
    validation_metrics_path: str | Path = "data/processed/model_training/threshold_analysis/threshold_metrics.csv",
    model_dir: str | Path = "artifacts/models/final_evaluation",
    results_dir: str | Path = "data/processed/model_training/final_evaluation",
    random_state: int = DEFAULT_RANDOM_STATE,
    rf_n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
    rf_max_depth: int | None = DEFAULT_RF_MAX_DEPTH,
    rf_min_samples_leaf: int = DEFAULT_RF_MIN_SAMPLES_LEAF,
) -> dict[str, Any]:
    """Select candidates from validation, refit on outer train, evaluate outer test.

    Candidate selection reads only threshold-analysis validation metrics. Each
    selected estimator is refitted on the complete outer training partition.
    The corresponding outer test partition is then used once for final
    evaluation at the previously selected threshold.
    """
    validation_path = Path(validation_metrics_path)
    if not validation_path.is_file():
        raise FileNotFoundError(f"Missing validation metrics: {validation_path}")

    # Select all configurations before opening any outer test partition.
    validation_metrics = pd.read_csv(validation_path)
    candidates = select_final_candidates(validation_metrics)
    del validation_metrics

    split_root = Path(splits_dir)
    model_root = Path(model_dir)
    results_root = Path(results_dir)
    result_rows: list[dict[str, Any]] = []
    scenario_summary: dict[str, Any] = {}

    for scenario in EXPECTED_SCENARIOS:
        train_path = split_root / scenario / "train.csv"
        test_path = split_root / scenario / "test.csv"
        if not train_path.is_file() or not test_path.is_file():
            raise FileNotFoundError(
                f"Missing outer split files for {scenario}: expected {train_path} and {test_path}."
            )

        LOGGER.info("Loading outer training and held-out test partitions for %s.", scenario)
        train_df = pd.read_csv(train_path, dtype={"source_label": "string"})
        test_df = pd.read_csv(test_path, dtype={"source_label": "string"})
        X_train, y_train, X_test, y_test = _validate_outer_partitions(
            train_df, test_df, scenario=scenario
        )

        candidate = candidates[scenario]
        model_name = candidate["model"]
        class_weight = candidate["class_weight"]
        threshold = float(candidate["threshold"])

        estimators = _build_experiment_models(
            class_weight,
            random_state=random_state,
            rf_n_estimators=rf_n_estimators,
            rf_max_depth=rf_max_depth,
            rf_min_samples_leaf=rf_min_samples_leaf,
        )
        estimator = estimators[model_name]
        LOGGER.info(
            "Fitting final candidate for %s: model=%s, class_weight=%s, threshold=%.2f, train=%d, test=%d.",
            scenario,
            model_name,
            class_weight,
            threshold,
            len(train_df),
            len(test_df),
        )

        estimator.fit(X_train, y_train)
        y_score = _positive_class_scores(estimator, X_test)
        if y_score.ndim != 1 or len(y_score) != len(y_test):
            raise FinalEvaluationError("Outer-test probability count does not match test records.")
        if not np.isfinite(y_score).all() or (y_score < 0).any() or (y_score > 1).any():
            raise FinalEvaluationError("Model returned invalid positive-class probabilities.")

        y_pred = (y_score >= threshold).astype("int64")
        metrics = calculate_binary_metrics(y_test, y_pred, y_score)
        report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["benign", "malicious"],
            output_dict=True,
            zero_division=0,
        )

        scenario_model_dir = model_root / scenario
        scenario_model_dir.mkdir(parents=True, exist_ok=True)
        model_path = scenario_model_dir / f"{model_name}_{class_weight}.joblib"
        joblib.dump(estimator, model_path)

        confusion = metrics["confusion_matrix"]
        row = {
            "scenario": scenario,
            "model": model_name,
            "class_weight": class_weight,
            "decision_threshold": threshold,
            "train_records": int(len(train_df)),
            "test_records": int(len(test_df)),
            "feature_count": int(len(FEATURE_COLUMNS)),
            "validation_f1_malicious": candidate["validation_f1_malicious"],
            "validation_recall_malicious": candidate["validation_recall_malicious"],
            "accuracy": metrics["accuracy"],
            "precision_malicious": metrics["precision_malicious"],
            "recall_malicious": metrics["recall_malicious"],
            "f1_malicious": metrics["f1_malicious"],
            "specificity_benign": metrics["specificity_benign"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "roc_auc": metrics["roc_auc"],
            "false_positive_rate": metrics["false_positive_rate"],
            "false_negative_rate": metrics["false_negative_rate"],
            "tn": confusion["tn"],
            "fp": confusion["fp"],
            "fn": confusion["fn"],
            "tp": confusion["tp"],
            "model_artifact": str(model_path),
        }
        result_rows.append(row)
        scenario_summary[scenario] = {
            "selected_candidate": candidate,
            "train_records": int(len(train_df)),
            "test_records": int(len(test_df)),
            "feature_count": int(len(FEATURE_COLUMNS)),
            "positive_class": "malicious (target=1)",
            "decision_threshold": threshold,
            "metrics": metrics,
            "classification_report": report,
            "model_artifact": str(model_path),
        }

        LOGGER.info(
            "%s / %s / %s / threshold=%.2f: accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f, fn=%d, fp=%d, roc_auc=%.4f",
            scenario,
            model_name,
            class_weight,
            threshold,
            metrics["accuracy"],
            metrics["precision_malicious"],
            metrics["recall_malicious"],
            metrics["f1_malicious"],
            confusion["fn"],
            confusion["fp"],
            metrics["roc_auc"],
        )

        # Release large per-scenario objects before processing the next split.
        del train_df, test_df, X_train, y_train, X_test, y_test, estimator, estimators, y_score, y_pred

    results_root.mkdir(parents=True, exist_ok=True)
    metrics_path = results_root / "final_metrics.csv"
    summary_path = results_root / "final_evaluation_summary.json"
    metrics_df = pd.DataFrame(result_rows)
    metrics_df.to_csv(metrics_path, index=False)

    summary: dict[str, Any] = {
        "experiment": "final_held_out_evaluation",
        "random_state": int(random_state),
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_count": int(len(FEATURE_COLUMNS)),
        "positive_class": "malicious (target=1)",
        "candidate_selection": {
            "source": str(validation_path),
            "selection_data": "validation_metrics_only",
            "selection_rule": "maximum validation F1 per scenario; tie-break by recall, precision, lower threshold",
            "outer_test_used_for_selection": False,
        },
        "training_and_evaluation_policy": {
            "refit_on_complete_outer_training_partition": True,
            "outer_test_used_for_fitting": False,
            "outer_test_used_for_threshold_selection": False,
            "outer_test_used_for_final_evaluation_only": True,
            "thresholds_fixed_before_outer_test_evaluation": True,
            "row_level_predictions_saved": False,
            "source_order_is_temporal": False,
        },
        "scenarios": scenario_summary,
        "outputs": {
            "metrics_csv": str(metrics_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    LOGGER.info("Final evaluation completed for %d scenario candidates.", len(result_rows))
    LOGGER.info("Final metrics: %s", metrics_path)
    LOGGER.info("Final summary: %s", summary_path)
    LOGGER.info("Final candidate model artifacts: %s", model_root)
    return summary
