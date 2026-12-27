"""Training-only decision-threshold analysis for malicious URL classifiers.

For each saved split scenario, this module reads only the outer train.csv,
creates the same deterministic stratified inner train/validation split used by
the class-weight experiment, fits both class-weight variants of each model,
and evaluates a fixed threshold grid on validation probabilities. It never
opens outer test.csv and does not save fitted models or row-level predictions.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from malicious_url_detector.data.splitting import build_xy
from malicious_url_detector.features.url_features import FEATURE_COLUMNS
from malicious_url_detector.models.class_weighting import (
    CLASS_WEIGHT_OPTIONS,
    EXPECTED_SCENARIOS,
    _build_experiment_models,
    _positive_class_scores,
    create_training_validation_split,
)
from malicious_url_detector.models.training import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_RF_MAX_DEPTH,
    DEFAULT_RF_MIN_SAMPLES_LEAF,
    DEFAULT_RF_N_ESTIMATORS,
    calculate_binary_metrics,
)

LOGGER = logging.getLogger("malicious_url_detector.threshold_analysis")
DEFAULT_THRESHOLDS = tuple(float(value) for value in np.round(np.arange(0.05, 0.951, 0.05), 2))


class ThresholdAnalysisError(ValueError):
    """Raised for invalid threshold-analysis inputs or configuration."""


def validate_thresholds(thresholds: Iterable[float]) -> tuple[float, ...]:
    """Validate and normalize a non-empty, unique threshold sequence."""
    try:
        values = tuple(float(value) for value in thresholds)
    except (TypeError, ValueError) as exc:
        raise ThresholdAnalysisError("thresholds must be numeric values between 0 and 1.") from exc
    if not values:
        raise ThresholdAnalysisError("thresholds must not be empty.")
    if any(not np.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
        raise ThresholdAnalysisError("every threshold must be finite and between 0 and 1.")
    if len(set(values)) != len(values):
        raise ThresholdAnalysisError("thresholds must not contain duplicates.")
    if 0.5 not in values:
        raise ThresholdAnalysisError("threshold grid must include 0.5 as the baseline threshold.")
    return tuple(sorted(values))


def run_threshold_analysis(
    *,
    splits_dir: str | Path = "data/processed/splits",
    results_dir: str | Path = "data/processed/model_training/threshold_analysis",
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
    validation_size: float = 0.20,
    random_state: int = DEFAULT_RANDOM_STATE,
    rf_n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
    rf_max_depth: int | None = DEFAULT_RF_MAX_DEPTH,
    rf_min_samples_leaf: int = DEFAULT_RF_MIN_SAMPLES_LEAF,
) -> dict[str, Any]:
    """Evaluate threshold grids on training-only validation data.

    The experiment intentionally reads only each scenario's outer train.csv.
    It does not access outer test.csv, save fitted models, or persist
    row-level validation probabilities/predictions.
    """
    threshold_values = validate_thresholds(thresholds)
    if not 0.0 < validation_size < 1.0:
        raise ThresholdAnalysisError("validation_size must be greater than 0 and less than 1.")

    split_root = Path(splits_dir)
    output_root = Path(results_dir)
    rows: list[dict[str, Any]] = []
    scenario_summary: dict[str, Any] = {}

    for scenario in EXPECTED_SCENARIOS:
        train_path = split_root / scenario / "train.csv"
        if not train_path.is_file():
            raise FileNotFoundError(f"Missing outer training split for {scenario}: {train_path}")

        LOGGER.info("Loading outer training partition for %s.", scenario)
        outer_train = pd.read_csv(train_path, dtype={"source_label": "string"})
        inner_train, validation = create_training_validation_split(
            outer_train,
            validation_size=validation_size,
            random_state=random_state,
        )
        X_train, y_train = build_xy(inner_train)
        X_validation, y_validation = build_xy(validation)

        LOGGER.info(
            "%s: outer_train=%d, inner_train=%d, validation=%d, features=%d",
            scenario,
            len(outer_train),
            len(inner_train),
            len(validation),
            len(FEATURE_COLUMNS),
        )

        model_summaries: list[dict[str, Any]] = []
        for class_weight in CLASS_WEIGHT_OPTIONS:
            estimators = _build_experiment_models(
                class_weight,
                random_state=random_state,
                rf_n_estimators=rf_n_estimators,
                rf_max_depth=rf_max_depth,
                rf_min_samples_leaf=rf_min_samples_leaf,
            )
            for model_name, estimator in estimators.items():
                LOGGER.info(
                    "Fitting %s / %s / class_weight=%s for threshold analysis.",
                    scenario,
                    model_name,
                    class_weight,
                )
                estimator.fit(X_train, y_train)
                positive_scores = _positive_class_scores(estimator, X_validation)
                if len(positive_scores) != len(y_validation):
                    raise ThresholdAnalysisError("Validation score count does not match validation rows.")

                model_summaries.append(
                    {
                        "model": model_name,
                        "class_weight": class_weight,
                        "validation_records": int(len(validation)),
                    }
                )

                for threshold in threshold_values:
                    y_pred = (positive_scores >= threshold).astype("int64")
                    metrics = calculate_binary_metrics(y_validation, y_pred, positive_scores)
                    confusion = metrics["confusion_matrix"]
                    rows.append(
                        {
                            "scenario": scenario,
                            "model": model_name,
                            "class_weight": class_weight,
                            "threshold": threshold,
                            "outer_training_records": int(len(outer_train)),
                            "inner_train_records": int(len(inner_train)),
                            "validation_records": int(len(validation)),
                            "feature_count": int(len(FEATURE_COLUMNS)),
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
                        }
                    )

                # Do not keep fitted models or row-level validation scores.
                del positive_scores, estimator
            del estimators

        scenario_summary[scenario] = {
            "outer_training_records": int(len(outer_train)),
            "inner_train_records": int(len(inner_train)),
            "validation_records": int(len(validation)),
            "inner_train_target_counts": {
                str(int(k)): int(v) for k, v in y_train.value_counts().sort_index().items()
            },
            "validation_target_counts": {
                str(int(k)): int(v) for k, v in y_validation.value_counts().sort_index().items()
            },
            "model_configurations": model_summaries,
        }
        del outer_train, inner_train, validation, X_train, y_train, X_validation, y_validation

    metrics_df = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "threshold_metrics.csv"
    summary_path = output_root / "threshold_summary.json"
    metrics_df.to_csv(metrics_path, index=False)

    summary: dict[str, Any] = {
        "experiment": "decision_threshold_analysis",
        "thresholds": list(threshold_values),
        "threshold_count": len(threshold_values),
        "validation_size": float(validation_size),
        "random_state": int(random_state),
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_count": int(len(FEATURE_COLUMNS)),
        "class_weight_options": list(CLASS_WEIGHT_OPTIONS),
        "model_settings": {
            "logistic_regression": {
                "scaler": "StandardScaler fitted only on inner training data",
                "solver": "lbfgs",
                "max_iter": 2000,
                "C": 1.0,
            },
            "random_forest": {
                "n_estimators": int(rf_n_estimators),
                "max_depth": rf_max_depth,
                "min_samples_leaf": int(rf_min_samples_leaf),
                "max_features": "sqrt",
                "random_state": int(random_state),
                "n_jobs": -1,
            },
        },
        "evaluation_policy": {
            "outer_test_files_read": False,
            "outer_test_data_used_for_fitting_or_threshold_selection": False,
            "validation_created_from_outer_training_only": True,
            "validation_stratified_by": "target",
            "baseline_threshold_included": 0.5,
            "model_artifacts_saved": False,
            "row_level_predictions_saved": False,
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

    LOGGER.info(
        "Threshold analysis completed: %d configurations × %d thresholds = %d rows.",
        len(EXPECTED_SCENARIOS) * 2 * len(CLASS_WEIGHT_OPTIONS),
        len(threshold_values),
        len(rows),
    )
    LOGGER.info("Threshold metrics: %s", metrics_path)
    LOGGER.info("Threshold summary: %s", summary_path)
    return summary
