"""Training-only class-weight experiment for malicious URL detection.

For each outer split scenario, this module reads only the outer training CSV.
It creates an internal stratified train/validation split, compares unweighted
and class_weight='balanced' Logistic Regression and Random Forest models, and
writes validation metrics. Outer test files are intentionally never opened.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from malicious_url_detector.data.splitting import build_xy
from malicious_url_detector.features.url_features import FEATURE_COLUMNS
from malicious_url_detector.models.training import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_RF_MAX_DEPTH,
    DEFAULT_RF_MIN_SAMPLES_LEAF,
    DEFAULT_RF_N_ESTIMATORS,
    ModelTrainingError,
    build_baseline_models,
    calculate_binary_metrics,
)

LOGGER = logging.getLogger("malicious_url_detector.class_weighting")
EXPECTED_SCENARIOS = ("stratified_random", "source_order_holdout")
CLASS_WEIGHT_OPTIONS = ("none", "balanced")


class ClassWeightExperimentError(ValueError):
    """Raised for invalid class-weight experiment inputs or configuration."""


def create_training_validation_split(
    outer_train_df: pd.DataFrame,
    *,
    validation_size: float = 0.20,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split an outer training partition into inner train and validation sets.

    Stratification preserves the target ratio within the outer training data.
    The outer held-out test partition is not involved in this function.
    """
    if not 0.0 < validation_size < 1.0:
        raise ClassWeightExperimentError("validation_size must be greater than 0 and less than 1.")
    if outer_train_df.empty:
        raise ClassWeightExperimentError("Outer training partition must not be empty.")

    try:
        _, y = build_xy(outer_train_df)
    except (ValueError, KeyError, ModelTrainingError) as exc:
        raise ClassWeightExperimentError(f"Invalid outer training partition: {exc}") from exc

    if set(y.unique()) != {0, 1}:
        raise ClassWeightExperimentError(
            "Outer training partition must contain both target classes 0 and 1."
        )
    if y.value_counts().min() < 2:
        raise ClassWeightExperimentError(
            "Each target class must contain at least two records for a stratified split."
        )

    indices = np.arange(len(outer_train_df))
    try:
        inner_train_indices, validation_indices = train_test_split(
            indices,
            test_size=validation_size,
            random_state=random_state,
            shuffle=True,
            stratify=y.to_numpy(),
        )
    except ValueError as exc:
        raise ClassWeightExperimentError(f"Unable to create training/validation split: {exc}") from exc

    inner_train_df = outer_train_df.iloc[inner_train_indices].reset_index(drop=True)
    validation_df = outer_train_df.iloc[validation_indices].reset_index(drop=True)

    train_rows = set(inner_train_df["source_row"].astype(int))
    validation_rows = set(validation_df["source_row"].astype(int))
    if train_rows.intersection(validation_rows):
        raise ClassWeightExperimentError("Inner training/validation source_row overlap detected.")

    _, y_inner_train = build_xy(inner_train_df)
    _, y_validation = build_xy(validation_df)
    expected_classes = {0, 1}
    if set(y_inner_train.unique()) != expected_classes or set(y_validation.unique()) != expected_classes:
        raise ClassWeightExperimentError("Both inner partitions must contain target classes 0 and 1.")

    return inner_train_df, validation_df


def _positive_class_scores(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities for target=1."""
    if not hasattr(estimator, "predict_proba"):
        raise ClassWeightExperimentError("Estimator must provide predict_proba.")
    probabilities = estimator.predict_proba(X)
    classes = np.asarray(estimator.classes_)
    positive_indices = np.flatnonzero(classes == 1)
    if len(positive_indices) != 1:
        raise ClassWeightExperimentError("Fitted estimator does not expose positive class target=1.")
    return np.asarray(probabilities[:, int(positive_indices[0])], dtype=float)


def _build_experiment_models(
    class_weight: Literal["none", "balanced"],
    *,
    random_state: int,
    rf_n_estimators: int,
    rf_max_depth: int | None,
    rf_min_samples_leaf: int,
) -> dict[str, Any]:
    """Build the baseline architectures with the requested class weighting."""
    if class_weight not in CLASS_WEIGHT_OPTIONS:
        raise ClassWeightExperimentError(
            f"class_weight must be one of {CLASS_WEIGHT_OPTIONS}; received {class_weight!r}."
        )

    models = build_baseline_models(
        random_state=random_state,
        rf_n_estimators=rf_n_estimators,
        rf_max_depth=rf_max_depth,
        rf_min_samples_leaf=rf_min_samples_leaf,
    )
    sklearn_weight = None if class_weight == "none" else "balanced"
    models["logistic_regression"].set_params(classifier__class_weight=sklearn_weight)
    models["random_forest"].set_params(class_weight=sklearn_weight)
    return models


def run_class_weight_experiment(
    *,
    splits_dir: str | Path = "data/processed/splits",
    results_dir: str | Path = "data/processed/model_training/class_weight_experiment",
    validation_size: float = 0.20,
    random_state: int = DEFAULT_RANDOM_STATE,
    rf_n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
    rf_max_depth: int | None = DEFAULT_RF_MAX_DEPTH,
    rf_min_samples_leaf: int = DEFAULT_RF_MIN_SAMPLES_LEAF,
) -> dict[str, Any]:
    """Compare unweighted and balanced models using only outer training data.

    This function deliberately loads only ``train.csv`` for each scenario.
    It never reads ``test.csv``, creates no model artifacts, and does not tune
    decision thresholds. All validation metrics use the default 0.5 threshold.
    """
    if not 0.0 < validation_size < 1.0:
        raise ClassWeightExperimentError("validation_size must be greater than 0 and less than 1.")

    splits_root = Path(splits_dir)
    output_root = Path(results_dir)
    all_results: list[dict[str, Any]] = []
    scenario_summaries: dict[str, Any] = {}

    for scenario in EXPECTED_SCENARIOS:
        train_path = splits_root / scenario / "train.csv"
        if not train_path.is_file():
            raise FileNotFoundError(f"Missing outer training split for {scenario}: {train_path}")

        LOGGER.info("Loading outer training partition for %s.", scenario)
        outer_train_df = pd.read_csv(train_path, dtype={"source_label": "string"})
        inner_train_df, validation_df = create_training_validation_split(
            outer_train_df,
            validation_size=validation_size,
            random_state=random_state,
        )
        X_inner_train, y_inner_train = build_xy(inner_train_df)
        X_validation, y_validation = build_xy(validation_df)

        LOGGER.info(
            "%s: outer_train=%d, inner_train=%d, validation=%d, features=%d, "
            "inner_train_targets=%s, validation_targets=%s",
            scenario,
            len(outer_train_df),
            len(inner_train_df),
            len(validation_df),
            len(FEATURE_COLUMNS),
            y_inner_train.value_counts().sort_index().to_dict(),
            y_validation.value_counts().sort_index().to_dict(),
        )

        scenario_results: list[dict[str, Any]] = []
        for class_weight in CLASS_WEIGHT_OPTIONS:
            models = _build_experiment_models(
                class_weight,
                random_state=random_state,
                rf_n_estimators=rf_n_estimators,
                rf_max_depth=rf_max_depth,
                rf_min_samples_leaf=rf_min_samples_leaf,
            )
            for model_name, estimator in models.items():
                LOGGER.info("Training %s / %s / class_weight=%s.", scenario, model_name, class_weight)
                estimator.fit(X_inner_train, y_inner_train)
                y_pred = estimator.predict(X_validation)
                y_score = _positive_class_scores(estimator, X_validation)
                metrics = calculate_binary_metrics(y_validation, y_pred, y_score)

                result: dict[str, Any] = {
                    "scenario": scenario,
                    "model": model_name,
                    "class_weight": class_weight,
                    "outer_training_records": int(len(outer_train_df)),
                    "inner_train_records": int(len(inner_train_df)),
                    "validation_records": int(len(validation_df)),
                    "feature_count": int(len(FEATURE_COLUMNS)),
                    "validation_threshold": 0.5,
                    "metrics": metrics,
                }
                scenario_results.append(result)
                all_results.append(result)
                LOGGER.info(
                    "%s / %s / %s: precision=%.4f, recall=%.4f, f1=%.4f, "
                    "balanced_accuracy=%.4f, fn=%d, fp=%d",
                    scenario,
                    model_name,
                    class_weight,
                    metrics["precision_malicious"],
                    metrics["recall_malicious"],
                    metrics["f1_malicious"],
                    metrics["balanced_accuracy"],
                    metrics["confusion_matrix"]["fn"],
                    metrics["confusion_matrix"]["fp"],
                )
                del estimator

            del models

        scenario_summaries[scenario] = {
            "outer_training_records": int(len(outer_train_df)),
            "inner_train_records": int(len(inner_train_df)),
            "validation_records": int(len(validation_df)),
            "inner_train_target_counts": {
                str(int(k)): int(v) for k, v in y_inner_train.value_counts().sort_index().items()
            },
            "validation_target_counts": {
                str(int(k)): int(v) for k, v in y_validation.value_counts().sort_index().items()
            },
            "model_results": scenario_results,
        }
        del outer_train_df, inner_train_df, validation_df, X_inner_train, y_inner_train
        del X_validation, y_validation

    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for result in all_results:
        metrics = result["metrics"]
        cm = metrics["confusion_matrix"]
        rows.append(
            {
                "scenario": result["scenario"],
                "model": result["model"],
                "class_weight": result["class_weight"],
                "outer_training_records": result["outer_training_records"],
                "inner_train_records": result["inner_train_records"],
                "validation_records": result["validation_records"],
                "feature_count": result["feature_count"],
                "validation_threshold": result["validation_threshold"],
                "accuracy": metrics["accuracy"],
                "precision_malicious": metrics["precision_malicious"],
                "recall_malicious": metrics["recall_malicious"],
                "f1_malicious": metrics["f1_malicious"],
                "specificity_benign": metrics["specificity_benign"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "roc_auc": metrics["roc_auc"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
                "tn": cm["tn"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tp": cm["tp"],
            }
        )

    metrics_path = output_root / "validation_metrics.csv"
    summary_path = output_root / "class_weight_summary.json"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)

    summary: dict[str, Any] = {
        "experiment": "class_weight_comparison",
        "class_weight_options": list(CLASS_WEIGHT_OPTIONS),
        "validation_size": float(validation_size),
        "random_state": int(random_state),
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_count": int(len(FEATURE_COLUMNS)),
        "model_configurations": {
            "logistic_regression": {
                "scaler": "StandardScaler fitted on inner training partition only",
                "solver": "lbfgs",
                "max_iter": 2000,
                "C": 1.0,
                "class_weight_options": [None, "balanced"],
            },
            "random_forest": {
                "n_estimators": int(rf_n_estimators),
                "max_depth": rf_max_depth,
                "min_samples_leaf": int(rf_min_samples_leaf),
                "max_features": "sqrt",
                "class_weight_options": [None, "balanced"],
                "random_state": int(random_state),
                "n_jobs": -1,
            },
        },
        "evaluation_policy": {
            "outer_test_files_read": False,
            "outer_test_data_used_for_fitting_or_selection": False,
            "validation_created_from_outer_training_only": True,
            "validation_stratified_by": "target",
            "threshold_tuning_performed": False,
            "validation_threshold": 0.5,
            "model_artifacts_saved": False,
        },
        "scenarios": scenario_summaries,
        "outputs": {
            "metrics_csv": str(metrics_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    LOGGER.info("Class-weight experiment completed for %d model/scenario/weight combinations.", len(rows))
    LOGGER.info("Validation metrics: %s", metrics_path)
    LOGGER.info("Summary JSON: %s", summary_path)
    return summary
