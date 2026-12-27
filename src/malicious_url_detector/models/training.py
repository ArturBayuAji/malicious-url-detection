"""Baseline model training and evaluation for malicious URL classification.

The module trains Logistic Regression and Random Forest on the two prepared
split scenarios. It uses only FEATURE_COLUMNS as X and target as y. Metadata
columns are never passed to estimators.

Logistic Regression scaling is contained inside a Pipeline, so StandardScaler
is fitted only on the training partition. The held-out test partition is used
only for final evaluation, not for fitting or model selection.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from malicious_url_detector.data.splitting import build_xy
from malicious_url_detector.features.url_features import FEATURE_COLUMNS

LOGGER = logging.getLogger("malicious_url_detector.model_training")

DEFAULT_RANDOM_STATE = 42
DEFAULT_RF_N_ESTIMATORS = 100
DEFAULT_RF_MAX_DEPTH = 20
DEFAULT_RF_MIN_SAMPLES_LEAF = 2
EXPECTED_SCENARIOS = ("stratified_random", "source_order_holdout")


class ModelTrainingError(ValueError):
    """Raised when split data or model-training configuration is invalid."""


def build_baseline_models(
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
    rf_n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
    rf_max_depth: int | None = DEFAULT_RF_MAX_DEPTH,
    rf_min_samples_leaf: int = DEFAULT_RF_MIN_SAMPLES_LEAF,
) -> dict[str, Any]:
    """Create reproducible, unweighted baseline classifiers.

    Logistic Regression uses StandardScaler inside its Pipeline. Random Forest
    does not require feature scaling. Class weighting is intentionally disabled
    for this first baseline so later class-weight experiments can be compared
    against an unweighted reference.
    """
    if rf_n_estimators < 1:
        raise ModelTrainingError("rf_n_estimators must be at least 1.")
    if rf_max_depth is not None and rf_max_depth < 1:
        raise ModelTrainingError("rf_max_depth must be None or at least 1.")
    if rf_min_samples_leaf < 1:
        raise ModelTrainingError("rf_min_samples_leaf must be at least 1.")

    logistic_regression = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    solver="lbfgs",
                    max_iter=2_000,
                    C=1.0,
                    class_weight=None,
                ),
            ),
        ]
    )

    random_forest = RandomForestClassifier(
        n_estimators=rf_n_estimators,
        max_depth=rf_max_depth,
        min_samples_leaf=rf_min_samples_leaf,
        max_features="sqrt",
        class_weight=None,
        random_state=random_state,
        n_jobs=-1,
    )

    return {
        "logistic_regression": logistic_regression,
        "random_forest": random_forest,
    }


def _validate_split_pair(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    scenario: str,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Validate split integrity and return clean X/y partitions."""
    if train_df.empty or test_df.empty:
        raise ModelTrainingError(f"{scenario}: train and test partitions must not be empty.")

    try:
        X_train, y_train = build_xy(train_df)
        X_test, y_test = build_xy(test_df)
    except (ValueError, KeyError) as exc:
        raise ModelTrainingError(f"{scenario}: invalid split schema or values: {exc}") from exc

    if list(X_train.columns) != list(FEATURE_COLUMNS):
        raise ModelTrainingError("Training X does not contain the exact feature schema.")
    if list(X_test.columns) != list(FEATURE_COLUMNS):
        raise ModelTrainingError("Testing X does not contain the exact feature schema.")
    if list(X_train.columns) != list(X_test.columns):
        raise ModelTrainingError("Training and testing feature columns do not match.")

    train_rows = set(train_df["source_row"].astype(int))
    test_rows = set(test_df["source_row"].astype(int))
    overlap = train_rows.intersection(test_rows)
    if overlap:
        raise ModelTrainingError(
            f"{scenario}: train/test source_row overlap detected ({len(overlap)} rows)."
        )

    expected_classes = {0, 1}
    if set(y_train.astype(int).unique()) != expected_classes:
        raise ModelTrainingError(f"{scenario}: training partition must contain target 0 and 1.")
    if set(y_test.astype(int).unique()) != expected_classes:
        raise ModelTrainingError(f"{scenario}: testing partition must contain target 0 and 1.")

    # Explicitly reject accidental leakage even if build_xy is changed later.
    forbidden = {"target", "source_row", "source_label", "url"}
    if forbidden.intersection(X_train.columns) or forbidden.intersection(X_test.columns):
        raise ModelTrainingError("Metadata, target, or raw URL leaked into model features.")

    return X_train, y_train, X_test, y_test


def calculate_binary_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Calculate binary classification metrics with malicious (1) as positive."""
    labels = [0, 1]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    false_positive_rate = float(fp / (fp + tn)) if (fp + tn) else 0.0
    false_negative_rate = float(fn / (fn + tp)) if (fn + tp) else 0.0

    scores = np.asarray(y_score, dtype=float)
    if scores.ndim != 1 or len(scores) != len(y_true):
        raise ModelTrainingError("y_score must be a one-dimensional score for every test row.")
    if not np.isfinite(scores).all():
        raise ModelTrainingError("y_score contains non-finite values.")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_malicious": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_malicious": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_malicious": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity_benign": specificity,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "confusion_matrix": {
            "labels": ["benign_0", "malicious_1"],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def _positive_class_scores(estimator: Any, X_test: pd.DataFrame) -> np.ndarray:
    """Return probability/decision scores for positive class target=1."""
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(X_test)
        classes = np.asarray(estimator.classes_)
        positive_indices = np.flatnonzero(classes == 1)
        if len(positive_indices) != 1:
            raise ModelTrainingError("Fitted estimator does not expose positive class target=1.")
        return np.asarray(probabilities[:, int(positive_indices[0])], dtype=float)

    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X_test), dtype=float)

    raise ModelTrainingError("Estimator must expose predict_proba or decision_function for ROC-AUC.")


def train_evaluate_one_model(
    estimator: Any,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    scenario: str,
    model_name: str,
) -> tuple[Any, dict[str, Any]]:
    """Fit one model on training data and evaluate once on held-out test data."""
    X_train, y_train, X_test, y_test = _validate_split_pair(
        train_df, test_df, scenario=scenario
    )

    estimator.fit(X_train, y_train)
    y_pred = estimator.predict(X_test)
    y_score = _positive_class_scores(estimator, X_test)
    metrics = calculate_binary_metrics(y_test, y_pred, y_score)

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["benign", "malicious"],
        output_dict=True,
        zero_division=0,
    )

    result: dict[str, Any] = {
        "scenario": scenario,
        "model": model_name,
        "train_records": int(len(train_df)),
        "test_records": int(len(test_df)),
        "feature_count": int(len(FEATURE_COLUMNS)),
        "positive_class": "malicious (target=1)",
        "prediction_threshold": 0.5,
        "metrics": metrics,
        "classification_report": report,
    }
    return estimator, result


def run_model_training(
    *,
    splits_dir: str | Path = "data/processed/splits",
    model_dir: str | Path = "artifacts/models",
    results_dir: str | Path = "data/processed/model_training",
    random_state: int = DEFAULT_RANDOM_STATE,
    rf_n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
    rf_max_depth: int | None = DEFAULT_RF_MAX_DEPTH,
    rf_min_samples_leaf: int = DEFAULT_RF_MIN_SAMPLES_LEAF,
) -> dict[str, Any]:
    """Train/evaluate both baseline models on both saved split scenarios.

    The test partitions are not used during fitting. This is a baseline run;
    no hyperparameter search or threshold tuning is performed here.
    """
    splits_root = Path(splits_dir)
    model_root = Path(model_dir)
    results_root = Path(results_dir)

    all_results: list[dict[str, Any]] = []
    scenario_summaries: dict[str, Any] = {}

    for scenario in EXPECTED_SCENARIOS:
        scenario_dir = splits_root / scenario
        train_path = scenario_dir / "train.csv"
        test_path = scenario_dir / "test.csv"
        if not train_path.is_file() or not test_path.is_file():
            raise FileNotFoundError(
                f"Missing split files for {scenario}: expected {train_path} and {test_path}."
            )

        LOGGER.info("Loading %s split files.", scenario)
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        # Validate once before training either model.
        X_train, y_train, X_test, y_test = _validate_split_pair(
            train_df, test_df, scenario=scenario
        )
        LOGGER.info(
            "%s: train=%s, test=%s, features=%s, train targets=%s, test targets=%s",
            scenario,
            len(train_df),
            len(test_df),
            X_train.shape[1],
            y_train.value_counts().sort_index().to_dict(),
            y_test.value_counts().sort_index().to_dict(),
        )
        # Release validation copies before each estimator creates its own X/y
        # matrices. The real split contains hundreds of thousands of rows.
        del X_train, y_train, X_test, y_test

        models = build_baseline_models(
            random_state=random_state,
            rf_n_estimators=rf_n_estimators,
            rf_max_depth=rf_max_depth,
            rf_min_samples_leaf=rf_min_samples_leaf,
        )
        scenario_results: list[dict[str, Any]] = []
        scenario_model_dir = model_root / scenario
        scenario_model_dir.mkdir(parents=True, exist_ok=True)

        for model_name, estimator in models.items():
            LOGGER.info("Training %s on %s.", model_name, scenario)
            fitted_model, result = train_evaluate_one_model(
                estimator,
                train_df,
                test_df,
                scenario=scenario,
                model_name=model_name,
            )
            model_path = scenario_model_dir / f"{model_name}.joblib"
            joblib.dump(fitted_model, model_path)
            result["model_artifact"] = str(model_path)
            scenario_results.append(result)
            all_results.append(result)

            metrics = result["metrics"]
            LOGGER.info(
                "%s / %s: accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f, roc_auc=%.4f",
                scenario,
                model_name,
                metrics["accuracy"],
                metrics["precision_malicious"],
                metrics["recall_malicious"],
                metrics["f1_malicious"],
                metrics["roc_auc"],
            )

        scenario_summaries[scenario] = {
            "train_records": int(len(train_df)),
            "test_records": int(len(test_df)),
            "feature_count": int(len(FEATURE_COLUMNS)),
            "model_results": scenario_results,
        }

    results_root.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, Any]] = []
    for result in all_results:
        metrics = result["metrics"]
        cm = metrics["confusion_matrix"]
        metrics_rows.append(
            {
                "scenario": result["scenario"],
                "model": result["model"],
                "train_records": result["train_records"],
                "test_records": result["test_records"],
                "feature_count": result["feature_count"],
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

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(results_root / "metrics.csv", index=False)

    summary: dict[str, Any] = {
        "random_state": int(random_state),
        "positive_class": "malicious (target=1)",
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_count": int(len(FEATURE_COLUMNS)),
        "model_configurations": {
            "logistic_regression": {
                "scaler": "StandardScaler fitted inside Pipeline on training data only",
                "solver": "lbfgs",
                "max_iter": 2000,
                "C": 1.0,
                "class_weight": None,
            },
            "random_forest": {
                "n_estimators": int(rf_n_estimators),
                "max_depth": rf_max_depth,
                "min_samples_leaf": int(rf_min_samples_leaf),
                "max_features": "sqrt",
                "class_weight": None,
                "random_state": int(random_state),
                "n_jobs": -1,
            },
        },
        "evaluation_policy": {
            "test_data_used_for_fitting": False,
            "hyperparameter_tuning_performed": False,
            "threshold_tuning_performed": False,
            "prediction_threshold": 0.5,
            "positive_class": 1,
            "positive_class_name": "malicious",
        },
        "scenarios": scenario_summaries,
    }
    (results_root / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    LOGGER.info("Model training completed for %d model/scenario combinations.", len(all_results))
    LOGGER.info("Metrics CSV: %s", results_root / "metrics.csv")
    LOGGER.info("Training summary: %s", results_root / "training_summary.json")
    LOGGER.info("Model artifacts: %s", model_root)

    return summary
