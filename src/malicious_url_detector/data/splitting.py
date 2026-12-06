"""Reproducible train-test split strategies for the malicious URL project.

Two evaluation scenarios are produced:
1. Stratified random split: an 80/20 shuffled split preserving binary target
   proportions. This is the primary benchmark split.
2. Source-order holdout: rows before the audited source-row boundary are used
   for training and rows at/after the boundary are held out for testing. This
   is a robustness scenario for source-order/distribution shift, not a temporal
   or future-data evaluation because trustworthy timestamps are unavailable.

Split CSVs retain source_row, source_label, target, and the 17 numeric feature
columns so results can be traced. Model input must still be selected explicitly
through build_xy(); only FEATURE_COLUMNS are included in X.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from malicious_url_detector.features.url_features import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    validate_feature_dataset,
)

LOGGER = logging.getLogger("malicious_url_detector.train_test_split")

DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_STATE = 42
# source_row is zero-based and excludes the raw CSV header.
# Audit split: source_row < 520330 is early; >= 520330 is late.
DEFAULT_SOURCE_ORDER_CUTOFF = 520_330

SPLIT_COLUMNS: tuple[str, ...] = (*METADATA_COLUMNS, *FEATURE_COLUMNS)


class DataSplitError(ValueError):
    """Raised when a feature table cannot be split safely."""


def _validate_input_frame(feature_df: pd.DataFrame) -> None:
    """Validate the exact feature-table contract before splitting."""
    expected = list(SPLIT_COLUMNS)
    actual = list(feature_df.columns)
    if actual != expected:
        missing = [column for column in expected if column not in actual]
        unexpected = [column for column in actual if column not in expected]
        raise DataSplitError(
            "Feature table schema/order mismatch. "
            f"Expected {len(expected)} columns in the documented order; "
            f"missing={missing}, unexpected={unexpected}, actual_order={actual}."
        )

    try:
        validate_feature_dataset(feature_df)
    except ValueError as exc:
        raise DataSplitError(f"Feature table validation failed: {exc}") from exc

    if not pd.api.types.is_integer_dtype(feature_df["source_row"].dtype):
        raise DataSplitError("source_row must use an integer dtype.")
    if feature_df["source_row"].lt(0).any():
        raise DataSplitError("source_row must contain non-negative values.")


def _validate_partition(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    scenario: str,
) -> None:
    """Check split integrity and ensure both binary classes are represented."""
    if train_df.empty or test_df.empty:
        raise DataSplitError(f"{scenario}: train and test partitions must both be non-empty.")

    _validate_input_frame(train_df)
    _validate_input_frame(test_df)

    train_rows = set(train_df["source_row"].astype(int))
    test_rows = set(test_df["source_row"].astype(int))
    overlap = train_rows.intersection(test_rows)
    if overlap:
        raise DataSplitError(
            f"{scenario}: source_row overlap detected between train and test "
            f"({len(overlap)} overlapping rows)."
        )

    expected_classes = {0, 1}
    if set(train_df["target"].astype(int)) != expected_classes:
        raise DataSplitError(f"{scenario}: training partition must contain target classes 0 and 1.")
    if set(test_df["target"].astype(int)) != expected_classes:
        raise DataSplitError(f"{scenario}: test partition must contain target classes 0 and 1.")

    if len(train_df) + len(test_df) == 0:
        raise DataSplitError(f"{scenario}: no records were assigned to the partitions.")


def build_xy(partition_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model input X and target y without metadata leakage.

    X contains exactly the 17 numeric FEATURE_COLUMNS. The metadata columns
    source_row/source_label are excluded, and target is returned separately.
    """
    _validate_input_frame(partition_df)
    X = partition_df.loc[:, list(FEATURE_COLUMNS)].copy()
    y = partition_df.loc[:, "target"].astype("int64").copy()

    if list(X.columns) != list(FEATURE_COLUMNS):
        raise DataSplitError("X contains unexpected columns or an incorrect feature order.")
    if "target" in X.columns or any(
        column in X.columns for column in ("source_row", "source_label")
    ):
        raise DataSplitError("Metadata/target leakage detected in X.")

    return X, y


def _class_counts(values: pd.Series) -> dict[str, int]:
    return {
        str(int(label)): int(count)
        for label, count in values.value_counts().sort_index().items()
    }


def _source_label_counts(values: pd.Series) -> dict[str, int]:
    return {
        str(label): int(count)
        for label, count in values.value_counts().sort_index().items()
    }


def _partition_summary(partition_df: pd.DataFrame) -> dict[str, Any]:
    return {
        "records": int(len(partition_df)),
        "target_counts": _class_counts(partition_df["target"]),
        "source_label_counts": _source_label_counts(partition_df["source_label"]),
        "source_row_min": int(partition_df["source_row"].min()),
        "source_row_max": int(partition_df["source_row"].max()),
    }


def _scenario_summary(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    scenario: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    _validate_partition(train_df, test_df, scenario=scenario)
    return {
        "scenario": scenario,
        "settings": settings,
        "records_total": int(len(train_df) + len(test_df)),
        "feature_count": len(FEATURE_COLUMNS),
        "metadata_columns": list(METADATA_COLUMNS),
        "feature_columns": list(FEATURE_COLUMNS),
        "model_input_columns": list(FEATURE_COLUMNS),
        "target_column": "target",
        "train": _partition_summary(train_df),
        "test": _partition_summary(test_df),
        "source_row_overlap": 0,
        "raw_url_in_split_output": False,
    }


def create_stratified_random_split(
    feature_df: pd.DataFrame,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create a deterministic, shuffled split stratified by binary target."""
    _validate_input_frame(feature_df)

    if not 0.0 < test_size < 1.0:
        raise DataSplitError("test_size must be greater than 0 and less than 1.")
    if feature_df["target"].nunique() != 2:
        raise DataSplitError("Stratified binary split requires both target classes in the input.")

    try:
        train_df, test_df = train_test_split(
            feature_df,
            test_size=test_size,
            random_state=random_state,
            shuffle=True,
            stratify=feature_df["target"],
        )
    except ValueError as exc:
        raise DataSplitError(f"Unable to create stratified random split: {exc}") from exc

    train_df = train_df.loc[:, list(SPLIT_COLUMNS)].reset_index(drop=True)
    test_df = test_df.loc[:, list(SPLIT_COLUMNS)].reset_index(drop=True)
    summary = _scenario_summary(
        train_df,
        test_df,
        scenario="stratified_random",
        settings={
            "test_size": float(test_size),
            "train_size": float(1.0 - test_size),
            "random_state": int(random_state),
            "shuffle": True,
            "stratify_column": "target",
        },
    )
    return train_df, test_df, summary


def create_source_order_holdout(
    feature_df: pd.DataFrame,
    *,
    cutoff: int = DEFAULT_SOURCE_ORDER_CUTOFF,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train on early source rows and test on later source rows.

    The cutoff follows the prior dataset audit: source_row < cutoff is the
    early region; source_row >= cutoff is the late region. This is a
    source-order robustness check, not a temporal split.
    """
    _validate_input_frame(feature_df)
    if not isinstance(cutoff, int) or cutoff <= 0:
        raise DataSplitError("source-order cutoff must be a positive integer.")

    ordered = feature_df.sort_values("source_row", kind="stable").copy()
    train_df = ordered.loc[ordered["source_row"] < cutoff, list(SPLIT_COLUMNS)].reset_index(drop=True)
    test_df = ordered.loc[ordered["source_row"] >= cutoff, list(SPLIT_COLUMNS)].reset_index(drop=True)

    summary = _scenario_summary(
        train_df,
        test_df,
        scenario="source_order_holdout",
        settings={
            "cutoff_source_row": int(cutoff),
            "training_rule": f"source_row < {cutoff}",
            "testing_rule": f"source_row >= {cutoff}",
            "source_row_is_zero_based": True,
            "source_row_excludes_header": True,
            "interpretation": (
                "Source-order/distribution-shift robustness evaluation; "
                "not a temporal or future-data evaluation."
            ),
        },
    )
    return train_df, test_df, summary


def _write_scenario(
    output_dir: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_train_test_split(
    input_path: Path = Path("data/processed/url_features.csv"),
    output_dir: Path = Path("data/processed/splits"),
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    source_order_cutoff: int = DEFAULT_SOURCE_ORDER_CUTOFF,
) -> dict[str, Any]:
    """Load the feature table, create both scenarios, and write local outputs."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {input_path.resolve()}. "
            "Run scripts/run_feature_extraction.py first."
        )

    LOGGER.info("Loading feature dataset: %s", input_path)
    feature_df = pd.read_csv(input_path, dtype={"source_label": "string"})
    _validate_input_frame(feature_df)

    random_train, random_test, random_summary = create_stratified_random_split(
        feature_df,
        test_size=test_size,
        random_state=random_state,
    )
    source_train, source_test, source_summary = create_source_order_holdout(
        feature_df,
        cutoff=source_order_cutoff,
    )

    _write_scenario(
        output_dir / "stratified_random",
        random_train,
        random_test,
        random_summary,
    )
    _write_scenario(
        output_dir / "source_order_holdout",
        source_train,
        source_test,
        source_summary,
    )

    combined_summary = {
        "input_file": input_path.name,
        "input_records": int(len(feature_df)),
        "input_columns": list(feature_df.columns),
        "feature_count": len(FEATURE_COLUMNS),
        "metadata_columns": list(METADATA_COLUMNS),
        "target_column": "target",
        "raw_url_in_split_outputs": False,
        "scenarios": {
            "stratified_random": random_summary,
            "source_order_holdout": source_summary,
        },
        "notes": [
            "The 20-column split files retain 3 metadata columns and 17 numeric features.",
            "Model input X must contain only FEATURE_COLUMNS; target is y.",
            "source_row and source_label are metadata and must never enter X.",
            "The random split is the primary benchmark scenario.",
            "The source-order holdout is a robustness scenario based on the audited source-row boundary.",
            "Source order is not a timestamp and must not be described as a temporal/future split.",
            "Keep the test partitions untouched during model fitting and tuning.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_summary.json").write_text(
        json.dumps(combined_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    LOGGER.info("Train-test split completed.")
    LOGGER.info("Input records: %s", f"{len(feature_df):,}")
    LOGGER.info(
        "Stratified random: train=%s, test=%s",
        f"{len(random_train):,}",
        f"{len(random_test):,}",
    )
    LOGGER.info(
        "Source-order holdout: train=%s, test=%s (cutoff=%s)",
        f"{len(source_train):,}",
        f"{len(source_test):,}",
        f"{source_order_cutoff:,}",
    )
    LOGGER.info("Split output directory: %s", output_dir.resolve())
    LOGGER.info("Summary JSON: %s", (output_dir / "split_summary.json").resolve())
    return combined_summary
