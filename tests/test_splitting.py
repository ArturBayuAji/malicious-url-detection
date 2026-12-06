from __future__ import annotations

import json

import pandas as pd
import pytest

from malicious_url_detector.data.splitting import (
    DataSplitError,
    build_xy,
    create_source_order_holdout,
    create_stratified_random_split,
    run_train_test_split,
)
from malicious_url_detector.features.url_features import FEATURE_COLUMNS, METADATA_COLUMNS


def make_feature_frame(n: int = 120) -> pd.DataFrame:
    """Build a deterministic, URL-free feature table for split tests."""
    targets = [index % 2 for index in range(n)]
    source_labels = ["legitimate" if target == 0 else "phishing" for target in targets]
    data = {
        "source_row": list(range(n)),
        "source_label": source_labels,
        "target": targets,
    }
    for column in FEATURE_COLUMNS:
        data[column] = [index + 1 for index in range(n)] if column == "url_length" else [0] * n
    return pd.DataFrame(data, columns=[*METADATA_COLUMNS, *FEATURE_COLUMNS])


def test_stratified_random_split_is_reproducible_and_conserves_rows():
    frame = make_feature_frame(120)
    train_a, test_a, summary_a = create_stratified_random_split(frame, test_size=0.2, random_state=42)
    train_b, test_b, summary_b = create_stratified_random_split(frame, test_size=0.2, random_state=42)

    assert len(train_a) == 96
    assert len(test_a) == 24
    assert train_a["source_row"].tolist() == train_b["source_row"].tolist()
    assert test_a["source_row"].tolist() == test_b["source_row"].tolist()
    assert summary_a == summary_b
    assert len(set(train_a["source_row"]).intersection(test_a["source_row"])) == 0
    assert len(train_a) + len(test_a) == len(frame)
    assert train_a["target"].value_counts().to_dict() == {0: 48, 1: 48}
    assert test_a["target"].value_counts().to_dict() == {0: 12, 1: 12}


def test_stratified_random_split_rejects_invalid_test_size():
    with pytest.raises(DataSplitError, match="test_size"):
        create_stratified_random_split(make_feature_frame(), test_size=1.0)


def test_source_order_holdout_uses_audited_boundary_and_sorts_rows():
    frame = make_feature_frame(120).sample(frac=1.0, random_state=7).reset_index(drop=True)
    train, test, summary = create_source_order_holdout(frame, cutoff=80)

    assert len(train) == 80
    assert len(test) == 40
    assert train["source_row"].max() < 80
    assert test["source_row"].min() >= 80
    assert train["source_row"].is_monotonic_increasing
    assert test["source_row"].is_monotonic_increasing
    assert summary["settings"]["cutoff_source_row"] == 80
    assert summary["settings"]["source_row_is_zero_based"] is True
    assert summary["source_row_overlap"] == 0


def test_source_order_holdout_rejects_empty_or_single_class_partition():
    frame = make_feature_frame(120)
    with pytest.raises(DataSplitError, match="target classes 0 and 1"):
        create_source_order_holdout(frame, cutoff=1)


def test_build_xy_uses_only_seventeen_features_and_separates_target():
    frame = make_feature_frame(20)
    X, y = build_xy(frame)

    assert X.shape == (20, len(FEATURE_COLUMNS))
    assert X.columns.tolist() == list(FEATURE_COLUMNS)
    assert y.name == "target"
    assert len(y) == 20
    assert "source_row" not in X.columns
    assert "source_label" not in X.columns
    assert "target" not in X.columns


def test_split_rejects_duplicate_source_row():
    frame = make_feature_frame(20)
    frame.loc[1, "source_row"] = frame.loc[0, "source_row"]

    with pytest.raises(DataSplitError, match="source_row must be unique"):
        create_stratified_random_split(frame)


def test_run_train_test_split_writes_both_scenarios(tmp_path):
    frame = make_feature_frame(120)
    input_path = tmp_path / "url_features.csv"
    output_dir = tmp_path / "splits"
    frame.to_csv(input_path, index=False)

    summary = run_train_test_split(
        input_path=input_path,
        output_dir=output_dir,
        test_size=0.2,
        random_state=42,
        source_order_cutoff=80,
    )

    expected_files = [
        output_dir / "stratified_random" / "train.csv",
        output_dir / "stratified_random" / "test.csv",
        output_dir / "stratified_random" / "summary.json",
        output_dir / "source_order_holdout" / "train.csv",
        output_dir / "source_order_holdout" / "test.csv",
        output_dir / "source_order_holdout" / "summary.json",
        output_dir / "split_summary.json",
    ]
    assert all(path.exists() for path in expected_files)

    loaded_train = pd.read_csv(output_dir / "stratified_random" / "train.csv")
    loaded_test = pd.read_csv(output_dir / "stratified_random" / "test.csv")
    assert loaded_train.columns.tolist() == [*METADATA_COLUMNS, *FEATURE_COLUMNS]
    assert "url" not in loaded_train.columns
    assert len(loaded_train) + len(loaded_test) == len(frame)

    saved_summary = json.loads((output_dir / "split_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["input_records"] == 120
    assert saved_summary["feature_count"] == 17
    assert summary["raw_url_in_split_outputs"] is False


def test_split_input_rejects_unexpected_raw_url_column():
    frame = make_feature_frame(20)
    frame["url"] = ["example.invalid"] * len(frame)

    with pytest.raises(DataSplitError, match="schema/order mismatch"):
        create_stratified_random_split(frame)
