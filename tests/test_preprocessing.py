import pandas as pd
import pytest

from malicious_url_detector.data.preprocessing import (
    PreprocessingError,
    preprocess_dataframe,
    validate_cleaned_dataframe,
)


def test_trims_outer_whitespace_deduplicates_and_maps_labels():
    source = pd.DataFrame(
        {
            "url": [
                " https://benign.example ",
                "https://benign.example",
                "https://phish.example",
                " https://phish.example ",
                "http://malware.example",
            ],
            "type": ["legitimate", "legitimate", "phishing", "phishing", "malware"],
        }
    )

    cleaned, summary, conflict_report = preprocess_dataframe(
        source,
        region_split_row=None,
    )

    assert len(cleaned) == 3
    assert cleaned["url"].is_unique
    assert cleaned.loc[0, "url"] == "https://benign.example"
    assert cleaned.loc[0, "source_row"] == 0  # first occurrence is kept
    assert cleaned["target"].tolist() == [0, 1, 1]
    assert summary["outer_whitespace_records_trimmed"] == 2
    assert summary["same_label_duplicate_occurrences_removed"] == 2
    assert summary["output_source_label_counts"] == {
        "legitimate": 1,
        "malware": 1,
        "phishing": 1,
    }
    assert conflict_report.empty
    validate_cleaned_dataframe(cleaned)


def test_removes_all_records_from_conflicting_url_group():
    source = pd.DataFrame(
        {
            "url": [
                "https://conflict.example",
                " https://conflict.example ",
                "https://keep.example",
            ],
            "type": ["legitimate", "phishing", "legitimate"],
        }
    )

    cleaned, summary, conflict_report = preprocess_dataframe(
        source,
        region_split_row=None,
    )

    assert cleaned["url"].tolist() == ["https://keep.example"]
    assert summary["conflicting_url_groups"] == 1
    assert summary["conflicting_records_removed"] == 2
    assert len(conflict_report) == 1
    assert "url_hash" in conflict_report.columns
    assert "url" not in conflict_report.columns
    assert "conflict.example" not in conflict_report.to_string()


def test_rejects_unexpected_labels():
    source = pd.DataFrame(
        {"url": ["https://example.test"], "type": ["unknown_label"]}
    )

    with pytest.raises(PreprocessingError, match="Unexpected source labels"):
        preprocess_dataframe(source, region_split_row=None)


def test_rejects_empty_url():
    source = pd.DataFrame(
        {"url": ["   "], "type": ["legitimate"]}
    )

    with pytest.raises(PreprocessingError, match="missing or empty URLs"):
        preprocess_dataframe(source, region_split_row=None)


def test_rejects_empty_label():
    source = pd.DataFrame(
        {"url": ["https://example.test"], "type": [""]}
    )

    with pytest.raises(PreprocessingError, match="missing or empty labels"):
        preprocess_dataframe(source, region_split_row=None)


def test_does_not_rewrite_internal_whitespace_or_scheme():
    source = pd.DataFrame(
        {
            "url": ["  example.test/path with space  ", "www.example.test/path"],
            "type": ["legitimate", "phishing"],
        }
    )

    cleaned, _, _ = preprocess_dataframe(source, region_split_row=None)

    assert cleaned["url"].tolist() == [
        "example.test/path with space",
        "www.example.test/path",
    ]


def test_reports_cross_region_duplicates_without_changing_cleaning():
    source = pd.DataFrame(
        {
            "url": [
                "https://repeat.example",
                "https://other.example",
                "https://repeat.example",
            ],
            "type": ["phishing", "legitimate", "phishing"],
        }
    )

    cleaned, summary, _ = preprocess_dataframe(
        source,
        region_split_row=2,
    )

    assert len(cleaned) == 2
    assert summary["cross_region_duplicate_groups"] == 1
    assert summary["cross_region_duplicate_records"] == 2
    assert summary["cross_region_conflicting_groups"] == 0


def test_run_preprocessing_writes_cleaned_csv_summary_and_safe_conflict_report(tmp_path):
    from malicious_url_detector.data.preprocessing import run_preprocessing

    raw_path = tmp_path / "input.csv"
    output_path = tmp_path / "processed" / "cleaned.csv"
    summary_path = tmp_path / "processed" / "summary.json"
    conflicts_path = tmp_path / "processed" / "conflicts.csv"

    pd.DataFrame(
        {
            "url": [
                " https://duplicate.example ",
                "https://duplicate.example",
                "https://conflict.example",
                "https://conflict.example",
                "https://only.example",
            ],
            "type": ["legitimate", "legitimate", "legitimate", "phishing", "malware"],
        }
    ).to_csv(raw_path, index=False)

    summary = run_preprocessing(
        input_path=raw_path,
        output_path=output_path,
        summary_path=summary_path,
        conflict_report_path=conflicts_path,
        strict_reference_check=False,
        region_split_row=2,
    )

    assert output_path.exists()
    assert summary_path.exists()
    assert conflicts_path.exists()

    written = pd.read_csv(output_path)
    assert written["url"].tolist() == [
        "https://duplicate.example",
        "https://only.example",
    ]
    assert written["target"].tolist() == [0, 1]
    assert summary["output_records"] == 2
    assert summary["conflicting_records_removed"] == 2
