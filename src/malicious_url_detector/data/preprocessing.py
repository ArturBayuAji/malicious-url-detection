"""Reproducible preprocessing for the malicious URL detection project.

The pipeline intentionally performs only the cleaning decisions approved during
Dataset Audit:
- preserve the original URL text in the raw CSV;
- trim outer whitespace for the processed URL;
- remove every record in a URL group with conflicting source labels;
- deduplicate identical trimmed URLs with the same source label;
- map source labels to a binary target.

It does NOT parse, rewrite, lowercase, percent-decode, or otherwise normalize
URL components. URL feature extraction is a separate pipeline stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger("malicious_url_detector.preprocessing")

EXPECTED_LABELS = {"legitimate", "defacement", "phishing", "malware"}
LABEL_TO_TARGET = {
    "legitimate": 0,  # benign
    "defacement": 1,  # malicious
    "phishing": 1,    # malicious
    "malware": 1,     # malicious
}
TARGET_TO_LABEL = {0: "benign", 1: "malicious"}

# These are the reference results observed during the 14-cell dataset audit.
# A mismatch is a signal to stop and investigate the input file or audit logic;
# it must not be silently accepted.
REFERENCE_AUDIT: dict[str, Any] = {
    "input_records": 651_191,
    "input_source_label_counts": {
        "legitimate": 428_103,
        "defacement": 96_457,
        "phishing": 94_111,
        "malware": 32_520,
    },
    "outer_whitespace_records_trimmed": 7,
    "unique_url_groups_before_cleaning": 641_119,
    "duplicate_groups_before_cleaning": 2_207,
    "extra_duplicate_occurrences_before_cleaning": 10_072,
    "conflicting_url_groups": 6,
    "conflicting_records_removed": 12,
    "same_label_duplicate_groups": 2_201,
    "same_label_duplicate_occurrences_removed": 10_066,
    "cross_region_duplicate_groups": 13,
    "cross_region_duplicate_records": 26,
    "cross_region_conflicting_groups": 6,
    "output_records": 641_113,
    "output_source_label_counts": {
        "legitimate": 428_074,
        "defacement": 95_308,
        "phishing": 94_086,
        "malware": 23_645,
    },
    "output_target_counts": {"0": 428_074, "1": 213_039},
}

DEFAULT_INPUT = Path("data/raw/malicious_urls_651191.csv")
DEFAULT_OUTPUT = Path("data/processed/malicious_urls_cleaned.csv")
DEFAULT_SUMMARY = Path("data/processed/preprocessing_summary.json")
DEFAULT_CONFLICT_REPORT = Path("data/processed/conflicting_url_groups.csv")


class PreprocessingError(ValueError):
    """Raised when input data violates an expected preprocessing condition."""


def _sha256_short(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:12]


def _validate_input_schema(df: pd.DataFrame) -> None:
    required = {"url", "type"}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise PreprocessingError(
            "Input CSV must contain columns 'url' and 'type'. "
            f"Missing: {sorted(missing_columns)}; found: {list(df.columns)}"
        )
    if df.empty:
        raise PreprocessingError("Input dataset is empty.")


def _make_duplicate_audits(
    work: pd.DataFrame,
    region_split_row: int | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return conflict groups as a safe hash-only report and duplicate metrics."""
    grouped = work.groupby("url", sort=False, dropna=False)

    group_stats = grouped.agg(
        record_count=("source_label", "size"),
        label_count=("source_label", "nunique"),
        labels=("source_label", lambda values: " | ".join(sorted(set(values)))),
        first_source_row=("source_row", "min"),
        last_source_row=("source_row", "max"),
    )

    duplicate_mask = group_stats["record_count"] > 1
    conflict_mask = group_stats["label_count"] > 1
    same_label_duplicate_mask = duplicate_mask & ~conflict_mask

    duplicate_groups = int(duplicate_mask.sum())
    extra_duplicate_occurrences = int(
        (group_stats.loc[duplicate_mask, "record_count"] - 1).sum()
    )
    conflicting_groups = group_stats.loc[conflict_mask]
    conflicting_records = int(conflicting_groups["record_count"].sum())
    same_label_duplicate_groups = int(same_label_duplicate_mask.sum())
    same_label_duplicate_occurrences = int(
        (group_stats.loc[same_label_duplicate_mask, "record_count"] - 1).sum()
    )

    conflict_report = conflicting_groups.reset_index().rename(columns={"url": "_url"})
    if not conflict_report.empty:
        conflict_report.insert(
            0,
            "url_hash",
            conflict_report["_url"].map(_sha256_short),
        )
        conflict_report = conflict_report.drop(columns=["_url"])
    else:
        conflict_report = pd.DataFrame(
            columns=[
                "url_hash", "record_count", "label_count", "labels",
                "first_source_row", "last_source_row",
            ]
        )

    cross_region_duplicate_groups = 0
    cross_region_duplicate_records = 0
    cross_region_conflicting_groups = 0
    if region_split_row is not None:
        region_by_row = work[["url", "source_row", "source_label"]].copy()
        region_by_row["region"] = region_by_row["source_row"].map(
            lambda row: "early_region" if row < region_split_row else "late_region"
        )
        region_stats = region_by_row.groupby("url", sort=False).agg(
            record_count=("source_row", "size"),
            region_count=("region", "nunique"),
            label_count=("source_label", "nunique"),
        )
        cross_mask = region_stats["region_count"] > 1
        cross_region_duplicate_groups = int(cross_mask.sum())
        cross_region_duplicate_records = int(region_stats.loc[cross_mask, "record_count"].sum())
        cross_region_conflicting_groups = int(
            (cross_mask & (region_stats["label_count"] > 1)).sum()
        )

    metrics = {
        "unique_url_groups_before_cleaning": int(group_stats.shape[0]),
        "duplicate_groups_before_cleaning": duplicate_groups,
        "extra_duplicate_occurrences_before_cleaning": extra_duplicate_occurrences,
        "same_label_duplicate_groups": same_label_duplicate_groups,
        "same_label_duplicate_occurrences_removed": same_label_duplicate_occurrences,
        "conflicting_url_groups": int(conflict_mask.sum()),
        "conflicting_records_removed": conflicting_records,
        "cross_region_duplicate_groups": cross_region_duplicate_groups,
        "cross_region_duplicate_records": cross_region_duplicate_records,
        "cross_region_conflicting_groups": cross_region_conflicting_groups,
    }
    return conflict_report, metrics


def preprocess_dataframe(
    input_df: pd.DataFrame,
    *,
    region_split_row: int | None = 520_330,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Clean an input DataFrame and return (cleaned, summary, conflict_report).

    ``source_row`` is the zero-based row position in the original CSV, excluding
    the header. The first occurrence of a non-conflicting duplicate URL is kept.
    """
    _validate_input_schema(input_df)

    work = input_df[["url", "type"]].copy().reset_index(drop=True)
    work.insert(0, "source_row", range(len(work)))
    work = work.rename(columns={"type": "source_label"})

    # Preserve raw URL text in the source CSV; use a trimmed working URL here.
    work["url_original"] = work["url"].astype("string")
    work["source_label"] = work["source_label"].astype("string")

    missing_url_count = int(work["url_original"].isna().sum())
    empty_url_count = int(
        work["url_original"].fillna("").str.strip().eq("").sum()
    )
    missing_label_count = int(work["source_label"].isna().sum())
    empty_label_count = int(
        work["source_label"].fillna("").str.strip().eq("").sum()
    )

    if missing_url_count or empty_url_count:
        raise PreprocessingError(
            "Found missing or empty URLs: "
            f"missing={missing_url_count}, empty_or_whitespace_only={empty_url_count}. "
            "Resolve these records explicitly; the pipeline will not silently drop them."
        )
    if missing_label_count or empty_label_count:
        raise PreprocessingError(
            "Found missing or empty labels: "
            f"missing={missing_label_count}, empty={empty_label_count}."
        )

    unknown_labels = sorted(set(work["source_label"].dropna().astype(str)) - EXPECTED_LABELS)
    if unknown_labels:
        raise PreprocessingError(
            f"Unexpected source labels: {unknown_labels}. Expected: {sorted(EXPECTED_LABELS)}"
        )

    outer_whitespace_count = int(
        work["url_original"].ne(work["url_original"].str.strip()).sum()
    )
    work["url"] = work["url_original"].str.strip()

    # Audit duplicate and conflict groups before dropping anything.
    conflict_report, duplicate_metrics = _make_duplicate_audits(
        work,
        region_split_row=region_split_row,
    )

    # Remove every record in a URL group with multiple source labels.
    label_counts_per_url = work.groupby("url", sort=False)["source_label"].transform("nunique")
    conflict_rows_mask = label_counts_per_url > 1
    without_conflicts = work.loc[~conflict_rows_mask].copy()

    # All remaining repeated URLs have one consistent label. Keep first occurrence.
    cleaned = without_conflicts.drop_duplicates(subset=["url"], keep="first").copy()

    # Map original source labels to the binary project target.
    cleaned["target"] = cleaned["source_label"].map(LABEL_TO_TARGET).astype("int8")

    # Keep a compact, stable output schema. The raw CSV remains unchanged.
    cleaned = cleaned[["source_row", "url", "source_label", "target"]].reset_index(drop=True)

    input_source_label_counts = {
        str(label): int(count)
        for label, count in work["source_label"].value_counts().sort_index().items()
    }
    input_target_counts = {
        str(int(target)): int(count)
        for target, count in work["source_label"].map(LABEL_TO_TARGET).value_counts().sort_index().items()
    }
    source_label_counts = {
        str(label): int(count)
        for label, count in cleaned["source_label"].value_counts().sort_index().items()
    }
    target_counts = {
        str(int(target)): int(count)
        for target, count in cleaned["target"].value_counts().sort_index().items()
    }

    summary: dict[str, Any] = {
        "input_records": int(len(input_df)),
        "input_source_label_counts": input_source_label_counts,
        "input_target_counts": input_target_counts,
        "missing_url_count": missing_url_count,
        "empty_url_count": empty_url_count,
        "missing_label_count": missing_label_count,
        "empty_label_count": empty_label_count,
        "outer_whitespace_records_trimmed": outer_whitespace_count,
        **duplicate_metrics,
        "output_records": int(len(cleaned)),
        "records_removed_total": int(len(input_df) - len(cleaned)),
        "output_source_label_counts": source_label_counts,
        "output_target_counts": target_counts,
        "target_mapping": {
            "legitimate": {"target": 0, "meaning": "benign"},
            "defacement": {"target": 1, "meaning": "malicious"},
            "phishing": {"target": 1, "meaning": "malicious"},
            "malware": {"target": 1, "meaning": "malicious"},
        },
        "cleaning_policy": [
            "Trim outer whitespace from URL strings only.",
            "Keep the original raw CSV unchanged.",
            "Remove all records belonging to a URL group with conflicting source labels.",
            "For remaining identical trimmed URLs with the same source label, keep the first source occurrence.",
            "Map legitimate to target 0 (benign); map defacement, phishing, and malware to target 1 (malicious).",
            "Do not lowercase URLs, percent-decode, remove internal whitespace, infer a missing scheme, or parse/rewrite URL components in this stage.",
        ],
    }

    validate_cleaned_dataframe(cleaned)
    return cleaned, summary, conflict_report


def validate_cleaned_dataframe(cleaned: pd.DataFrame) -> None:
    """Validate essential invariants of the processed dataset."""
    required = {"source_row", "url", "source_label", "target"}
    missing = required.difference(cleaned.columns)
    if missing:
        raise PreprocessingError(f"Cleaned dataset is missing columns: {sorted(missing)}")
    if cleaned.empty:
        raise PreprocessingError("Cleaned dataset is empty.")
    if cleaned[list(required)].isna().any().any():
        raise PreprocessingError("Cleaned dataset contains missing values.")
    if cleaned["url"].str.strip().ne(cleaned["url"]).any():
        raise PreprocessingError("Cleaned URL column still contains outer whitespace.")
    if cleaned["url"].duplicated().any():
        raise PreprocessingError("Cleaned URL column is not unique.")
    if not set(cleaned["source_label"].unique()).issubset(EXPECTED_LABELS):
        raise PreprocessingError("Cleaned dataset contains an unexpected source label.")
    if not set(cleaned["target"].unique()).issubset({0, 1}):
        raise PreprocessingError("Target column must contain only 0 and 1.")

    expected_targets = cleaned["source_label"].map(LABEL_TO_TARGET).astype("int8")
    if not expected_targets.equals(cleaned["target"].astype("int8")):
        raise PreprocessingError("Target mapping does not match source_label.")


def compare_with_reference(summary: dict[str, Any]) -> dict[str, Any]:
    """Compare actual audit results with the previously observed Cell 1–14 results."""
    checks: dict[str, dict[str, Any]] = {}
    scalar_keys = [
        "input_records",
        "unique_url_groups_before_cleaning",
        "duplicate_groups_before_cleaning",
        "extra_duplicate_occurrences_before_cleaning",
        "outer_whitespace_records_trimmed",
        "same_label_duplicate_groups",
        "conflicting_url_groups",
        "conflicting_records_removed",
        "same_label_duplicate_occurrences_removed",
        "cross_region_duplicate_groups",
        "cross_region_duplicate_records",
        "cross_region_conflicting_groups",
        "output_records",
    ]
    for key in scalar_keys:
        actual = summary.get(key)
        expected = REFERENCE_AUDIT[key]
        checks[key] = {
            "expected": expected,
            "actual": actual,
            "pass": actual == expected,
        }

    for key in ["input_source_label_counts", "output_source_label_counts", "output_target_counts"]:
        expected = REFERENCE_AUDIT[key]
        actual = summary.get(key, {})
        checks[key] = {
            "expected": expected,
            "actual": actual,
            "pass": actual == expected,
        }

    return {
        "status": "PASS" if all(item["pass"] for item in checks.values()) else "REVIEW_REQUIRED",
        "checks": checks,
    }


def run_preprocessing(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    summary_path: Path = DEFAULT_SUMMARY,
    conflict_report_path: Path = DEFAULT_CONFLICT_REPORT,
    *,
    strict_reference_check: bool = True,
    region_split_row: int | None = 520_330,
) -> dict[str, Any]:
    """Read the raw CSV, preprocess it, validate it, and write local outputs."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    summary_path = Path(summary_path)
    conflict_report_path = Path(conflict_report_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path.resolve()}")

    LOGGER.info("Loading raw dataset: %s", input_path)
    raw_df = pd.read_csv(
        input_path,
        usecols=["url", "type"],
        dtype={"url": "string", "type": "string"},
        keep_default_na=False,
    )

    cleaned, summary, conflict_report = preprocess_dataframe(
        raw_df,
        region_split_row=region_split_row,
    )

    reference_comparison = compare_with_reference(summary)
    summary["reference_audit_comparison"] = reference_comparison

    if strict_reference_check and reference_comparison["status"] != "PASS":
        failed = [
            key for key, check in reference_comparison["checks"].items()
            if not check["pass"]
        ]
        raise PreprocessingError(
            "Results differ from the previously audited dataset. "
            "No output files were written. Failed checks: " + ", ".join(failed)
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    conflict_report_path.parent.mkdir(parents=True, exist_ok=True)

    cleaned.to_csv(output_path, index=False)
    conflict_report.to_csv(conflict_report_path, index=False)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    LOGGER.info("Preprocessing completed.")
    LOGGER.info("Input records : %s", f"{summary['input_records']:,}")
    LOGGER.info("Output records: %s", f"{summary['output_records']:,}")
    LOGGER.info("Records removed: %s", f"{summary['records_removed_total']:,}")
    LOGGER.info("Reference audit: %s", reference_comparison["status"])
    LOGGER.info("Cleaned CSV: %s", output_path.resolve())
    LOGGER.info("Summary JSON: %s", summary_path.resolve())
    LOGGER.info("Conflict report (hash-only): %s", conflict_report_path.resolve())

    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess the malicious URL dataset using the audited cleaning policy."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--conflicts", type=Path, default=DEFAULT_CONFLICT_REPORT)
    parser.add_argument(
        "--skip-reference-check",
        action="store_true",
        help="Write outputs even if results differ from the audited reference counts.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    run_preprocessing(
        input_path=args.input,
        output_path=args.output,
        summary_path=args.summary,
        conflict_report_path=args.conflicts,
        strict_reference_check=not args.skip_reference_check,
        region_split_row=520_330,
    )


if __name__ == "__main__":
    main()
