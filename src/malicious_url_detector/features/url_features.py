"""Deterministic URL feature extraction shared by training and application.

The extractor follows the URL parsing conventions used during dataset audit:
- trim outer whitespace before measuring URL length;
- identify an explicit scheme only when it is written as ``scheme://``;
- prepend a parsing-only authority marker to scheme-less URLs so hostname,
  path, query, and fragment can still be inspected;
- never infer HTTP/HTTPS as an observed scheme for scheme-less URLs;
- report parser errors and invalid ports as separate numeric features;
- do not lowercase, percent-decode, or otherwise rewrite the URL.

All output columns are numeric. The raw URL is not returned as a feature.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

# Keep this tuple as the single source of truth for model input columns.
# Do not include source_row, source_label, target, or the original URL here.
FEATURE_COLUMNS: tuple[str, ...] = (
    "url_length",
    "has_explicit_scheme",
    "is_http",
    "is_https",
    "scheme_other",
    "hostname_length",
    "has_host",
    "is_ip_address",
    "path_length",
    "query_length",
    "has_query",
    "fragment_length",
    "has_fragment",
    "has_internal_whitespace",
    "has_non_ascii",
    "parse_error",
    "invalid_port",
)

METADATA_COLUMNS: tuple[str, ...] = ("source_row", "source_label", "target")
CLEANED_REQUIRED_COLUMNS = set(METADATA_COLUMNS) | {"url"}
SOURCE_LABEL_TO_TARGET = {
    "legitimate": 0,
    "defacement": 1,
    "phishing": 1,
    "malware": 1,
}
EXPLICIT_SCHEME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


class URLFeatureExtractionError(ValueError):
    """Raised when a URL input cannot be meaningfully processed."""


def _empty_feature_record(url_length: int) -> dict[str, int]:
    """Create a complete numeric feature row with conservative defaults."""
    return {column: 0 for column in FEATURE_COLUMNS} | {"url_length": url_length}


def extract_url_features(url: str) -> dict[str, int]:
    """Extract deterministic numeric features from one URL string.

    Outer whitespace is stripped to match the cleaned training dataset. Internal
    whitespace is retained and flagged. Parsing failures do not raise: the row
    remains usable with ``parse_error=1`` and unavailable components set to 0.
    Invalid ports are reported independently with ``invalid_port=1``.

    Raises:
        URLFeatureExtractionError: if ``url`` is not a string or is empty after
            trimming outer whitespace.
    """
    if not isinstance(url, str):
        raise URLFeatureExtractionError(
            f"URL must be a string; received {type(url).__name__}."
        )

    cleaned_url = url.strip()
    if not cleaned_url:
        raise URLFeatureExtractionError("URL must not be empty or whitespace-only.")

    features = _empty_feature_record(len(cleaned_url))
    features["has_internal_whitespace"] = int(any(ch.isspace() for ch in cleaned_url))
    features["has_non_ascii"] = int(any(ord(ch) > 127 for ch in cleaned_url))

    explicit_scheme_match = EXPLICIT_SCHEME_PATTERN.match(cleaned_url)
    has_explicit_scheme = explicit_scheme_match is not None
    features["has_explicit_scheme"] = int(has_explicit_scheme)

    # Do not infer a scheme for scheme-less URLs. The prefix below exists only
    # to make urlsplit interpret the first component as an authority/hostname.
    if cleaned_url.startswith("//"):
        parse_input = "http:" + cleaned_url
    elif has_explicit_scheme:
        parse_input = cleaned_url
    else:
        parse_input = "//" + cleaned_url.lstrip("/")

    try:
        parsed = urlsplit(parse_input)
        hostname = parsed.hostname
    except ValueError:
        # This includes malformed bracketed IP literals such as invalid IPv6
        # authority syntax. It is intentionally distinct from invalid ports.
        features["parse_error"] = 1
        return features

    observed_scheme = parsed.scheme.lower() if has_explicit_scheme else ""
    features["is_http"] = int(observed_scheme == "http")
    features["is_https"] = int(observed_scheme == "https")
    features["scheme_other"] = int(
        has_explicit_scheme and observed_scheme not in {"http", "https"}
    )

    if hostname:
        features["has_host"] = 1
        features["hostname_length"] = len(hostname)
        try:
            ipaddress.ip_address(hostname)
            features["is_ip_address"] = 1
        except ValueError:
            features["is_ip_address"] = 0

    features["path_length"] = len(parsed.path)
    features["query_length"] = len(parsed.query)
    features["has_query"] = int(len(parsed.query) > 0)
    features["fragment_length"] = len(parsed.fragment)
    features["has_fragment"] = int(len(parsed.fragment) > 0)

    try:
        # Accessing .port performs validation. None is acceptable when no port
        # is explicitly supplied; ValueError means malformed/out-of-range.
        parsed.port
    except ValueError:
        features["invalid_port"] = 1

    return features


def extract_features_dataframe(urls: Iterable[str] | pd.Series) -> pd.DataFrame:
    """Extract a numeric feature DataFrame from an iterable/Series of URLs.

    If ``urls`` is a pandas Series, its index is preserved. The returned
    DataFrame contains only ``FEATURE_COLUMNS`` and never includes raw URLs.
    """
    if isinstance(urls, pd.Series):
        values = urls.tolist()
        index = urls.index
    else:
        values = list(urls)
        index = None

    records = [extract_url_features(value) for value in values]
    result = pd.DataFrame.from_records(
        records,
        columns=FEATURE_COLUMNS,
        index=index,
    )

    # Use fixed-width integers: these are counts or binary indicators.
    return result.astype("int64")


def build_feature_dataset(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build a feature table while keeping identifiers/labels as metadata.

    The result has metadata columns first, followed by the numeric features.
    Model training must select ``FEATURE_COLUMNS`` explicitly; metadata columns
    must never be included in X.
    """
    missing = CLEANED_REQUIRED_COLUMNS.difference(cleaned_df.columns)
    if missing:
        raise URLFeatureExtractionError(
            f"Cleaned dataset is missing required columns: {sorted(missing)}"
        )
    if cleaned_df.empty:
        raise URLFeatureExtractionError("Cleaned dataset is empty.")

    metadata = cleaned_df.loc[:, list(METADATA_COLUMNS)].reset_index(drop=True).copy()
    feature_frame = extract_features_dataframe(
        cleaned_df["url"].reset_index(drop=True)
    )
    result = pd.concat([metadata, feature_frame], axis=1)

    validate_feature_dataset(result)
    return result


def validate_feature_dataset(feature_df: pd.DataFrame) -> None:
    """Validate feature-table schema, types, values, and metadata separation."""
    required = set(METADATA_COLUMNS) | set(FEATURE_COLUMNS)
    missing = required.difference(feature_df.columns)
    if missing:
        raise URLFeatureExtractionError(
            f"Feature dataset is missing columns: {sorted(missing)}"
        )
    if feature_df.empty:
        raise URLFeatureExtractionError("Feature dataset is empty.")
    if feature_df[list(required)].isna().any().any():
        raise URLFeatureExtractionError("Feature dataset contains missing values.")

    if not feature_df["source_row"].is_unique:
        raise URLFeatureExtractionError("source_row must be unique.")
    if not feature_df["target"].isin([0, 1]).all():
        raise URLFeatureExtractionError("target must contain only 0 and 1.")

    numeric = feature_df.loc[:, FEATURE_COLUMNS]
    if not all(pd.api.types.is_integer_dtype(dtype) for dtype in numeric.dtypes):
        raise URLFeatureExtractionError("All extracted features must have integer dtypes.")
    if not all(numeric[column].ge(0).all() for column in FEATURE_COLUMNS):
        raise URLFeatureExtractionError("Feature values must be non-negative.")

    binary_columns = (
        "has_explicit_scheme",
        "is_http",
        "is_https",
        "scheme_other",
        "has_host",
        "is_ip_address",
        "has_query",
        "has_fragment",
        "has_internal_whitespace",
        "has_non_ascii",
        "parse_error",
        "invalid_port",
    )
    for column in binary_columns:
        if not numeric[column].isin([0, 1]).all():
            raise URLFeatureExtractionError(
                f"Binary feature {column!r} contains values outside 0/1."
            )

    source_labels = feature_df["source_label"].astype(str)
    expected_target = source_labels.map(SOURCE_LABEL_TO_TARGET)
    if expected_target.isna().any():
        unexpected = sorted(set(source_labels[expected_target.isna()]))
        raise URLFeatureExtractionError(
            f"Unexpected source_label in feature dataset: {unexpected}"
        )
    if not expected_target.astype("int64").equals(
        feature_df["target"].astype("int64").reset_index(drop=True)
    ):
        raise URLFeatureExtractionError(
            "target values do not match the source_label mapping."
        )

    # Prevent accidental target/metadata leakage into the feature schema.
    if any(column not in FEATURE_COLUMNS for column in numeric.columns):
        raise URLFeatureExtractionError("Unexpected non-feature column in X schema.")


def build_feature_summary(feature_df: pd.DataFrame) -> dict[str, Any]:
    """Return dataset-level counts useful for a reproducible run report."""
    validate_feature_dataset(feature_df)
    return {
        "records": int(len(feature_df)),
        "metadata_columns": list(METADATA_COLUMNS),
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_count": len(FEATURE_COLUMNS),
        "target_counts": {
            str(int(label)): int(count)
            for label, count in feature_df["target"].value_counts().sort_index().items()
        },
        "source_label_counts": {
            str(label): int(count)
            for label, count in feature_df["source_label"].value_counts().sort_index().items()
        },
        "feature_flags": {
            name: int(feature_df[name].sum())
            for name in (
                "has_explicit_scheme",
                "is_http",
                "is_https",
                "scheme_other",
                "has_host",
                "is_ip_address",
                "has_query",
                "has_fragment",
                "has_internal_whitespace",
                "has_non_ascii",
                "parse_error",
                "invalid_port",
            )
        },
        "url_length": {
            "mean": float(feature_df["url_length"].mean()),
            "std": float(feature_df["url_length"].std()),
            "median": float(feature_df["url_length"].median()),
            "p95": float(feature_df["url_length"].quantile(0.95)),
            "p99": float(feature_df["url_length"].quantile(0.99)),
            "max": int(feature_df["url_length"].max()),
        },
    }


def run_feature_extraction(
    input_path: Path = Path("data/processed/malicious_urls_cleaned.csv"),
    output_path: Path = Path("data/processed/url_features.csv"),
    summary_path: Path = Path("data/processed/feature_extraction_summary.json"),
) -> dict[str, Any]:
    """Create and validate the reusable feature table from cleaned CSV."""
    import json
    import logging

    logger = logging.getLogger("malicious_url_detector.feature_extraction")
    input_path = Path(input_path)
    output_path = Path(output_path)
    summary_path = Path(summary_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {input_path.resolve()}")

    logger.info("Loading cleaned dataset: %s", input_path)
    cleaned = pd.read_csv(
        input_path,
        dtype={"url": "string", "source_label": "string"},
    )

    feature_df = build_feature_dataset(cleaned)
    summary = build_feature_summary(feature_df)
    summary["input_file"] = input_path.name
    summary["output_file"] = output_path.name
    summary["raw_url_in_feature_output"] = False
    summary["notes"] = [
        "source_row, source_label, and target are metadata, not model features.",
        "Use FEATURE_COLUMNS explicitly when constructing X.",
        "Scheme-less URLs are parsed for components without inferring HTTP or HTTPS.",
        "Parsing errors and invalid ports are separate indicators.",
        "No URL lowercasing, percent-decoding, or internal whitespace rewriting is performed.",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(output_path, index=False)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Feature extraction completed.")
    logger.info("Input records : %s", f"{len(cleaned):,}")
    logger.info("Output records: %s", f"{len(feature_df):,}")
    logger.info("Feature count : %s", len(FEATURE_COLUMNS))
    logger.info("Parsing errors: %s", summary["feature_flags"]["parse_error"])
    logger.info("Invalid ports : %s", summary["feature_flags"]["invalid_port"])
    logger.info("Feature CSV   : %s", output_path.resolve())
    logger.info("Summary JSON  : %s", summary_path.resolve())
    return summary
