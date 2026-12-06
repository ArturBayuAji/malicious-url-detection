import pandas as pd
import pytest

from malicious_url_detector.features.url_features import (
    FEATURE_COLUMNS,
    URLFeatureExtractionError,
    build_feature_dataset,
    extract_features_dataframe,
    extract_url_features,
    validate_feature_dataset,
)


def test_extracts_explicit_https_components():
    url = "https://example.com/a?x=1#frag"
    features = extract_url_features(url)

    assert features["url_length"] == len(url)
    assert features["has_explicit_scheme"] == 1
    assert features["is_http"] == 0
    assert features["is_https"] == 1
    assert features["scheme_other"] == 0
    assert features["hostname_length"] == len("example.com")
    assert features["has_host"] == 1
    assert features["path_length"] == 2
    assert features["query_length"] == 3
    assert features["has_query"] == 1
    assert features["fragment_length"] == 4
    assert features["has_fragment"] == 1
    assert features["parse_error"] == 0
    assert features["invalid_port"] == 0


def test_scheme_less_url_does_not_get_inferred_as_http_or_https():
    features = extract_url_features("example.com/login?id=7")

    assert features["has_explicit_scheme"] == 0
    assert features["is_http"] == 0
    assert features["is_https"] == 0
    assert features["scheme_other"] == 0
    assert features["has_host"] == 1
    assert features["hostname_length"] == len("example.com")
    assert features["path_length"] == len("/login")
    assert features["has_query"] == 1


def test_detects_ipv4_and_ipv6_hosts():
    ipv4 = extract_url_features("http://192.0.2.10/login")
    ipv6 = extract_url_features("http://[2001:db8::1]:8080/login")

    assert ipv4["has_host"] == 1
    assert ipv4["is_ip_address"] == 1
    assert ipv6["has_host"] == 1
    assert ipv6["is_ip_address"] == 1
    assert ipv6["invalid_port"] == 0


def test_detects_internal_whitespace_and_non_ascii_without_rewriting():
    features = extract_url_features("https://café.example/path with space?q=été")

    assert features["has_internal_whitespace"] == 1
    assert features["has_non_ascii"] == 1
    assert features["hostname_length"] == len("café.example")
    assert features["path_length"] == len("/path with space")
    assert features["parse_error"] == 0


def test_trims_outer_whitespace_before_measuring_url_length():
    features = extract_url_features("  https://example.com/path  ")

    assert features["url_length"] == len("https://example.com/path")
    assert features["has_internal_whitespace"] == 0


def test_invalid_port_is_separate_from_parse_error():
    features = extract_url_features("https://example.com:notaport/login")

    assert features["parse_error"] == 0
    assert features["invalid_port"] == 1
    assert features["has_host"] == 1
    assert features["hostname_length"] == len("example.com")


def test_malformed_bracketed_ip_is_parse_error():
    features = extract_url_features("http://[2001:db8::1/login")

    assert features["parse_error"] == 1
    assert features["has_host"] == 0
    assert features["hostname_length"] == 0
    assert features["invalid_port"] == 0


def test_other_explicit_scheme_is_not_misclassified_as_http_or_https():
    features = extract_url_features("ftp://files.example/archive.zip")

    assert features["has_explicit_scheme"] == 1
    assert features["is_http"] == 0
    assert features["is_https"] == 0
    assert features["scheme_other"] == 1


@pytest.mark.parametrize("bad_url", [None, 123, "", "   "])
def test_rejects_non_string_or_empty_url(bad_url):
    with pytest.raises(URLFeatureExtractionError):
        extract_url_features(bad_url)


def test_batch_extraction_preserves_series_index_and_feature_order():
    urls = pd.Series(
        ["https://one.example/a", "two.example/b"],
        index=[10, 20],
    )

    result = extract_features_dataframe(urls)

    assert result.index.tolist() == [10, 20]
    assert result.columns.tolist() == list(FEATURE_COLUMNS)
    assert result.shape == (2, len(FEATURE_COLUMNS))
    assert all(pd.api.types.is_integer_dtype(dtype) for dtype in result.dtypes)


def test_build_feature_dataset_keeps_metadata_outside_feature_columns():
    cleaned = pd.DataFrame(
        {
            "source_row": [0, 2],
            "url": ["https://benign.example", "http://192.0.2.10/login"],
            "source_label": ["legitimate", "malware"],
            "target": [0, 1],
        }
    )

    result = build_feature_dataset(cleaned)
    validate_feature_dataset(result)

    assert result.columns.tolist() == [
        "source_row", "source_label", "target", *FEATURE_COLUMNS
    ]
    assert result["target"].tolist() == [0, 1]
    assert result.loc[1, "is_ip_address"] == 1
    assert "url" not in result.columns
    assert "source_label" not in FEATURE_COLUMNS
    assert "source_row" not in FEATURE_COLUMNS
    assert "target" not in FEATURE_COLUMNS


def test_feature_dataset_validation_rejects_duplicate_source_rows():
    invalid = pd.DataFrame(
        {
            "source_row": [1, 1],
            "source_label": ["legitimate", "phishing"],
            "target": [0, 1],
            **{
                column: [0, 0]
                for column in FEATURE_COLUMNS
            },
        }
    )

    with pytest.raises(URLFeatureExtractionError, match="source_row must be unique"):
        validate_feature_dataset(invalid)


def test_feature_dataset_validation_rejects_target_source_label_mismatch():
    invalid = pd.DataFrame(
        {
            "source_row": [1],
            "source_label": ["legitimate"],
            "target": [1],
            **{column: [0] for column in FEATURE_COLUMNS},
        }
    )

    with pytest.raises(URLFeatureExtractionError, match="target values do not match"):
        validate_feature_dataset(invalid)
