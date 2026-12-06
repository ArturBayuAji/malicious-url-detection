# URL Feature Extraction Runbook

## Purpose

Create a deterministic numeric feature table from the cleaned URL dataset. The same `extract_url_features()` function is intended to be reused by model training and the application.

## Files

- `src/malicious_url_detector/features/url_features.py` — single-URL extractor, batch extractor, feature-table builder, validation, summary, and runner function.
- `scripts/run_feature_extraction.py` — command-line entry point.
- `tests/test_url_features.py` — unit tests for normal and anomalous URLs.

## Input and output

Input:

- `data/processed/malicious_urls_cleaned.csv`

Outputs (local only):

- `data/processed/url_features.csv`
- `data/processed/feature_extraction_summary.json`

The feature table retains `source_row`, `source_label`, and `target` as metadata, followed by numeric feature columns. The raw URL string is not copied into the feature output.

**Important:** When constructing the model matrix `X`, select `FEATURE_COLUMNS` explicitly. Never include `source_row`, `source_label`, or `target` in `X`.

## Extracted features

1. `url_length`
2. `has_explicit_scheme`
3. `is_http`
4. `is_https`
5. `scheme_other`
6. `hostname_length`
7. `has_host`
8. `is_ip_address`
9. `path_length`
10. `query_length`
11. `has_query`
12. `fragment_length`
13. `has_fragment`
14. `has_internal_whitespace`
15. `has_non_ascii`
16. `parse_error`
17. `invalid_port`

## Parsing policy

- Outer whitespace is stripped before measuring URL length, matching the cleaned dataset.
- Internal whitespace is not removed; it is flagged.
- Non-ASCII characters are not removed or percent-decoded; they are flagged.
- A scheme is considered explicit when it appears in `scheme://` form.
- Scheme-less URLs are parsed for authority/hostname using a parsing-only prefix. This does **not** set `is_http` or `is_https` and does not infer a protocol.
- `urlsplit()` structural failures set `parse_error=1` and leave unavailable component features at 0.
- A `ValueError` when reading `.port` sets `invalid_port=1` separately from `parse_error`.
- IP address detection uses Python's `ipaddress.ip_address()` and supports IPv4 and IPv6.
- URL components are not lowercased, canonicalized, percent-decoded, or otherwise rewritten.

## Run tests (PowerShell, repository root)

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_url_features.py -q
```

## Run feature extraction

```powershell
.\.venv\Scripts\python.exe scripts\run_feature_extraction.py --verbose
```

## Application reuse

For a single user-supplied URL:

```python
from malicious_url_detector.features.url_features import (
    FEATURE_COLUMNS,
    extract_url_features,
)

features = extract_url_features(user_url)
X_one = pd.DataFrame([features], columns=FEATURE_COLUMNS)
```

The application must load the exact same trained preprocessing/model pipeline used during training. No separate URL parsing implementation should be created for the application.

## Git handling

Keep generated CSV and JSON feature outputs excluded from Git until dataset licensing and redistribution conditions are resolved. Commit source code, tests, and this runbook only.
