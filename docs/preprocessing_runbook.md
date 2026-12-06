# Preprocessing Runbook

## Purpose

Create a reproducible cleaned dataset from `data/raw/malicious_urls_651191.csv` using the policy established during the 14-cell dataset audit.

## Output files

Running the pipeline creates these local files:

- `data/processed/malicious_urls_cleaned.csv` — `source_row`, trimmed `url`, `source_label`, and binary `target`.
- `data/processed/preprocessing_summary.json` — row counts, label counts, cleaning metrics, and reference-audit comparison.
- `data/processed/conflicting_url_groups.csv` — conflict groups represented by short SHA-256 hashes; raw URLs are not written to this report.

The raw CSV is read-only and is never modified.

## Cleaning policy

1. Preserve the raw CSV unchanged.
2. Strip outer whitespace from URL strings only.
3. Group records by the trimmed URL.
4. If one trimmed URL has more than one distinct source label, remove every record in that URL group.
5. For the remaining repeated URLs with one consistent label, keep the first occurrence in original row order.
6. Map `legitimate` to `target=0` (benign), and `defacement`, `phishing`, and `malware` to `target=1` (malicious).
7. Do not lowercase URLs, decode percent-encoding, remove internal whitespace, infer missing schemes, or parse/rewrite URL components in this stage.

## Run on Windows PowerShell

Run these commands from the repository root (`AOL-projects-implementation`):

```powershell
.\.venv\Scripts\python.exe scripts\run_preprocessing.py --verbose
```

The pipeline performs a strict comparison with the results recorded during the audit. It writes outputs only if the reference checks pass.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_preprocessing.py -q
```

## Expected audit results

- Input records: 651,191
- Input labels: legitimate 428,103; defacement 96,457; phishing 94,111; malware 32,520
- Outer-whitespace records trimmed: 7
- Unique trimmed URL groups before cleaning: 641,119
- Duplicate groups: 2,207
- Extra duplicate occurrences: 10,072
- Conflicting URL groups: 6 (12 records)
- Same-label duplicate groups: 2,201
- Same-label duplicate occurrences removed: 10,066
- Output records: 641,113
- Output labels: legitimate 428,074; defacement 95,308; phishing 94,086; malware 23,645
- Binary targets: benign (0) 428,074; malicious (1) 213,039
- Cross-region duplicate groups: 13 (26 records), of which 6 groups have conflicting labels

If the strict audit check fails, do not use the generated data for training until the difference has been investigated. The optional `--skip-reference-check` flag is intended for controlled investigation only, not as a way to ignore unexplained discrepancies.

## Git handling

The raw and processed CSV files must remain excluded from Git until the dataset's license and redistribution terms have been verified. Commit the source code, tests, and runbook; do not commit the dataset or generated processed data.
