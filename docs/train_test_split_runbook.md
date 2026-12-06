# Train-Test Split Runbook

## Purpose

Create two reproducible evaluation scenarios from `data/processed/url_features.csv`:

1. **Stratified random split (primary benchmark):** 80% train / 20% test, shuffled with `random_state=42` and stratified by binary `target`.
2. **Source-order holdout (robustness scenario):** train on `source_row < 520330`; test on `source_row >= 520330`.

The source-order boundary comes from the dataset audit. `source_row` is zero-based and excludes the original CSV header. Source order is not a timestamp, so this scenario must not be described as a temporal or future-data split.

## Inputs

- `data/processed/url_features.csv`
- Expected schema: 3 metadata columns (`source_row`, `source_label`, `target`) plus the 17 numeric columns in `FEATURE_COLUMNS`.
- Raw URL strings must not be present in this feature table.

Run feature extraction first if this file does not exist:

```powershell
.\.venv\Scripts\python.exe scripts\run_feature_extraction.py --verbose
```

## Create both split scenarios

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\run_train_test_split.py --verbose
```

Optional arguments:

```powershell
.\.venv\Scripts\python.exe scripts\run_train_test_split.py `
  --test-size 0.2 `
  --random-state 42 `
  --source-order-cutoff 520330 `
  --verbose
```

## Outputs (local only)

```text
data/processed/splits/
├── stratified_random/
│   ├── train.csv
│   ├── test.csv
│   └── summary.json
├── source_order_holdout/
│   ├── train.csv
│   ├── test.csv
│   └── summary.json
└── split_summary.json
```

Each split CSV retains metadata and all features so source records and labels can be audited. It does not contain the raw URL column. These files are generated data and must remain excluded from Git.

## Critical model-input rule: avoid metadata leakage

The split CSVs have 20 columns, but the model must receive only the 17 numeric feature columns as `X`. `target` is `y`. `source_row` and `source_label` are metadata only.

Use the shared helper:

```python
from malicious_url_detector.data.splitting import build_xy

X_train, y_train = build_xy(train_df)
X_test, y_test = build_xy(test_df)
```

`build_xy()` explicitly selects `FEATURE_COLUMNS` and returns `target` separately.

## Interpretation

- Use the stratified random split as the primary benchmark. The split preserves the binary class proportions while making a reproducible shuffled partition.
- Use source-order holdout as a separate robustness check. The late source region has a substantially different source-label mix in the audit. Report this result separately; do not pool it with the random-split score.
- Both binary classes must be present in each train and test partition. The split code validates this requirement.
- Compare Logistic Regression and Random Forest on identical train/test partitions within each scenario.
- Do not use the test partitions for fitting, feature selection, threshold tuning, or hyperparameter tuning. Use cross-validation within the training partition for model selection, then evaluate on the held-out test partition.

## Validation

Run unit tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_splitting.py -q
```

The tests cover deterministic stratification, source-order boundaries, row non-overlap, metadata separation, invalid inputs, and output generation.

Run the validation notebook after generating the split files:

```text
notebooks/05_train_test_split_validation.ipynb
```

## Git handling

The split CSVs and summary JSON are generated locally under `data/processed/` and must not be committed. Commit source code, tests, the runbook, and the validation notebook (with outputs cleared before commit).
