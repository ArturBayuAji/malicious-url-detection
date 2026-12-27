# Final Model Evaluation Runbook

## Purpose

Use validation-only results to select one model configuration and decision threshold per split scenario. Refit each selected candidate on the complete outer training partition, then evaluate it once on the corresponding held-out outer test partition.

This is the first stage that intentionally opens `test.csv` after candidate and threshold selection has already been completed using validation data drawn only from `train.csv`.

## Candidate selection policy

The module reads:

```text
data/processed/model_training/threshold_analysis/threshold_metrics.csv
```

For each scenario, it considers the eight validation configurations (two models × two class-weight options) across the 19 threshold values. It selects the row with the highest validation F1-score for the malicious class. Ties are resolved by higher recall, higher precision, then lower threshold. This selection uses validation metrics only.

The selected model/configuration/threshold is recorded in `final_evaluation_summary.json` before it is applied to the held-out test data. With the current validation results, the expected candidates are:

| Scenario | Model | Class weight | Threshold |
|---|---|---|---:|
| `stratified_random` | Random Forest | `balanced` | 0.55 |
| `source_order_holdout` | Random Forest | `balanced` | 0.70 |

The script derives these choices from the CSV; it does not hard-code the expected choices.

## Evaluation procedure

For each scenario:

1. Read validation metrics and select the candidate before opening any outer test file.
2. Load the scenario's outer `train.csv` and `test.csv`.
3. Validate the exact 17-feature schema, target classes, and no source-row overlap.
4. Fit the selected estimator on the complete outer training partition.
5. Obtain positive-class probabilities for `target=1` (malicious).
6. Apply the threshold selected on validation data.
7. Calculate final test metrics and save the fitted candidate model.

`source_row`, `source_label`, and raw URL are never model inputs. No row-level test predictions or probabilities are written to disk.

## Metrics

The final report includes Accuracy, Precision/Recall/F1 for malicious, Specificity for benign, Balanced Accuracy, ROC-AUC, FPR, FNR, and TN/FP/FN/TP.

The confusion matrix is ordered as benign (0), malicious (1):

```text
[[TN, FP],
 [FN, TP]]
```

## Important interpretation notes

- The outer test partitions are used only for this final evaluation, not for fitting, selecting a model, or selecting a threshold.
- The test partition has already been used in an earlier baseline report. This evaluation is therefore a final held-out evaluation within this project workflow, not a completely untouched external test or independent replication.
- The `source_order_holdout` scenario tests later source-row records against earlier source-row training records. It is not temporal/future-data testing, and source provenance is not established by row order alone.
- The two scenarios are different evaluation protocols. Do not combine their metrics into one score or treat them as independent samples.
- Thresholds selected on the inner validation subset are transferred to models refitted on the complete outer training set. Probability calibration can shift slightly after refitting; report this as a limitation.
- Results are descriptive; do not make further threshold or hyperparameter changes based on the outer test metrics. Any additional tuning requires a new validation-only experiment and, ideally, a new independent test dataset.

## Run

From the project root:

```powershell
.\.venv\Scripts\python.exe scripts\run_final_model_evaluation.py --verbose
```

Optional estimator settings (must match the baseline/experiment model configuration unless a deliberate new experiment is documented):

```powershell
.\.venv\Scripts\python.exe scripts\run_final_model_evaluation.py `
  --random-state 42 `
  --rf-n-estimators 100 `
  --rf-max-depth 20 `
  --rf-min-samples-leaf 2 `
  --verbose
```

## Outputs (local only)

```text
artifacts/models/final_evaluation/
├── stratified_random/
│   └── random_forest_balanced.joblib
└── source_order_holdout/
    └── random_forest_balanced.joblib

data/processed/model_training/final_evaluation/
├── final_metrics.csv
└── final_evaluation_summary.json
```

These generated outputs should remain local and must not be committed. Existing `.gitignore` rules should ignore generated model artifacts and files under `data/processed/`.

## Validate

Open `notebooks/10_final_model_evaluation_validation.ipynb`, select the project `.venv` kernel, restart it, and Run All. The notebook validates summary policy, metric ranges, confusion-matrix totals, selected thresholds, and the existence of the saved model artifacts.

Run all automated tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```
