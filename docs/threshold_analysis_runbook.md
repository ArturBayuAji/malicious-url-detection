# Decision Threshold Analysis Runbook

## Purpose

Compare decision thresholds for Logistic Regression and Random Forest, each with `class_weight=None` and `class_weight="balanced"`. The purpose is to inspect the precision/recall trade-off on validation data before making a fixed-threshold decision for the later final evaluation.

## Data-use policy

- Reads only `train.csv` from each outer split scenario.
- Recreates the same deterministic stratified 80/20 inner train/validation split used by the class-weight experiment (`random_state=42`).
- Does not open either outer `test.csv`.
- Does not save trained model artifacts or row-level validation scores/predictions.
- The outer test metrics from the original baseline were already inspected. Do not describe the test results as newly untouched after that earlier evaluation.

## Models and thresholds

For each scenario, fit four candidates: Logistic Regression / Random Forest × `class_weight=None` / `class_weight="balanced"`. Keep the existing baseline model settings. Evaluate the probability threshold grid from 0.05 to 0.95 in increments of 0.05. Threshold 0.50 is included as the default baseline point.

A prediction is malicious when `P(target=1) >= threshold`. Lower thresholds generally increase recall and false positives; higher thresholds generally increase precision but may increase false negatives. The actual trade-off must be read from the generated metrics, not assumed.

## Run

```powershell
.\.venv\Scripts\python.exe scripts\run_threshold_analysis.py --verbose
```

Optional configuration:

```powershell
.\.venv\Scripts\python.exe scripts\run_threshold_analysis.py `
  --threshold-start 0.05 `
  --threshold-stop 0.95 `
  --threshold-step 0.05 `
  --validation-size 0.20 `
  --random-state 42 `
  --verbose
```

## Outputs (local only)

```text
data/processed/model_training/threshold_analysis/
├── threshold_metrics.csv
└── threshold_summary.json
```

The default configuration creates 152 rows: 2 scenarios × 2 models × 2 class-weight options × 19 thresholds.

## Interpretation rules

- Compare thresholds within the same scenario, model, and class-weight configuration.
- Recall and false-negative count are important for malicious URL detection; precision and false-positive count must also be considered.
- Do not select a threshold using outer test data.
- Validation threshold performance is used for candidate selection; final outer-test evaluation should be performed only after a threshold is fixed.
- The source-order validation subset is drawn from the early outer-training region. It does not reproduce the late-region distribution shift.
- A threshold with maximum recall may be operationally undesirable if it produces too many false positives. Choose an operating point using an explicit precision/false-positive requirement rather than recall alone.
