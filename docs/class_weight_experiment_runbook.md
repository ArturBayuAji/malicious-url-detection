# Class-Weight Experiment Runbook

## Purpose

Compare the original unweighted baselines (`class_weight=None`) with `class_weight="balanced"` for Logistic Regression and Random Forest. The goal is to check whether weighting the minority malicious class improves malicious recall and reduces false negatives, while monitoring precision and false positives.

## Data policy

This experiment uses only each scenario's existing outer `train.csv` file. It does **not open or read either outer `test.csv`**. Each outer training partition is divided into an inner training subset (80%) and validation subset (20%) using `train_test_split(..., stratify=target, random_state=42)`.

The validation subset is used to compare class-weight choices. The outer test files are not used for class-weight choice or threshold tuning. The current baseline test results were already inspected, so treat those existing test metrics as the initial baseline report; do not describe them as a newly untouched test after this experiment.

## Models and settings

For each scenario, train these four validation candidates:

- Logistic Regression, `class_weight=None`
- Logistic Regression, `class_weight="balanced"`
- Random Forest, `class_weight=None`
- Random Forest, `class_weight="balanced"`

The original baseline architectures and hyperparameters are retained. Logistic Regression uses `StandardScaler` inside its Pipeline, fit only on the inner training subset. Random Forest retains the same tree settings as the baseline.

All predictions use the default decision threshold 0.5. This experiment does not tune thresholds or save fitted estimator artifacts.

## Run

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\run_class_weight_experiment.py --verbose
```

Optional parameters:

```powershell
.\.venv\Scripts\python.exe scripts\run_class_weight_experiment.py `
  --validation-size 0.20 `
  --random-state 42 `
  --rf-n-estimators 100 `
  --rf-max-depth 20 `
  --rf-min-samples-leaf 2 `
  --verbose
```

## Outputs (local only)

```text
data/processed/model_training/class_weight_experiment/
├── validation_metrics.csv
└── class_weight_summary.json
```

The output includes eight rows: 2 scenarios × 2 models × 2 class-weight options. No model files are saved.

## Metrics to compare

Prioritize malicious recall and false negatives, while also reviewing precision, F1-score, specificity, balanced accuracy, ROC-AUC, FPR, and confusion matrix counts. A recall increase alone is not sufficient if precision or specificity collapses.

## Important interpretation

- Compare `none` and `balanced` within the same scenario and same model.
- Do not compare validation metrics directly with the earlier outer-test baseline metrics as though they were measured on the same records.
- The source-order scenario's validation split is drawn only from the early outer training region. It measures class-weight behaviour on that training distribution; it does not reproduce the later-region distribution shift.
- A class-weight result is a candidate for further validation, not an automatic final-model selection.
- Keep the outer test partitions out of tuning. The baseline test scores have already been inspected during the earlier stage, so any later claims should describe this experiment's evaluation history transparently.
