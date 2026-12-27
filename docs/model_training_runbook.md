# Model Training & Evaluation Runbook

## Purpose

Train and compare two baseline binary classifiers for malicious URL detection:

1. **Logistic Regression** — linear baseline. It uses `StandardScaler` inside a scikit-learn `Pipeline`.
2. **Random Forest** — tree-ensemble comparator. It does not require feature scaling.

Both models are trained and evaluated separately on the two existing split scenarios:

- `stratified_random` — primary benchmark (80/20 stratified split).
- `source_order_holdout` — additional robustness evaluation based on the audited source-row boundary. It is not a temporal/future-data test.

This stage establishes baseline performance. It does not perform hyperparameter search, feature selection, or threshold tuning.

## Inputs

Run Train-Test Split first. The following files must exist:

```text
data/processed/splits/
├── stratified_random/
│   ├── train.csv
│   └── test.csv
└── source_order_holdout/
    ├── train.csv
    └── test.csv
```

Each CSV contains the three metadata columns (`source_row`, `source_label`, `target`) and the 17 numeric feature columns. The original URL is not included.

## Model-input rule

- `X`: exactly the 17 columns in `FEATURE_COLUMNS`.
- `y`: `target`, where 0 = benign and 1 = malicious.
- `source_row` and `source_label`: metadata only; never model inputs.

The training module uses `build_xy()` from the splitting module to enforce this contract. It also checks that train/test `source_row` sets do not overlap and that both target classes are represented.

## Baseline model configurations

### Logistic Regression

- `StandardScaler` followed by `LogisticRegression` in one Pipeline.
- `solver="lbfgs"`, `max_iter=2000`, `C=1.0`.
- `class_weight=None` for the initial unweighted baseline.

Because scaling is inside the Pipeline and the Pipeline is fitted only on `X_train`, scaler statistics are learned only from training records. The test set is transformed using those learned statistics.

### Random Forest

- `n_estimators=100`.
- `max_depth=20`.
- `min_samples_leaf=2`.
- `max_features="sqrt"`.
- `class_weight=None`, `random_state=42`, `n_jobs=-1`.

The initial tree depth and leaf size are bounded to keep the baseline experiment and model artifacts manageable. These are baseline settings, not claimed optimal hyperparameters.

Class weighting is intentionally disabled for the first baseline. After examining precision and recall, a separate training-only experiment may compare `class_weight="balanced"`. Do not silently change the baseline configuration between split scenarios.

## Run the training pipeline

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\run_model_training.py --verbose
```

Optional configuration:

```powershell
.\.venv\Scripts\python.exe scripts\run_model_training.py `
  --random-state 42 `
  --rf-n-estimators 100 `
  --rf-max-depth 20 `
  --rf-min-samples-leaf 2 `
  --verbose
```

## What the script does

For each split scenario, it:

1. Loads that scenario's `train.csv` and `test.csv`.
2. Selects `X_train`, `y_train`, `X_test`, and `y_test` with `build_xy()`.
3. Checks feature schema, labels, and no train/test `source_row` overlap.
4. Fits Logistic Regression on the training partition and evaluates once on the held-out test partition.
5. Fits Random Forest on the same training partition and evaluates once on the same held-out test partition.
6. Saves each fitted model and writes aggregate metrics and detailed summaries.

This produces four independent fitted estimators: two algorithms × two split scenarios. Do not compare a random-split result directly with a source-order result as though they represented the same test distribution; report them separately.

## Metrics

The positive class is **malicious (`target=1`)**.

The report includes:

- Accuracy
- Precision for malicious
- Recall for malicious
- F1-score for malicious
- Specificity for benign
- Balanced accuracy
- ROC-AUC using positive-class probability
- False Positive Rate (FPR)
- False Negative Rate (FNR)
- Confusion matrix (TN, FP, FN, TP)

The default decision threshold is 0.5. Threshold optimization is not performed in this baseline stage.

## Outputs (local only)

```text
artifacts/models/
├── stratified_random/
│   ├── logistic_regression.joblib
│   └── random_forest.joblib
└── source_order_holdout/
    ├── logistic_regression.joblib
    └── random_forest.joblib

data/processed/model_training/
├── metrics.csv
└── training_summary.json
```

These are local generated artifacts. Do not commit them or upload the split datasets. Existing `.gitignore` rules should keep `data/processed/` and generated model files under `artifacts/models/` out of Git.

## Critical evaluation policy

- The held-out test partition is never passed to `fit()`.
- No hyperparameter tuning, feature selection, or threshold tuning is performed using the test data.
- If tuning is introduced later, create a validation strategy within the training partition (e.g., cross-validation) and keep the test partition untouched until the final evaluation.
- Compare Logistic Regression and Random Forest on identical train/test partitions within each scenario.
- Interpret source-order holdout separately as a source-order/distribution-shift robustness check, not a future-data estimate.
- Do not select the final deployed model based only on one metric. In particular, examine malicious recall and false negatives alongside precision, F1, specificity, and confusion matrix.

## Tests and validation

Run all tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Then run the pipeline and open:

```text
notebooks/06_model_training_validation.ipynb
```

Run all cells. The notebook checks that four scenario/model results are present, metrics are within valid ranges, confusion-matrix counts sum to each test-set size, and the summary records that test data was not used for fitting.

Clear notebook outputs before committing if they contain machine-specific paths or experiment details. Do not put generated model files or metrics outputs into Git.

## Important distinction: experiment models vs final application model

The four saved models are experiment artifacts used to compare two algorithms under two evaluation scenarios. They are not automatically the final application model. After interpreting the results and deciding which evaluation/configuration is defensible, a separate final-model step can retrain the selected pipeline on an approved training strategy and package it for the application. That final model must not be used to retroactively report the held-out test score as an evaluation of the retrained artifact.
