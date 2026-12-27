# Feature Distribution Analysis Runbook

## Purpose
Compare the distribution of the 17 model input features between training and testing partitions for `stratified_random` and `source_order_holdout`. The notebook reads feature columns only; it does not load URL values, labels, or metadata.

## Prerequisites
Run the preprocessing, feature extraction, train-test split, and baseline model-training pipelines. The four split CSV files must exist under `data/processed/splits/`.

## Execution
1. Open `notebooks/07_feature_distribution_analysis.ipynb`.
2. Select the project `.venv` kernel.
3. Restart the kernel and run all cells.
4. Review the per-feature table, PSI bands, and top-shift plots.

## Output
The notebook writes aggregate results to `data/processed/model_training/feature_distribution_summary.csv`. This output contains feature names and aggregate statistics only; no raw URLs are read or written.

## Interpretation and limitations
- PSI bins are defined from training values and then applied to the corresponding testing values.
- PSI bands (below 0.10, 0.10–0.25, above 0.25) are common heuristics, not statistical significance tests.
- Distribution differences do not establish their cause or prove source identity.
- This is a descriptive post-baseline diagnostic. Do not use the same test partitions for iterative model or threshold tuning. Use a validation subset created from training data for further model development.
- `source_order_holdout` is based on row order and is not a temporal/future-data evaluation.
