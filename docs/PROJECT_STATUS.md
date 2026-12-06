# Project Status — Shareable Development Checkpoint

## Project

**Malicious URL Detection for Business Digital Footprint Assessment**

The project is being developed in stages. The current repository contains data preparation and URL feature extraction; model training and the prediction application are future milestones.

## Completed implementation

### 1. Dataset preprocessing

- Input: `data/raw/malicious_urls_651191.csv`
- Output: 641,113 cleaned records from 651,191 input records in the reference run.
- Removes outer whitespace and repeated URL records.
- Removes all records belonging to six conflicting URL-label groups rather than choosing a label arbitrarily.
- Maps `legitimate` to target `0` (benign), and `defacement`, `phishing`, and `malware` to target `1` (malicious).
- Includes a reproducible command-line script, validation notebook, runbook, and automated tests.

### 2. URL feature extraction

- Input: `data/processed/malicious_urls_cleaned.csv`
- Output: `data/processed/url_features.csv`
- Reference output shape: 641,113 rows × 20 columns.
- The 20 columns consist of 17 numerical URL features, `source_row`, `source_label`, and `target`.
- The original URL column is not included in the extracted feature table.
- Model input `X` must contain only the 17 numerical features; `target` is the training label `y`; `source_row` and `source_label` are metadata.
- Includes a reproducible command-line script, validation notebook, runbook, and automated tests.

### 3. Automated tests

The latest development checkpoint reported 8 preprocessing tests and 16 feature-extraction tests passing (24 total). Run tests again from the current checkout before relying on this count:

```powershell
python -m pytest tests -q
```

## Latest known GitHub checkpoints

| Commit | Message |
|---|---|
| `c2bfb4c` | `chore: initialize project structure and environment` |
| `38b9003` | `feat: implement reproducible dataset preprocessing pipeline` |
| `a41e011` | `feat: implement URL feature extraction pipeline` |

These commit IDs are taken from the latest project-development record and should be verified against the live `main` branch before use.

## Dataset distribution policy for this repository

The dataset is not committed. Each user must download it from the Kaggle publisher page and place it at:

`data/raw/malicious_urls_651191.csv`

Kaggle displays MIT as the publisher-declared dataset license. The project's current documentation does not claim that the licensing and provenance of all upstream collections have been independently verified. Raw, cleaned, and feature CSVs are intended to remain local and untracked.

## How a teammate starts

1. Clone the GitHub repository.
2. Follow `docs/DATASET_SETUP.md`.
3. Download the dataset from Kaggle and place it in `data/raw/` with the expected filename.
4. Run preprocessing, feature extraction, and tests using the commands in the guide.

## Next planned engineering milestone

After data handling and release checks, the next model-development stage is data splitting and training/evaluation for Logistic Regression and Random Forest. No trained model or prediction application is included in the current checkpoint.
