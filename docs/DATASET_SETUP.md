# Dataset Setup and Project Quickstart

This repository contains the source code for a malicious-URL detection project. It currently implements two reproducible data-pipeline stages: dataset preprocessing and URL feature extraction.

**The dataset is not included in this repository.** Users must download it directly from the publisher's Kaggle page and place it in the local folder described below.

## Current implementation status

| Milestone | Status | Details |
|---|---|---|
| Dataset preprocessing | Implemented | Cleans outer whitespace, removes exact duplicate URL records, resolves conflicting-label groups by removing those groups, and maps labels to a binary target. |
| URL feature extraction | Implemented | Extracts 17 numerical features from each URL. The extracted table also retains three metadata/target columns for traceability and later supervised training. |
| Automated tests | Passing at the latest development checkpoint | 24 tests across preprocessing and feature extraction. Run the tests locally to verify the current checkout. |
| Model training and application | Not implemented yet | Planned next stages include data splitting, training, evaluation, model persistence, and URL-prediction application. |

Latest known project commits on `main`:

- `38b9003` — `feat: implement reproducible dataset preprocessing pipeline`
- `a41e011` — `feat: implement URL feature extraction pipeline`

The repository owner should verify the current branch and commit history before treating these as the latest commits.

## 1. Dataset source

Download the dataset directly from the publisher page:

<https://www.kaggle.com/datasets/talhabarkaatahmad/dataset-malicious-urls>

The Kaggle page displays the publisher-declared license as **MIT**. This project does not include or redistribute the CSV. The provenance and licensing terms of every upstream collection named by the publisher have not been independently verified. Users should obtain the data from Kaggle and review the applicable license and source terms themselves.

## 2. Clone the repository

```powershell
git clone https://github.com/ArturBayuAji/malicious-url-detection.git
cd malicious-url-detection
```

If the repository is still private, the owner must first grant your GitHub account access. If it becomes public, anyone can clone it using the command above.

## 3. Create a Python environment

The latest development environment used Python **3.14.10**. Use the version recorded in `.python-version` where possible.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To install development and test dependencies:

```powershell
python -m pip install -r requirements-dev.txt
```

If PowerShell prevents environment activation, call the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe --version
```

## 4. Download and place the dataset

Download the CSV from the Kaggle page in Section 1. Extract the downloaded archive if Kaggle provides one. Place the CSV at this exact path:

```text
data/
└── raw/
    └── malicious_urls_651191.csv
```

Expected local input path:

`data/raw/malicious_urls_651191.csv`

Do not put the original CSV in `data/processed/`. Do not rename the file unless you also update the pipeline's input configuration.

The `data/raw/` and `data/processed/` folders are local working directories. Their data files must remain untracked and must not be committed.

## 5. Run dataset preprocessing

Run the following command from the repository root:

```powershell
python scripts/run_preprocessing.py --verbose
```

The pipeline reads the raw file and produces local files under `data/processed/`:

- `malicious_urls_cleaned.csv`
- `preprocessing_summary.json`
- `conflicting_url_groups.csv`

The latest reference run processed **651,191** input records and produced **641,113** cleaned records. The script includes reference checks; investigate any failure rather than bypassing it.

## 6. Run URL feature extraction

After preprocessing succeeds, run:

```powershell
python scripts/run_feature_extraction.py --verbose
```

This creates:

- `data/processed/url_features.csv`
- `data/processed/feature_extraction_summary.json`

The feature table has **641,113 rows and 20 columns** in the reference run: 17 numerical URL features plus `source_row`, `source_label`, and `target`. For model training, use only the 17 numerical columns as input `X`; use `target` as label `y`. Do not include `source_row`, `source_label`, or `target` in `X`.

## 7. Run tests

Install the development dependencies first, then run:

```powershell
python -m pytest tests -q
```

The latest development checkpoint had 24 tests. The number can change as the project evolves.

## 8. Data-handling and license notes

Do not commit or upload any of the following:

- The original Kaggle CSV.
- The cleaned CSV or extracted feature CSV.
- Exports, samples, archives, or notebook outputs that reproduce individual dataset records or URL values.
- Model or cache artifacts derived from the dataset unless they have been reviewed and explicitly approved for publication.

Generated summary files should also remain local unless reviewed. A transformed feature table is not automatically free of dataset redistribution restrictions.

The Kaggle MIT label is the publisher's declared dataset license. It is separate from any license chosen for this repository's source code. It does not, by itself, establish that all upstream source collections were lawfully relicensed or that all their terms are compatible. This project has not independently verified the provenance and licensing of every upstream source.

## 9. Reproducibility note

The preprocessing and feature-extraction scripts are designed to run locally after the user supplies the dataset. Outputs are generated locally and are intentionally not distributed by this repository.
