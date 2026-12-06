# Public Repository Release Checklist

Run all commands from the repository root in **Windows PowerShell**. Do not change the repository visibility until the blocking checks have been resolved.

## 0. Prepare a complete local view of the repository

Fetch remote branches and tags before reviewing history:

```powershell
git fetch --all --tags --prune
git branch -a
git tag --list
```

The checks below cover local refs. Fetching first helps ensure the local clone contains the remote branches and tags that must be reviewed.

## 1. Check the current Git index

```powershell
git ls-files data/raw data/processed
```

**Expected:** no output.

If any file is listed, it is tracked. Adding it to `.gitignore` will not untrack it. Do not publish until it is properly removed from the index and its history is assessed.

## 2. Check reachable Git history for the data folders

Use both commands:

```powershell
git log --all --full-history --name-status -- data/raw data/processed

git rev-list --objects --all | Select-String -Pattern '(^| )data/(raw|processed)/'
```

**Expected:** no data-file additions or historical data paths. The first command is useful for finding paths that were later deleted. The second provides an object/path cross-check.

If a dataset or generated file was committed in the past, deleting it from the latest working tree is not enough. Keep the repository private while assessing history cleanup. Rewriting history (for example with `git-filter-repo`) requires care and a coordinated force-push; previously cloned copies cannot be recalled.

## 3. Check ignore rules

Merge the supplied `.gitignore.addendum` into the existing `.gitignore`; do not overwrite existing rules blindly.

Then run:

```powershell
git check-ignore -v data/raw/malicious_urls_651191.csv data/processed/malicious_urls_cleaned.csv data/processed/url_features.csv .venv/ __pycache__/sample.pyc .pytest_cache/sample notebooks/.ipynb_checkpoints/sample.ipynb
```

**Expected:** every sample path is matched by an ignore rule.

Also check that no data file is already tracked. Ignore rules do not protect files that are already in the index.

## 4. Scan the current and historical notebook outputs

Copy `scripts/audit_public_release.py` into the repository's `scripts/` folder, then run:

```powershell
python scripts/audit_public_release.py
```

The helper checks current tracked paths, reachable history paths, ignore rules, local data folders, working-tree status, and URL-like strings in saved notebook outputs (including reachable historical notebook versions). It prints counts and notebook/cell locations, not URL values.

Any `[REVIEW]` result must be inspected manually. URL-like text can be a false positive, but an apparently clean scan is not a guarantee: unusual domains, encoded content, screenshots, binary attachments, and outputs stored in other file formats may not be detected.

Open and inspect every tracked notebook, especially:

- `notebooks/01_dataset_audit.ipynb`
- `notebooks/02_dataset_comparison.ipynb`
- `notebooks/03_preprocessing_validation.ipynb`
- `notebooks/04_feature_extraction_validation.ipynb`
- `data-visualization.ipynb` (if it is intended to be included)

Review cell outputs, dataframe previews, HTML tables, text outputs, plots, and attachments. Clear outputs that contain rows or URL values from the dataset. Aggregate statistics may be shareable after manual review.

Also review tracked `.csv`, `.parquet`, `.pkl`, `.joblib`, `.zip`, database, model, image, HTML, and JSON files. File extension screening is only a prompt for review, not a conclusion that a file is unsafe.

## 5. Review staged files and repository state

```powershell
git status --short
git diff --check
git diff --cached --check
git diff --cached --name-only
```

Review each staged and untracked file before committing. Stage only explicit, reviewed paths; do not use `git add .` until every untracked file has been inspected.

## 6. Review documentation and source-code license

Before sharing the repository:

- `README.md` links to the Kaggle dataset and states that the CSV is not included.
- Setup instructions identify the exact raw-data path and all commands needed to run preprocessing, feature extraction, and tests.
- The README clearly distinguishes 17 model input features from metadata/target columns.
- The README describes the Kaggle MIT label as the publisher-declared dataset license and does not claim independent verification of all upstream source terms.
- Decide whether to add a separate `LICENSE` for this project's source code. Do not treat the dataset's Kaggle MIT metadata as an automatic license for this repository's code.

A public repository without a source-code license can still be viewed and cloned, but other users do not automatically receive broad permission to reuse, modify, or redistribute the code. Choose a source-code license deliberately before inviting reuse.

## 7. Test from a clean clone

After the release candidate is committed and available to the intended user:

1. Clone the repository into a new, empty directory.
2. Create a fresh Python environment.
3. Install dependencies.
4. Download the dataset separately from Kaggle and place it at `data/raw/malicious_urls_651191.csv`.
5. Run preprocessing, feature extraction, and tests.
6. Confirm that the output files are created locally and remain ignored by Git.

## 8. Final decision

Do not change visibility until all of these are true:

- No raw or processed dataset files are tracked now or present in reachable history.
- No notebook outputs or other tracked artifacts expose individual dataset records.
- `.gitignore` matches the local data and environment paths.
- All review findings from the helper are resolved manually.
- A clean clone can follow the setup guide.
- The project owner has decided on a separate source-code license (or explicitly accepts a public repository with no reuse license).

Remember to inspect GitHub Releases, uploaded release assets, Git LFS usage, Wiki pages, and other distribution locations separately; they are not fully covered by a normal working-tree scan.
