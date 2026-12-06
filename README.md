# Malicious URL Detection

content of this page is to be edited or still holds temporary information

## Project Overview

A Machine Learning-based cybersecurity project for classifying URLs as benign or malicious based on their lexical and structural characteristics.

## Project Objectives

1. Develop a Machine Learning-based URL classification system.
2. Compare Logistic Regression and Random Forest.
3. Evaluate model performance using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
4. Develop a simple application for malicious URL detection.

## Project Components

- **Learning / Training:** Dataset preparation, feature extraction, model training, evaluation, and model selection.
- **Application:** User input, URL feature extraction, model prediction, and classification output.

## Technology Stack

- Python 3.14.10
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Seaborn
- Jupyter
- Streamlit
- Git and GitHub

## Project Status

Environment setup completed.
Dataset selection and model development are planned next.

## License

To be determined.

## Dataset and setup

This project uses the **Malicious URLs Dataset** published by Talha Barkaat Ahmad on Kaggle:

<https://www.kaggle.com/datasets/talhabarkaatahmad/dataset-malicious-urls>

The dataset CSV is **not included** in this repository. Download it directly from Kaggle and place it at `data/raw/malicious_urls_651191.csv`. Then run:

```powershell
python -m pip install -r requirements.txt
python scripts/run_preprocessing.py --verbose
python scripts/run_feature_extraction.py --verbose
```

For a complete Windows setup, dependency installation, test instructions, outputs, and data-handling notes, see [`docs/DATASET_SETUP.md`](docs/DATASET_SETUP.md).

The Kaggle page displays the publisher-declared dataset license as MIT. The upstream provenance and licensing terms of every source collection have not been independently verified. This repository does not redistribute the CSV. The dataset license is separate from the license for this project's source code.
