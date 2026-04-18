# Lead Scoring Model Refactor

This repository is a file-based refactor of the uploaded notebook `LeadScoringModelExample-Copy1.ipynb`.

## What was extracted from the notebook

- `analyze_categorical_conversion` -> `src/lead_scoring_pipeline/eda/categorical.py`
- `run_numeric_eda` -> `src/lead_scoring_pipeline/eda/numeric.py`
- `TabularFeatureEngineer` -> `src/lead_scoring_pipeline/features/engineer.py`
- `score_interactions_by_conversion_lift` -> `src/lead_scoring_pipeline/features/interactions.py`
- `select_features_l1` -> `src/lead_scoring_pipeline/features/select.py`
- `plot_model_coefficients` -> `src/lead_scoring_pipeline/models/plots.py`
- `evaluate_binary_classifier` -> `src/lead_scoring_pipeline/models/evaluate.py`

## Project structure

```text
lead_scoring_repo/
├── README.md
├── requirements.txt
├── .gitignore
├── pyproject.toml
├── data/
│   └── raw/
├── notebooks/
│   └── LeadScoringModelExample-Copy1.ipynb
├── outputs/
│   ├── figures/
│   ├── models/
│   └── reports/
├── scripts/
│   ├── train_lead_scoring.py
│   └── score_new_data.py
└── src/
    └── lead_scoring_pipeline/
        ├── __init__.py
        ├── config.py
        ├── data.py
        ├── eda/
        ├── features/
        └── models/
```

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train the model

This reproduces the notebook workflow using Kaggle by default.

```bash
export PYTHONPATH=src
python scripts/train_lead_scoring.py
```

To drop `Tags` and rerun the model:

```bash
export PYTHONPATH=src
python scripts/train_lead_scoring.py --drop-cols Tags
```

To use a local CSV instead of Kaggle:

```bash
export PYTHONPATH=src
python scripts/train_lead_scoring.py --csv-path data/raw/Leads\ X\ Education.csv
```

## Score new data

```bash
export PYTHONPATH=src
python scripts/score_new_data.py --input-csv path/to/new_rows.csv
```

## Notes

- The reusable logic was extracted with minimal behavioral changes.
- The notebook still contains exploratory cells and ad hoc experimentation that are not ideal for production use.
- The training script chooses the best `C` from the tuning grid by validation AUC unless `--chosen-c` is supplied.
- Artifacts are serialized to `outputs/models/lead_scoring_pipeline.pkl`.

## Git workflow

```bash
git init
git add .
git commit -m "Initial refactor of notebook into package structure"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```
