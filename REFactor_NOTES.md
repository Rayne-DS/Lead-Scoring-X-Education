# Refactor Notes

This project was converted directly from the uploaded notebook.

## What stayed the same
- Core EDA logic
- Tabular feature engineering behavior
- L1 feature selection helper
- Coefficient plotting
- Full binary-classifier evaluation workflow

## What changed
- Notebook code was split into importable modules
- A training entrypoint was added under `scripts/train_lead_scoring.py`
- Data loading and cleaning were centralized in `src/lead_scoring_pipeline/data.py`
- The original notebook was copied into `notebooks/` for reference

## Recommended next upgrades
- Add unit tests for `TabularFeatureEngineer`
- Save plots under `outputs/figures/` instead of only showing them
- Move chosen hyperparameters into a YAML config
- Add a proper sklearn `Pipeline` wrapper around feature engineering and modeling
