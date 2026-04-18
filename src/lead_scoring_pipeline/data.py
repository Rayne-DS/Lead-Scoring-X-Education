from __future__ import annotations

import os
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd


def download_kaggle_leads_dataset() -> Path:
    """Download the notebook's Kaggle dataset and return the CSV path."""
    dataset_dir = Path(kagglehub.dataset_download("lakshmikalyan/lead-scoring-x-online-education"))
    return dataset_dir / "Leads X Education.csv"


def load_leads_data(csv_path: str | os.PathLike | None = None) -> pd.DataFrame:
    """Load the lead scoring dataset from an explicit path or Kaggle."""
    if csv_path is None:
        csv_path = download_kaggle_leads_dataset()
    return pd.read_csv(csv_path)


def clean_leads_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook's initial data cleaning step."""
    out = df.copy()
    out.replace({"Select": np.nan}, inplace=True)
    return out
