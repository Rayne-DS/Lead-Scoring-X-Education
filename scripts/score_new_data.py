from __future__ import annotations

import argparse
import pickle

import pandas as pd

from lead_scoring_pipeline.data import clean_leads_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score new rows with the trained lead scoring pipeline.")
    parser.add_argument("--input-csv", required=True, help="CSV file containing rows to score.")
    parser.add_argument("--model-path", default="outputs/models/lead_scoring_pipeline.pkl", help="Path to the trained pipeline pickle.")
    parser.add_argument("--output-csv", default="outputs/reports/scored_rows.csv", help="Path to save scored rows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.model_path, "rb") as f:
        artifact = pickle.load(f)

    df = pd.read_csv(args.input_csv)
    df = clean_leads_data(df)

    drop_cols = [c for c in artifact["drop_cols"] if c in df.columns]
    X = df.drop(columns=drop_cols, errors="ignore")

    X_fe = artifact["feature_engineer"].transform(X)
    X_sel = X_fe[:, artifact["selected_idx"]]
    scores = artifact["final_model"].predict_proba(X_sel)[:, 1]

    out = df.copy()
    out["predicted_probability"] = scores
    out.to_csv(args.output_csv, index=False)

    print(f"Scored rows saved to {args.output_csv}")


if __name__ == "__main__":
    main()
