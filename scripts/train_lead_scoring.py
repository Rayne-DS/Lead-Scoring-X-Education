from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from lead_scoring_pipeline.config import (
    C_GRID,
    DEFAULT_ID_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALIDATION_SIZE_WITHIN_TRAIN_VAL,
)
from lead_scoring_pipeline.data import clean_leads_data, load_leads_data
from lead_scoring_pipeline.features.engineer import TabularFeatureEngineer
from lead_scoring_pipeline.features.select import select_features_l1
from lead_scoring_pipeline.models.evaluate import evaluate_binary_classifier
from lead_scoring_pipeline.models.plots import plot_model_coefficients


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the lead scoring model from the refactored notebook.")
    parser.add_argument("--csv-path", type=str, default=None, help="Optional local CSV path. If omitted, downloads from Kaggle.")
    parser.add_argument("--drop-cols", nargs="*", default=None, help="Extra columns to drop before modeling, e.g. Tags.")
    parser.add_argument("--c-grid", nargs="*", type=float, default=C_GRID, help="Candidate C values for L1 feature selection.")
    parser.add_argument("--chosen-c", type=float, default=None, help="Override automatic best-C choice with a fixed value.")
    parser.add_argument("--bins", type=int, default=10, help="Number of numeric bins for TabularFeatureEngineer.")
    parser.add_argument("--rare-cutoff", type=float, default=0.03, help="Rare-category cutoff used in feature engineering.")
    parser.add_argument("--top-n-high-card", type=int, default=5, help="Top-N values kept when compressing high-cardinality features.")
    parser.add_argument("--high-card-max-unique", type=int, default=10, help="High-cardinality threshold.")
    parser.add_argument("--high-card-min-freq", type=float, default=0.02, help="Minimum frequency for high-cardinality compression.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for model artifacts and reports.")
    parser.add_argument("--no-plots", action="store_true", help="Disable evaluation plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    (output_dir / "reports").mkdir(parents=True, exist_ok=True)

    df = load_leads_data(args.csv_path)
    df = clean_leads_data(df)

    drop_cols = DEFAULT_ID_COLUMNS + (args.drop_cols or [])
    X = df.drop(columns=[TARGET_COLUMN] + drop_cols)
    y = df[TARGET_COLUMN]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VALIDATION_SIZE_WITHIN_TRAIN_VAL,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    numeric_cols = X_train.select_dtypes(include="number").columns.tolist()

    fe = TabularFeatureEngineer(
        numeric_bin_cols=numeric_cols,
        bins=args.bins,
        rare_cutoff=args.rare_cutoff,
        high_cardinality_max_unique=args.high_card_max_unique,
        high_cardinality_top_n=args.top_n_high_card,
        high_cardinality_min_freq=args.high_card_min_freq,
        keep_original_numeric=True,
        return_dense=False,
    )

    X_train_fe = fe.fit_transform(X_train)
    X_val_fe = fe.transform(X_val)
    X_test_fe = fe.transform(X_test)
    feature_names = fe.get_feature_names_out()

    tuning_rows = []
    for c in args.c_grid:
        selected_idx, _, _ = select_features_l1(
            X_train_fe,
            y_train,
            C=c,
            feature_names=feature_names,
            verbose=False,
        )

        X_train_sel = X_train_fe[:, selected_idx]
        X_val_sel = X_val_fe[:, selected_idx]

        model = LogisticRegression(max_iter=2000)
        model.fit(X_train_sel, y_train)

        val_pred = model.predict_proba(X_val_sel)[:, 1]
        auc = roc_auc_score(y_val, val_pred)

        tuning_rows.append({
            "C": c,
            "n_features": int(len(selected_idx)),
            "validation_auc": float(auc),
        })

    tuning_df = pd.DataFrame(tuning_rows).sort_values(
        ["validation_auc", "n_features"], ascending=[False, True]
    )
    tuning_df.to_csv(output_dir / "reports" / "c_tuning_results.csv", index=False)

    chosen_c = args.chosen_c if args.chosen_c is not None else float(tuning_df.iloc[0]["C"])

    selected_idx, l1_model, coef_df = select_features_l1(
        X_train_fe,
        y_train,
        C=chosen_c,
        feature_names=feature_names,
        top_n=20,
        verbose=True,
    )
    coef_df.to_csv(output_dir / "reports" / "l1_coefficients_full.csv", index=False)

    selected_feature_names = feature_names[selected_idx]
    X_train_sel = X_train_fe[:, selected_idx]
    X_val_sel = X_val_fe[:, selected_idx]
    X_test_sel = X_test_fe[:, selected_idx]

    final_model = LogisticRegression(max_iter=2000)
    final_model.fit(X_train_sel, y_train)

    coefficient_df = plot_model_coefficients(
        model=final_model,
        feature_names=selected_feature_names,
        top_n=100,
        wrap_labels=True,
        save_path=str(output_dir / "reports" / "final_coefficients.csv"),
    )

    val_results = evaluate_binary_classifier(
        model=final_model,
        X=X_val_sel,
        y_true=y_val,
        dataset_name="Validation",
        plot=not args.no_plots,
    )
    test_results = evaluate_binary_classifier(
        model=final_model,
        X=X_test_sel,
        y_true=y_test,
        dataset_name="Test",
        plot=not args.no_plots,
    )

    artifact = {
        "feature_engineer": fe,
        "selected_idx": selected_idx,
        "selected_feature_names": selected_feature_names.tolist(),
        "l1_model": l1_model,
        "final_model": final_model,
        "drop_cols": drop_cols,
        "chosen_c": chosen_c,
    }
    with open(output_dir / "models" / "lead_scoring_pipeline.pkl", "wb") as f:
        pickle.dump(artifact, f)

    summary = {
        "chosen_c": chosen_c,
        "n_selected_features": int(len(selected_idx)),
        "validation_metrics": val_results["metrics"],
        "test_metrics": test_results["metrics"],
    }
    with open(output_dir / "reports" / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete.")
    print(f"Chosen C: {chosen_c}")
    print(f"Selected features: {len(selected_idx)}")
    print(f"Artifacts saved under: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
