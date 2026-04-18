import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_curve,
    precision_recall_curve
)
from sklearn.calibration import calibration_curve


def evaluate_binary_classifier(
    model=None,
    X=None,
    y_true=None,
    y_score=None,
    threshold=0.50,
    thresholds_to_try=None,
    n_bins=10,
    dataset_name="Validation",
    positive_label=1,
    plot=True,
    print_summary=True,
    return_predictions=True,
    score_decimals=4
):
    """
    Comprehensive evaluation function for binary classification models.

    Supports either:
    1. A fitted model + X + y_true
    2. Directly supplied predicted probabilities via y_score + y_true

    Evaluates:
    - ROC AUC, PR AUC, log loss, Brier score
    - Accuracy, balanced accuracy, precision, recall, F1, MCC
    - Confusion matrix
    - Classification report
    - Threshold sweep table
    - Decile / lift table
    - ROC curve
    - Precision-Recall curve
    - Score distribution
    - Calibration curve

    Parameters
    ----------
    model : fitted estimator, optional
        Fitted binary classifier with predict_proba() or decision_function().

    X : array-like or sparse matrix, optional
        Feature matrix used for prediction.

    y_true : array-like
        Ground-truth binary target values.

    y_score : array-like, optional
        Predicted probabilities for the positive class.

    threshold : float, default=0.50
        Threshold used to convert probabilities into class predictions.

    thresholds_to_try : list[float] or None, default=None
        Thresholds to evaluate in the threshold sweep table.

    n_bins : int, default=10
        Number of quantile bins for decile/lift analysis and calibration.

    dataset_name : str, default="Validation"
        Label used in printed output and plot titles.

    positive_label : int or str, default=1
        Label considered the positive class.

    plot : bool, default=True
        Whether to display evaluation plots.

    print_summary : bool, default=True
        Whether to print detailed output.

    return_predictions : bool, default=True
        Whether to include row-level predictions in returned dictionary.

    score_decimals : int, default=4
        Decimal precision for printed metrics.

    Returns
    -------
    results : dict
        Dictionary containing metrics, tables, curves, and optional predictions.

    Notes
    -----
    For lead scoring / conversion modeling, focus especially on:
    - ROC AUC
    - PR AUC
    - top-bucket lift
    - threshold tradeoff
    - calibration quality
    """

    def _interpret_metrics(metrics_dict, decile_df):
        """Print metric-by-metric interpretations and an overall verdict."""
        auc = metrics_dict["roc_auc"]
        pr_auc = metrics_dict["pr_auc"]
        precision = metrics_dict["precision"]
        recall = metrics_dict["recall"]
        f1 = metrics_dict["f1"]
        mcc = metrics_dict["mcc"]
        logloss = metrics_dict["log_loss"]
        brier = metrics_dict["brier_score"]
        base_rate = metrics_dict["positive_rate"]
        balanced_acc = metrics_dict["balanced_accuracy"]
        top_lift = decile_df.iloc[0]["lift_vs_baseline"] if not decile_df.empty else np.nan
        top_bucket_rate = decile_df.iloc[0]["conversion_rate"] if not decile_df.empty else np.nan

        print("\nMetric interpretation")
        print("-" * 80)

        # ROC AUC
        if auc >= 0.95:
            print(f"ROC AUC ({auc:.3f}): Exceptional ranking power. The model separates classes extremely well.")
        elif auc >= 0.90:
            print(f"ROC AUC ({auc:.3f}): Very strong ranking performance.")
        elif auc >= 0.80:
            print(f"ROC AUC ({auc:.3f}): Good ranking quality.")
        elif auc >= 0.70:
            print(f"ROC AUC ({auc:.3f}): Moderate ranking quality. Usable, but there is room to improve.")
        else:
            print(f"ROC AUC ({auc:.3f}): Weak ranking performance.")

        # PR AUC
        pr_lift = pr_auc / base_rate if base_rate > 0 else np.nan
        if pr_auc >= 0.90:
            print(f"PR AUC ({pr_auc:.3f}): Excellent precision-recall tradeoff.")
        elif pr_auc >= 0.80:
            print(f"PR AUC ({pr_auc:.3f}): Strong positive-class detection.")
        elif pr_auc >= 0.60:
            print(f"PR AUC ({pr_auc:.3f}): Reasonable, but not outstanding.")
        else:
            print(f"PR AUC ({pr_auc:.3f}): Weak precision-recall performance.")
        print(f"  Lift over baseline positive rate: {pr_lift:.2f}x")

        # Accuracy / balanced accuracy
        if balanced_acc >= 0.90:
            print(f"Balanced Accuracy ({balanced_acc:.3f}): Excellent performance across both classes.")
        elif balanced_acc >= 0.80:
            print(f"Balanced Accuracy ({balanced_acc:.3f}): Strong class-balanced performance.")
        elif balanced_acc >= 0.70:
            print(f"Balanced Accuracy ({balanced_acc:.3f}): Moderate performance.")
        else:
            print(f"Balanced Accuracy ({balanced_acc:.3f}): Weak class-balanced performance.")

        # Precision
        if precision >= 0.90:
            print(f"Precision ({precision:.3f}): Very high. Positive predictions are highly reliable.")
        elif precision >= 0.75:
            print(f"Precision ({precision:.3f}): Good reliability.")
        elif precision >= 0.60:
            print(f"Precision ({precision:.3f}): Moderate reliability.")
        else:
            print(f"Precision ({precision:.3f}): Low. Too many false positives.")

        # Recall
        if recall >= 0.90:
            print(f"Recall ({recall:.3f}): Excellent coverage of actual positives.")
        elif recall >= 0.75:
            print(f"Recall ({recall:.3f}): Good positive capture.")
        elif recall >= 0.60:
            print(f"Recall ({recall:.3f}): Moderate capture of positives.")
        else:
            print(f"Recall ({recall:.3f}): Low. Many positives are being missed.")

        # F1
        if f1 >= 0.90:
            print(f"F1 ({f1:.3f}): Excellent balance between precision and recall.")
        elif f1 >= 0.80:
            print(f"F1 ({f1:.3f}): Strong balance between precision and recall.")
        elif f1 >= 0.70:
            print(f"F1 ({f1:.3f}): Moderate balance.")
        else:
            print(f"F1 ({f1:.3f}): Weak balance between precision and recall.")

        # MCC
        if mcc >= 0.80:
            print(f"MCC ({mcc:.3f}): Outstanding overall classification quality.")
        elif mcc >= 0.60:
            print(f"MCC ({mcc:.3f}): Strong overall model quality.")
        elif mcc >= 0.40:
            print(f"MCC ({mcc:.3f}): Moderate overall model quality.")
        else:
            print(f"MCC ({mcc:.3f}): Weak overall model quality.")

        # Log loss
        if logloss < 0.20:
            print(f"Log Loss ({logloss:.3f}): Excellent probability quality.")
        elif logloss < 0.40:
            print(f"Log Loss ({logloss:.3f}): Good probability estimates.")
        elif logloss < 0.60:
            print(f"Log Loss ({logloss:.3f}): Moderate probability quality.")
        else:
            print(f"Log Loss ({logloss:.3f}): Poor probability estimates.")

        # Brier score
        if brier < 0.06:
            print(f"Brier Score ({brier:.3f}): Very well-calibrated probabilities.")
        elif brier < 0.10:
            print(f"Brier Score ({brier:.3f}): Good calibration.")
        elif brier < 0.20:
            print(f"Brier Score ({brier:.3f}): Moderate calibration.")
        else:
            print(f"Brier Score ({brier:.3f}): Poor calibration.")

        # Decile / lift interpretation
        if not np.isnan(top_lift):
            if top_lift >= 3:
                print(f"Top bucket lift ({top_lift:.2f}x baseline): Excellent ranking usefulness.")
            elif top_lift >= 2:
                print(f"Top bucket lift ({top_lift:.2f}x baseline): Strong ranking usefulness.")
            elif top_lift >= 1.5:
                print(f"Top bucket lift ({top_lift:.2f}x baseline): Moderate ranking usefulness.")
            else:
                print(f"Top bucket lift ({top_lift:.2f}x baseline): Limited ranking separation.")
            print(f"Top bucket conversion rate: {top_bucket_rate:.2%} vs baseline {base_rate:.2%}")

        # Overall verdict
        print("\nOverall verdict")
        print("-" * 80)
        if auc >= 0.95 and precision >= 0.90 and recall >= 0.85 and mcc >= 0.80:
            print("Overall: This is an excellent classifier on this dataset.")
        elif auc >= 0.90 and f1 >= 0.80 and mcc >= 0.60:
            print("Overall: This is a strong classifier with good practical usefulness.")
        elif auc >= 0.80 and f1 >= 0.70:
            print("Overall: This is a decent model, but there is meaningful room to improve.")
        else:
            print("Overall: Model performance is weak or only moderately useful at this stage.")

    # Input validation
    if y_true is None:
        raise ValueError("y_true must be provided.")

    y_true = pd.Series(y_true).reset_index(drop=True)

    if y_score is None:
        if model is None or X is None:
            raise ValueError("Provide either (model and X) or y_score directly.")

        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X)[:, 1]
        elif hasattr(model, "decision_function"):
            raw_score = model.decision_function(X)
            y_score = 1 / (1 + np.exp(-raw_score))
        else:
            raise ValueError("Model must support predict_proba() or decision_function().")

    y_score = pd.Series(y_score).reset_index(drop=True)

    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length.")

    if thresholds_to_try is None:
        thresholds_to_try = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

    y_bin = (y_true == positive_label).astype(int)
    y_pred = (y_score >= threshold).astype(int)

    # Core metrics
    base_rate = y_bin.mean()

    metrics = {
        "dataset": dataset_name,
        "n_rows": len(y_bin),
        "positive_rate": base_rate,
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_bin, y_score),
        "pr_auc": average_precision_score(y_bin, y_score),
        "log_loss": log_loss(y_bin, y_score, labels=[0, 1]),
        "brier_score": brier_score_loss(y_bin, y_score),
        "accuracy": accuracy_score(y_bin, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_bin, y_pred),
        "precision": precision_score(y_bin, y_pred, zero_division=0),
        "recall": recall_score(y_bin, y_pred, zero_division=0),
        "f1": f1_score(y_bin, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_bin, y_pred)
    }

    cm = confusion_matrix(y_bin, y_pred)
    report_dict = classification_report(y_bin, y_pred, output_dict=True, zero_division=0)

    # Threshold sweep
    threshold_rows = []
    for t in thresholds_to_try:
        pred_t = (y_score >= t).astype(int)
        threshold_rows.append({
            "threshold": t,
            "accuracy": accuracy_score(y_bin, pred_t),
            "precision": precision_score(y_bin, pred_t, zero_division=0),
            "recall": recall_score(y_bin, pred_t, zero_division=0),
            "f1": f1_score(y_bin, pred_t, zero_division=0),
            "predicted_positive_rate": pred_t.mean()
        })

    threshold_table = pd.DataFrame(threshold_rows)

    # Decile / lift
    pred_df = pd.DataFrame({
        "actual": y_bin,
        "score": y_score
    })

    pred_df["bucket"] = pd.qcut(
        pred_df["score"],
        q=n_bins,
        labels=False,
        duplicates="drop"
    ) + 1

    decile_table = (
        pred_df.groupby("bucket")
        .agg(
            count=("actual", "size"),
            positives=("actual", "sum"),
            conversion_rate=("actual", "mean"),
            avg_score=("score", "mean"),
            min_score=("score", "min"),
            max_score=("score", "max")
        )
        .sort_index(ascending=False)
        .reset_index()
    )

    decile_table["baseline_rate"] = base_rate
    decile_table["lift_vs_baseline"] = decile_table["conversion_rate"] / base_rate
    decile_table["cumulative_count"] = decile_table["count"].cumsum()
    decile_table["cumulative_positives"] = decile_table["positives"].cumsum()
    decile_table["cumulative_positive_capture"] = (
        decile_table["cumulative_positives"] / decile_table["positives"].sum()
    )

    # ROC / PR data
    fpr, tpr, roc_thresholds = roc_curve(y_bin, y_score)
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_bin, y_score)

    roc_df = pd.DataFrame({
        "fpr": fpr,
        "tpr": tpr,
        "threshold": np.append(roc_thresholds, np.nan)[:len(fpr)]
    })

    pr_df = pd.DataFrame({
        "precision": precision_curve,
        "recall": recall_curve
    })

    # Calibration
    frac_pos, mean_pred = calibration_curve(y_bin, y_score, n_bins=n_bins, strategy="quantile")
    calibration_table = pd.DataFrame({
        "mean_predicted_probability": mean_pred,
        "observed_positive_rate": frac_pos
    })

    # Printed summary
    if print_summary:
        print("=" * 80)
        print(f"BINARY MODEL EVALUATION — {dataset_name}")
        print("=" * 80)

        print("\nTop-line metrics")
        print("-" * 80)
        for k in [
            "n_rows", "positive_rate", "threshold", "roc_auc", "pr_auc",
            "log_loss", "brier_score", "accuracy", "balanced_accuracy",
            "precision", "recall", "f1", "mcc"
        ]:
            val = metrics[k]
            if isinstance(val, float):
                print(f"{k:25}: {val:.{score_decimals}f}")
            else:
                print(f"{k:25}: {val}")

        print("\nConfusion matrix")
        print("-" * 80)
        print(cm)

        print("\nClassification report")
        print("-" * 80)
        print(classification_report(y_bin, y_pred, zero_division=0))

        print("\nThreshold sweep")
        print("-" * 80)
        print(threshold_table.round(4))

        print("\nTop decile / lift summary")
        print("-" * 80)
        print(decile_table.round(4))

        _interpret_metrics(metrics, decile_table)

    # Plots
    if plot:
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve — {dataset_name}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(6, 5))
        plt.plot(recall_curve, precision_curve, label=f"PR AUC = {metrics['pr_auc']:.3f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve — {dataset_name}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(7, 5))
        plt.hist(y_score[y_bin == 0], bins=30, alpha=0.6, label="Actual 0")
        plt.hist(y_score[y_bin == 1], bins=30, alpha=0.6, label="Actual 1")
        plt.xlabel("Predicted Probability")
        plt.ylabel("Count")
        plt.title(f"Score Distribution — {dataset_name}")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(8, 5))
        plt.bar(decile_table["bucket"].astype(str), decile_table["conversion_rate"])
        plt.axhline(base_rate, linestyle="--", label=f"Baseline = {base_rate:.2%}")
        plt.xlabel("Score Bucket (Higher Score = Leftmost Top Bucket in Table)")
        plt.ylabel("Conversion Rate")
        plt.title(f"Conversion Rate by Score Bucket — {dataset_name}")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(6, 5))
        plt.plot(
            calibration_table["mean_predicted_probability"],
            calibration_table["observed_positive_rate"],
            marker="o",
            label="Model"
        )
        plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Observed Positive Rate")
        plt.title(f"Calibration Curve — {dataset_name}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    results = {
        "metrics": metrics,
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "threshold_table": threshold_table,
        "decile_table": decile_table,
        "calibration_table": calibration_table,
        "roc_curve": roc_df,
        "pr_curve": pr_df
    }

    if return_predictions:
        results["predictions"] = pred_df.assign(predicted_class=y_pred)

    return results
