import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def plot_model_coefficients(
    model,
    feature_names,
    top_n=20,
    sort_by_abs=True,
    save_path=None,
    figsize=None,
    annotate=True,
    max_label_length=45,
    wrap_labels=False,
    font_size=10
):
    """
    Create a coefficient table and a readable horizontal bar chart for a fitted
    logistic regression model, using a red-to-green gradient centered at zero.

    Parameters
    ----------
    model : fitted sklearn model
        Must have attribute `.coef_`, such as LogisticRegression.

    feature_names : array-like
        Feature names aligned to the columns used to train the model.

    top_n : int or None, default=20
        Number of strongest features to plot based on absolute coefficient size.
        If None, plot all features.

    sort_by_abs : bool, default=True
        If True, rank features by absolute coefficient magnitude before taking top_n.

    save_path : str or None, default=None
        If provided, saves the coefficient table to CSV.

    figsize : tuple or None, default=None
        Figure size. If None, chosen automatically based on number of plotted features.

    annotate : bool, default=True
        Whether to place coefficient values at the end of each bar.

    max_label_length : int, default=45
        Maximum label length before truncation or wrapping.

    wrap_labels : bool, default=False
        If True, wraps long labels onto multiple lines.
        If False, truncates long labels with "...".

    font_size : int, default=10
        Font size for y-axis labels.

    Returns
    -------
    coef_df : pd.DataFrame
        DataFrame with columns:
        - feature
        - coefficient
        - abs_coefficient

    Notes
    -----
    - Positive coefficients push prediction toward class 1.
    - Negative coefficients push prediction away from class 1.
    - This function is best used after feature selection so the plot stays readable.
    """

    coefs = model.coef_.ravel()
    feature_names = list(feature_names)

    if len(feature_names) != len(coefs):
        raise ValueError(
            f"Length mismatch: feature_names has {len(feature_names)} values "
            f"but model has {len(coefs)} coefficients."
        )

    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs
    })
    coef_df["abs_coefficient"] = coef_df["coefficient"].abs()

    if sort_by_abs:
        coef_df = coef_df.sort_values("abs_coefficient", ascending=False)
    else:
        coef_df = coef_df.sort_values("coefficient", ascending=True)

    if top_n is not None:
        coef_df = coef_df.head(top_n)

    coef_df = coef_df.sort_values("coefficient", ascending=True).reset_index(drop=True)

    if save_path:
        coef_df.to_csv(save_path, index=False)

    def _format_label(label):
        label = str(label)
        if wrap_labels:
            return textwrap.fill(label, width=max_label_length)
        if len(label) > max_label_length:
            return label[: max_label_length - 3] + "..."
        return label

    plot_labels = [_format_label(x) for x in coef_df["feature"]]

    values = coef_df["coefficient"].values
    max_abs = np.max(np.abs(values)) if len(values) > 0 else 1

    # Diverging normalization centered at 0
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

    # Gradient colors: red for negative, green for positive
    colors = plt.cm.RdYlGn(norm(values))

    if figsize is None:
        figsize = (12, max(6, len(coef_df) * 0.45))

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.barh(plot_labels, values, color=colors)

    ax.axvline(0, linewidth=1)
    ax.set_title("Model Coefficients", fontsize=14, weight="bold")
    ax.set_xlabel("Coefficient")
    ax.set_ylabel("Feature")

    # Clean up chart
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=font_size)

    # Add coefficient labels
    if annotate:
        pad = max_abs * 0.02 if max_abs > 0 else 0.02

        for i, v in enumerate(values):
            if v >= 0:
                ax.text(v + pad, i, f"{v:.3f}", va="center", ha="left", fontsize=9)
            else:
                ax.text(v - pad, i, f"{v:.3f}", va="center", ha="right", fontsize=9)

    # Expand x-limits for text breathing room
    ax.set_xlim(-max_abs * 1.25, max_abs * 1.25)

    plt.tight_layout()
    plt.show()

    return coef_df
