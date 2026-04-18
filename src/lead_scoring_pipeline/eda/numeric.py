import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def run_numeric_eda(
    df: pd.DataFrame,
    target: str = "Converted",
    positive_class=1,
    exclude_cols: list | None = None,
    max_cols: int | None = None,
    bins: int = 30,
    qcut_bins: int = 10,
    min_non_null: int = 20,
    show_hist: bool = True,
    show_boxplot: bool = True,
    show_binned_rate: bool = True,
    show_summary_table: bool = True,
    figsize_per_col: tuple = (16, 4)
) -> pd.DataFrame:
    """
    Run reusable exploratory data analysis on numeric columns.

    For each numeric column, this function can:
    1. Print a clean numeric summary table
    2. Plot histogram by target class
    3. Plot boxplot against the target
    4. Plot binned conversion rate using quantile bins

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    target : str, default="Converted"
        Target column used for target-aware analysis.

    positive_class : any, default=1
        Value in the target column that represents a positive outcome.

    exclude_cols : list | None, default=None
        Columns to exclude from numeric EDA.

    max_cols : int | None, default=None
        Maximum number of numeric columns to process.

    bins : int, default=30
        Number of bins for histograms.

    qcut_bins : int, default=10
        Number of quantile bins for the binned conversion-rate chart.

    min_non_null : int, default=20
        Minimum non-null observations required to analyze a numeric column.

    show_hist : bool, default=True
        Whether to show histogram split by target.

    show_boxplot : bool, default=True
        Whether to show boxplot by target.

    show_binned_rate : bool, default=True
        Whether to show binned conversion-rate chart.

    show_summary_table : bool, default=True
        Whether to print the summary table.

    figsize_per_col : tuple, default=(16, 4)
        Figure size for each numeric column row of plots.

    Returns
    -------
    pd.DataFrame
        Summary DataFrame for all processed numeric columns.

    Notes
    -----
    - Missing values are excluded from plots that require numeric values.
    - The binned conversion plot uses qcut, so duplicate edges may reduce
      the actual number of bins.
    - ID-like fields such as lead numbers are numeric but usually not useful
      for behavioral analysis; exclude them explicitly when needed.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("`df` must be a pandas DataFrame.")
    if target not in df.columns:
        raise ValueError(f"Target column `{target}` not found in DataFrame.")
    if bins < 1:
        raise ValueError("`bins` must be at least 1.")
    if qcut_bins < 2:
        raise ValueError("`qcut_bins` must be at least 2.")
    if min_non_null < 1:
        raise ValueError("`min_non_null` must be at least 1.")

    exclude_cols = exclude_cols or []

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target and c not in exclude_cols]

    if max_cols is not None:
        numeric_cols = numeric_cols[:max_cols]

    if not numeric_cols:
        print("No numeric columns available for analysis.")
        return pd.DataFrame()

    overall_rows = []

    for col in numeric_cols:
        non_null = df[col].notna().sum()
        missing = df[col].isna().sum()
        missing_pct = df[col].isna().mean()

        if non_null < min_non_null:
            print(f"\n=== {col} ===")
            print(f"Skipped: only {non_null} non-null values (< {min_non_null}).")
            continue

        series = df[col].dropna()

        row = {
            "column": col,
            "dtype": str(df[col].dtype),
            "non_null_count": non_null,
            "missing_count": missing,
            "missing_pct": missing_pct,
            "n_unique": series.nunique(),
            "mean": series.mean(),
            "std": series.std(),
            "min": series.min(),
            "p25": series.quantile(0.25),
            "median": series.median(),
            "p75": series.quantile(0.75),
            "max": series.max(),
            "skew": series.skew(),
        }

        # Optional target-aware stats
        if df[target].notna().any():
            temp = df[[col, target]].dropna().copy()
            if not temp.empty:
                neg = temp.loc[temp[target] != positive_class, col]
                pos = temp.loc[temp[target] == positive_class, col]

                row["mean_negative"] = neg.mean() if len(neg) else np.nan
                row["mean_positive"] = pos.mean() if len(pos) else np.nan
                row["median_negative"] = neg.median() if len(neg) else np.nan
                row["median_positive"] = pos.median() if len(pos) else np.nan
                row["positive_rate_non_null"] = (temp[target] == positive_class).mean()

        overall_rows.append(row)

        if show_summary_table:
            summary_one = pd.DataFrame([row]).T
            summary_one.columns = ["value"]
            print(f"\n=== {col} ===")
            print(summary_one)

        n_plots = sum([show_hist, show_boxplot, show_binned_rate])
        if n_plots == 0:
            continue

        fig, axes = plt.subplots(
            1,
            n_plots,
            figsize=(figsize_per_col[0], figsize_per_col[1]),
        )
        if n_plots == 1:
            axes = [axes]

        ax_idx = 0

        # 1) Histogram by target
        if show_hist:
            ax = axes[ax_idx]
            temp = df[[col, target]].dropna().copy()

            neg = temp.loc[temp[target] != positive_class, col]
            pos = temp.loc[temp[target] == positive_class, col]

            ax.hist(neg, bins=bins, alpha=0.6, label=f"Not {positive_class}")
            ax.hist(pos, bins=bins, alpha=0.6, label=f"{positive_class}")
            ax.set_title(f"{col} Distribution by Target", fontsize=12, weight="bold")
            ax.set_xlabel(col)
            ax.set_ylabel("Count")
            ax.legend()
            ax.grid(axis="y", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax_idx += 1

        # 2) Boxplot by target
        if show_boxplot:
            ax = axes[ax_idx]
            temp = df[[col, target]].dropna().copy()

            neg = temp.loc[temp[target] != positive_class, col].values
            pos = temp.loc[temp[target] == positive_class, col].values

            data = []
            labels = []
            if len(neg):
                data.append(neg)
                labels.append("Non-converted")
            if len(pos):
                data.append(pos)
                labels.append("Converted")

            ax.boxplot(data, labels=labels, vert=True)
            ax.set_title(f"{col} vs Target", fontsize=12, weight="bold")
            ax.set_ylabel(col)
            ax.grid(axis="y", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax_idx += 1

        # 3) Binned conversion rate
        if show_binned_rate:
            ax = axes[ax_idx]
            temp = df[[col, target]].dropna().copy()

            try:
                temp["bin"] = pd.qcut(temp[col], q=qcut_bins, duplicates="drop")
                summary_bin = (
                    temp.groupby("bin", observed=False)[target]
                    .agg(
                        count="size",
                        conversion_rate=lambda x: (x == positive_class).mean()
                    )
                    .reset_index()
                )

                labels = [str(x) for x in summary_bin["bin"]]
                bars = ax.bar(range(len(summary_bin)), summary_bin["conversion_rate"])

                ax.set_xticks(range(len(summary_bin)))
                ax.set_xticklabels(labels, rotation=45, ha="right")
                ax.yaxis.set_major_formatter(PercentFormatter(1.0))
                ax.set_ylim(0, min(1.05, max(0.05, summary_bin["conversion_rate"].max() * 1.2)))
                ax.set_title(f"{col} → Conversion Rate by Quantile Bin", fontsize=12, weight="bold")
                ax.set_xlabel(col)
                ax.set_ylabel("Conversion Rate")
                ax.grid(axis="y", alpha=0.25)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

                for i, (rate, count) in enumerate(zip(summary_bin["conversion_rate"], summary_bin["count"])):
                    ax.text(
                        i,
                        rate,
                        f"{rate*100:.1f}%\nN={count}",
                        ha="center",
                        va="bottom",
                        fontsize=9
                    )

            except ValueError:
                ax.text(
                    0.5,
                    0.5,
                    "Not enough unique values for quantile binning",
                    ha="center",
                    va="center",
                    transform=ax.transAxes
                )
                ax.set_title(f"{col} → Conversion Rate by Quantile Bin", fontsize=12, weight="bold")
                ax.axis("off")

            ax_idx += 1

        fig.suptitle(f"Numeric EDA: {col}", fontsize=14, weight="bold", y=1.02)
        plt.tight_layout()
        plt.show()

    summary_df = pd.DataFrame(overall_rows)

    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            by=["missing_pct", "skew"],
            ascending=[True, False],
            key=lambda s: s.abs() if s.name == "skew" else s
        ).reset_index(drop=True)

    return summary_df
