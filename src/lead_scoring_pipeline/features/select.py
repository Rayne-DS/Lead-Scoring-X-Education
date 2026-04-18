import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def select_features_l1(
    X,
    y,
    C=0.1,
    max_iter=2000,
    feature_names=None,
    top_n=15,
    class_weight=None,
    verbose=True
):
    """
    Perform L1-based feature selection using logistic regression.

    This function fits a logistic regression model with L1 regularization,
    then keeps only features with non-zero coefficients.

    Parameters
    ----------
    X : array-like or sparse matrix of shape (n_samples, n_features)
        Input feature matrix.

    y : array-like of shape (n_samples,)
        Binary target variable.

    C : float, default=0.1
        Inverse regularization strength.
        Smaller values = stronger regularization = fewer selected features.

    max_iter : int, default=2000
        Maximum number of iterations for the logistic regression solver.

    feature_names : array-like or None, default=None
        Optional feature names aligned to columns of X.

    top_n : int, default=15
        Number of top positive, negative, and absolute-coefficient features to print.

    class_weight : dict, 'balanced', or None, default=None
        Passed to LogisticRegression. Use 'balanced' if classes are meaningfully imbalanced.

    verbose : bool, default=True
        Whether to print selection logs and summaries.

    Returns
    -------
    selected_idx : np.ndarray
        Indices of selected features (non-zero coefficients).

    model : LogisticRegression
        Fitted L1 logistic regression model.

    coef_df : pd.DataFrame
        DataFrame containing feature names, coefficients, and absolute coefficients
        for all features. If feature_names is None, generic names are used.

    Notes
    -----
    - This function should be fit on training data only.
    - After selection, subset validation/test sets using the returned indices.
    - L1 selection is useful, but final model performance should always be checked
      on validation data.
    """

    if verbose:
        print("=" * 60)
        print("L1 Feature Selection Starting...")
        print(f"Input shape: {X.shape}")
        print(f"Regularization (C): {C}")
        print("=" * 60)

    model = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=C,
        max_iter=max_iter,
        class_weight=class_weight
    )

    model.fit(X, y)

    coefs = model.coef_.ravel()
    selected_idx = np.where(coefs != 0)[0]
    dropped_idx = np.where(coefs == 0)[0]

    if feature_names is None:
        feature_names = np.array([f"feature_{i}" for i in range(len(coefs))])
    else:
        feature_names = np.array(feature_names)

    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs
    })
    coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)

    if verbose:
        print("\nSelection Summary:")
        print(f"Total features: {len(coefs)}")
        print(f"Selected features: {len(selected_idx)}")
        print(f"Dropped features: {len(dropped_idx)}")
        print(f"Sparsity: {100 * len(dropped_idx) / len(coefs):.2f}% zeros")

        if len(selected_idx) == 0:
            print("\nNo features were selected. Try increasing C.")
        else:
            pos_df = coef_df[coef_df["coefficient"] > 0].sort_values("coefficient", ascending=False)
            neg_df = coef_df[coef_df["coefficient"] < 0].sort_values("coefficient", ascending=True)

            print("\n🔥Top Positive Features:")
            for _, row in pos_df.head(top_n).iterrows():
                print(f"{row['feature']:50} {row['coefficient']:.4f}")

            print("\n❄️Top Negative Features:")
            for _, row in neg_df.head(top_n).iterrows():
                print(f"{row['feature']:50} {row['coefficient']:.4f}")

            print("\nStrongest Features Overall (|coef|):")
            for _, row in coef_df.head(top_n).iterrows():
                print(f"{row['feature']:50} {row['coefficient']:.4f}")

        print("\nL1 Feature Selection Complete")
        print("=" * 60)

    return selected_idx, model, coef_df
