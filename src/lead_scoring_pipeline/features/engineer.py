import numpy as np
import pandas as pd

from itertools import combinations
from sklearn.preprocessing import OneHotEncoder


class TabularFeatureEngineer:
    """
    Engineer tabular features for classical ML workflows.

    This transformer can:
    1. Bin numeric columns into categorical intervals
    2. Compress high-cardinality categorical columns
    3. Group infrequent categories into a shared '__RARE__' bucket
    4. Create pairwise interaction features between categorical-like columns
    5. One-hot encode selected columns
    6. Optionally pass original numeric columns through to the final matrix

    Typical workflow
    ----------------
    >>> fe = TabularFeatureEngineer(
    ...     numeric_bin_cols=["tenure", "MonthlyCharges"],
    ...     bins={"tenure": 4, "MonthlyCharges": 6},
    ...     high_cardinality_max_unique=10,
    ...     high_cardinality_top_n=8,
    ...     high_cardinality_min_freq=0.01,
    ...     rare_cutoff=0.01,
    ...     return_dense=True
    ... )
    >>> X_train_out = fe.fit_transform(X_train)
    >>> X_test_out = fe.transform(X_test)

    Parameters
    ----------
    numeric_bin_cols : list[str] | None, default=None
        Numeric columns to convert into binned categorical features.
        Each generated feature is named '<col>_bin'.

    bins : int | dict, default=5
        Binning specification for `numeric_bin_cols`.

    interaction_cols : list[str] | None, default=None
        Columns eligible for automatic pairwise interaction creation.
        If None, categorical-like columns are inferred during fit.

    interaction_only_from_list : list[tuple[str, str]] | None, default=None
        Explicit interaction pairs to create.
        If provided, overrides automatic pairwise interaction generation.

    encode_cols : list[str] | None, default=None
        Columns to one-hot encode.
        If None, all object/category/string columns present after preprocessing
        are encoded.

    keep_original_numeric : bool, default=True
        Whether to include original numeric columns as passthrough features.

    keep_original_categorical : bool, default=False
        Reserved for future behavior. Raw categorical columns are not returned
        directly unless encoded.

    rare_cutoff : float | None, default=None
        Frequency threshold for grouping infrequent categories into '__RARE__'.

    high_cardinality_max_unique : int | None, default=None
        If provided, categorical columns with more than this many unique values
        are considered high-cardinality and eligible for compression.

    high_cardinality_top_n : int | None, default=None
        For high-cardinality columns, keep the top N most frequent categories.

    high_cardinality_min_freq : float | None, default=None
        For high-cardinality columns, also keep categories with relative
        frequency >= this threshold.

    high_cardinality_exclude_cols : list[str] | None, default=None
        Categorical columns to exclude from automatic high-cardinality
        compression.

    return_dense : bool, default=False
        If True, return a pandas DataFrame with dense encoded columns.
        If False, return a SciPy CSR sparse matrix when encoded features exist.

    drop : {'first', 'if_binary'} | None, default=None
        Passed to sklearn's OneHotEncoder.

    handle_unknown : {'error', 'ignore', 'infrequent_if_exist', 'warn'}, default='ignore'
        Passed to sklearn's OneHotEncoder.

    Notes
    -----
    Best practices:
    - Exclude identifiers such as customer IDs, policy numbers, or lead numbers.
    - Fit on training data only, then transform validation/test sets.
    - Be cautious with interaction creation: feature count can grow quickly.
    - High-cardinality compression should usually happen before rare grouping.
    """

    MISSING_TOKEN = "__MISSING__"
    RARE_TOKEN = "__RARE__"
    OTHER_TOKEN = "__OTHER__"
    INTERACTION_SEP = " | "

    def __init__(
        self,
        numeric_bin_cols=None,
        bins=5,
        interaction_cols=None,
        interaction_only_from_list=None,
        encode_cols=None,
        keep_original_numeric=True,
        keep_original_categorical=False,
        rare_cutoff=None,
        high_cardinality_max_unique=None,
        high_cardinality_top_n=None,
        high_cardinality_min_freq=None,
        high_cardinality_exclude_cols=None,
        return_dense=False,
        drop=None,
        handle_unknown="ignore",
    ):
        self.numeric_bin_cols = numeric_bin_cols or []
        self.bins = bins
        self.interaction_cols = interaction_cols
        self.interaction_only_from_list = interaction_only_from_list
        self.encode_cols = encode_cols
        self.keep_original_numeric = keep_original_numeric
        self.keep_original_categorical = keep_original_categorical
        self.rare_cutoff = rare_cutoff

        self.high_cardinality_max_unique = high_cardinality_max_unique
        self.high_cardinality_top_n = high_cardinality_top_n
        self.high_cardinality_min_freq = high_cardinality_min_freq
        self.high_cardinality_exclude_cols = high_cardinality_exclude_cols or []

        self.return_dense = return_dense
        self.drop = drop
        self.handle_unknown = handle_unknown

        # fitted attributes
        self.bin_edges_ = {}
        self.rare_maps_ = {}
        self.high_cardinality_maps_ = {}
        self.generated_bin_cols_ = []
        self.generated_interaction_cols_ = []
        self.final_encode_cols_ = []
        self.numeric_passthrough_cols_ = []
        self.feature_names_out_ = None
        self.encoder_ = None
        self.numeric_fill_values_ = {}

        # internal fitted config
        self._inferred_interaction_cols_ = []
        self._is_fitted = False

    def _validate_inputs(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if X.columns.duplicated().any():
            dupes = X.columns[X.columns.duplicated()].tolist()
            raise ValueError(f"X contains duplicate column names: {dupes}")

        if self.rare_cutoff is not None and not (0 < self.rare_cutoff < 1):
            raise ValueError("rare_cutoff must be between 0 and 1.")

        if self.high_cardinality_min_freq is not None and not (0 < self.high_cardinality_min_freq < 1):
            raise ValueError("high_cardinality_min_freq must be between 0 and 1.")

        if self.high_cardinality_max_unique is not None and self.high_cardinality_max_unique < 1:
            raise ValueError("high_cardinality_max_unique must be >= 1.")

        if self.high_cardinality_top_n is not None and self.high_cardinality_top_n < 1:
            raise ValueError("high_cardinality_top_n must be >= 1.")

        if self.drop not in (None, "first", "if_binary"):
            raise ValueError("drop must be None, 'first', or 'if_binary'.")

        if self.interaction_only_from_list is not None:
            for pair in self.interaction_only_from_list:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(
                        "interaction_only_from_list must contain 2-item tuples/lists."
                    )

    @staticmethod
    def _ensure_string_series(s: pd.Series, missing_token: str) -> pd.Series:
        return s.fillna(missing_token).astype(str)

    def _get_bin_spec(self, col: str):
        if isinstance(self.bins, dict):
            return self.bins.get(col, 5)
        return self.bins

    def _fit_bin_edges(self, s: pd.Series, spec) -> np.ndarray:
        s_nonnull = s.dropna()

        if s_nonnull.empty:
            return np.array([-np.inf, np.inf], dtype=float)

        if isinstance(spec, (list, tuple, np.ndarray)):
            edges = np.array(spec, dtype=float)
            edges = np.unique(edges)

            if len(edges) < 2:
                raise ValueError(
                    f"Custom bin edges for column '{s.name}' must have at least 2 unique values."
                )

            if edges[0] != -np.inf:
                edges = np.insert(edges, 0, -np.inf)
            if edges[-1] != np.inf:
                edges = np.append(edges, np.inf)

            return edges

        q = int(spec)
        if q < 2:
            raise ValueError(f"Bin count for column '{s.name}' must be >= 2.")

        quantiles = np.linspace(0, 1, q + 1)
        edges = s_nonnull.quantile(quantiles).to_numpy()
        edges = np.unique(edges)

        if len(edges) < 2:
            min_val = s_nonnull.min()
            max_val = s_nonnull.max()

            if min_val == max_val:
                return np.array([-np.inf, np.inf], dtype=float)

            edges = np.array([min_val, max_val], dtype=float)

        edges[0] = -np.inf
        edges[-1] = np.inf

        return edges

    def _apply_binning(self, s: pd.Series, edges: np.ndarray, out_col: str) -> pd.Series:
        binned = pd.cut(
            s,
            bins=edges,
            include_lowest=True,
            duplicates="drop",
        )
        binned = binned.astype(str)
        binned = binned.where(~s.isna(), other=self.MISSING_TOKEN)
        return binned.rename(out_col)

    def _fit_rare_map(self, s: pd.Series) -> set:
        freq = s.value_counts(normalize=True, dropna=False)
        keep = freq[freq >= self.rare_cutoff].index.tolist()
        return set(keep)

    def _apply_rare_map(self, s: pd.Series, keep_set: set) -> pd.Series:
        return s.where(s.isin(keep_set), other=self.RARE_TOKEN)

    def _should_compress_high_cardinality(self, s: pd.Series, col: str) -> bool:
        if col in self.high_cardinality_exclude_cols:
            return False
        if self.high_cardinality_max_unique is None:
            return False
        return s.nunique(dropna=False) > self.high_cardinality_max_unique

    def _fit_high_cardinality_map(self, s: pd.Series) -> set:
        """
        Learn which categories to keep for a high-cardinality column.

        Keep categories that satisfy either:
        - in top N by frequency
        - frequency >= min_freq
        """
        freq = s.value_counts(normalize=True, dropna=False)

        keep_set = set()

        if self.high_cardinality_top_n is not None:
            keep_set.update(freq.head(self.high_cardinality_top_n).index.tolist())

        if self.high_cardinality_min_freq is not None:
            keep_set.update(freq[freq >= self.high_cardinality_min_freq].index.tolist())

        keep_set.add(self.MISSING_TOKEN)
        return keep_set

    def _apply_high_cardinality_map(self, s: pd.Series, keep_set: set) -> pd.Series:
        return s.where(s.isin(keep_set), other=self.OTHER_TOKEN)

    def _compress_high_cardinality(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Compress long-tail categorical columns into a shared __OTHER__ bucket.

        This is learned on train only during fit, then applied unchanged during transform.
        """
        X = X.copy()

        cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()

        for col in cat_cols:
            s = self._ensure_string_series(X[col], self.MISSING_TOKEN)

            if fit:
                if self._should_compress_high_cardinality(s, col):
                    self.high_cardinality_maps_[col] = self._fit_high_cardinality_map(s)

            if col in self.high_cardinality_maps_:
                s = self._apply_high_cardinality_map(s, self.high_cardinality_maps_[col])

            X[col] = s

        return X

    def _build_interactions(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        self.generated_interaction_cols_ = []

        if self.interaction_only_from_list is not None:
            pairs = list(self.interaction_only_from_list)
        else:
            if not self._inferred_interaction_cols_:
                return X
            pairs = list(combinations(self._inferred_interaction_cols_, 2))

        for c1, c2 in pairs:
            if c1 not in X.columns or c2 not in X.columns:
                continue

            new_col = f"{c1}__X__{c2}"
            X[new_col] = (
                self._ensure_string_series(X[c1], self.MISSING_TOKEN)
                + self.INTERACTION_SEP
                + self._ensure_string_series(X[c2], self.MISSING_TOKEN)
            )
            self.generated_interaction_cols_.append(new_col)

        return X

    def _prepare_base(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        X = X.copy()

        # 1) Generate numeric bins
        generated_bin_cols = []
        for col in self.numeric_bin_cols:
            if col not in X.columns:
                continue

            if fit:
                edges = self._fit_bin_edges(X[col], self._get_bin_spec(col))
                self.bin_edges_[col] = edges
            else:
                if col not in self.bin_edges_:
                    continue
                edges = self.bin_edges_[col]

            out_col = f"{col}_bin"
            X[out_col] = self._apply_binning(X[col], edges, out_col)
            generated_bin_cols.append(out_col)

        if fit:
            self.generated_bin_cols_ = generated_bin_cols

        # 2) Compress high-cardinality categoricals before rare grouping/interactions
        X = self._compress_high_cardinality(X, fit=fit)

        # 3) Infer interaction columns once during fit
        if fit:
            if self.interaction_cols is None:
                inferred_cats = X.select_dtypes(
                    include=["object", "category", "string"]
                ).columns.tolist()
                self._inferred_interaction_cols_ = inferred_cats + generated_bin_cols
            else:
                self._inferred_interaction_cols_ = [
                    c for c in self.interaction_cols if c in X.columns
                ]

        # 4) Rare-category grouping
        candidate_cat_cols = X.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        if self.rare_cutoff is not None:
            for col in candidate_cat_cols:
                X[col] = self._ensure_string_series(X[col], self.MISSING_TOKEN)

                if fit:
                    self.rare_maps_[col] = self._fit_rare_map(X[col])

                if col in self.rare_maps_:
                    X[col] = self._apply_rare_map(X[col], self.rare_maps_[col])

        # 5) Build interactions
        X = self._build_interactions(X)

        return X

    def fit(self, X: pd.DataFrame, y=None):
        self._validate_inputs(X)

        X = self._prepare_base(X, fit=True)

        if self.encode_cols is not None:
            self.final_encode_cols_ = [c for c in self.encode_cols if c in X.columns]
        else:
            self.final_encode_cols_ = X.select_dtypes(
                include=["object", "category", "string"]
            ).columns.tolist()

        if self.keep_original_numeric:
            self.numeric_passthrough_cols_ = X.select_dtypes(include=["number"]).columns.tolist()
        else:
            self.numeric_passthrough_cols_ = []

        # Learn numeric fill values on train only
        if self.numeric_passthrough_cols_:
            self.numeric_fill_values_ = (
                X[self.numeric_passthrough_cols_]
                .apply(pd.to_numeric, errors="coerce")
                .median(numeric_only=True)
                .to_dict()
            )
        else:
            self.numeric_fill_values_ = {}

        self.encoder_ = OneHotEncoder(
            handle_unknown=self.handle_unknown,
            sparse_output=True,
            drop=self.drop,
        )

        if self.final_encode_cols_:
            X_fit_enc = X[self.final_encode_cols_].copy()
            for col in self.final_encode_cols_:
                X_fit_enc[col] = self._ensure_string_series(X_fit_enc[col], self.MISSING_TOKEN)

            self.encoder_.fit(X_fit_enc)
            encoded_feature_names = self.encoder_.get_feature_names_out(self.final_encode_cols_).tolist()
        else:
            encoded_feature_names = []

        self.feature_names_out_ = np.array(
            self.numeric_passthrough_cols_ + encoded_feature_names,
            dtype=object,
        )

        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame):
        if not self._is_fitted:
            raise RuntimeError("This TabularFeatureEngineer instance is not fitted yet.")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        X = self._prepare_base(X, fit=False)

        for col in self.final_encode_cols_:
            if col not in X.columns:
                X[col] = self.MISSING_TOKEN

        if self.final_encode_cols_:
            X_enc_input = X[self.final_encode_cols_].copy()
            for col in self.final_encode_cols_:
                X_enc_input[col] = self._ensure_string_series(X_enc_input[col], self.MISSING_TOKEN)

            X_enc = self.encoder_.transform(X_enc_input)
            encoded_feature_names = self.encoder_.get_feature_names_out(self.final_encode_cols_)
        else:
            X_enc = None
            encoded_feature_names = np.array([], dtype=object)

        X_num = pd.DataFrame(index=X.index)
        if self.numeric_passthrough_cols_:
            existing_numeric_cols = [c for c in self.numeric_passthrough_cols_ if c in X.columns]
            missing_numeric_cols = [c for c in self.numeric_passthrough_cols_ if c not in X.columns]

            X_num = X[existing_numeric_cols].copy()

            for col in missing_numeric_cols:
                X_num[col] = np.nan

            X_num = X_num[self.numeric_passthrough_cols_]
            X_num = X_num.apply(pd.to_numeric, errors="coerce")
            X_num = X_num.fillna(self.numeric_fill_values_)

        if self.return_dense:
            encoded_df = pd.DataFrame(index=X.index)
            if X_enc is not None:
                encoded_df = pd.DataFrame(
                    X_enc.toarray(),
                    columns=encoded_feature_names,
                    index=X.index,
                )
            return pd.concat([X_num, encoded_df], axis=1)

        if X_enc is None:
            return X_num.to_numpy()

        from scipy import sparse

        if not X_num.empty:
            X_num_sparse = sparse.csr_matrix(X_num.to_numpy())
            return sparse.hstack([X_num_sparse, X_enc], format="csr")

        return X_enc

    def fit_transform(self, X: pd.DataFrame, y=None):
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self) -> np.ndarray:
        if self.feature_names_out_ is None:
            raise RuntimeError("Feature names are not available before fitting.")
        return self.feature_names_out_
