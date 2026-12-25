# shared_methodology.py

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =====================================
# 1. General settings
# =====================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5


# =====================================
# 2. Load dataset
# =====================================

def load_data(path="data/Garment_Productivity_Clean.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])

    # Sort observations chronologically
    df = df.sort_values("date").reset_index(drop=True)

    return df


# =====================================
# 3. Identify feature columns
# =====================================

def get_feature_columns(X):
    numerical_features = X.select_dtypes(include=["number"]).columns.tolist()

    # Select all non-numeric, non-datetime columns (avoids pandas 3/4 str/object warnings)
    categorical_features = [
        col for col in X.columns
        if col not in numerical_features
        and not pd.api.types.is_datetime64_any_dtype(X[col])
    ]

    # Team is categorical even though it is stored as integers (1..12)
    if "team" in numerical_features:
        numerical_features.remove("team")
        categorical_features.append("team")

    return numerical_features, categorical_features


# =====================================
# 4. Chronological 80/20 Train/Test Split
# =====================================

def split_data(df):
    dates = pd.to_datetime(df["date"])
    unique_dates = np.sort(dates.unique())

    split_point = int(len(unique_dates) * (1 - TEST_SIZE))

    train_dates = unique_dates[:split_point]
    test_dates = unique_dates[split_point:]

    train_idx = np.where(dates.isin(train_dates))[0]
    test_idx = np.where(dates.isin(test_dates))[0]

    return train_idx, test_idx


# =====================================
# 5. Common 5-fold Time-Series CV
# =====================================

def get_cv_splits(df_train):
    dates = pd.to_datetime(df_train["date"])
    train_dates = np.sort(dates.unique())

    cv = TimeSeriesSplit(n_splits=N_SPLITS)
    cv_splits = []

    for train_idx, val_idx in cv.split(train_dates):
        train_dates_fold = train_dates[train_idx]
        val_dates_fold = train_dates[val_idx]

        fold_train_idx = np.where(dates.isin(train_dates_fold))[0]
        fold_val_idx = np.where(dates.isin(val_dates_fold))[0]

        cv_splits.append((fold_train_idx, fold_val_idx))

    return cv_splits


# =====================================
# 6. Build preprocessing pipeline
# =====================================

def build_preprocessor(numerical_features,
                       categorical_features,
                       scale=True,
                       wip_strategy="median"):
    """
    Build a leakage-free ColumnTransformer.

    Parameters
    ----------
    numerical_features : list[str]
    categorical_features : list[str]
    scale : bool, default=True
        Whether to apply StandardScaler to numerical features.
    wip_strategy : {'median', 'zero', 'drop'}, default='median'
        How to handle structurally missing `wip` (100% NaN in finishing):
        - 'median': median imputation (neutral center after scaling)
        - 'zero'  : constant 0.0 imputation for `wip`, median for other numeric columns
        - 'drop'  : exclude `wip` from the numerical transformer
    """
    if wip_strategy not in ("median", "zero", "drop"):
        raise ValueError("wip_strategy must be one of {'median', 'zero', 'drop'}")

    transformers = []

    if wip_strategy == "zero" and "wip" in numerical_features:
        wip_steps = [("imputer", SimpleImputer(strategy="constant", fill_value=0.0))]
        if scale:
            wip_steps.append(("scaler", StandardScaler()))
        transformers.append(("wip", Pipeline(wip_steps), ["wip"]))

        other_num = [c for c in numerical_features if c != "wip"]
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), other_num))
    else:
        num_cols = (
            [c for c in numerical_features if c != "wip"]
            if wip_strategy == "drop"
            else list(numerical_features)
        )
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])
    transformers.append(("cat", categorical_pipeline, list(categorical_features)))

    return ColumnTransformer(transformers)


# =====================================
# 7. Build PCA
# =====================================

def build_pca(n_components=0.95):
    return PCA(n_components=n_components, random_state=RANDOM_STATE)
