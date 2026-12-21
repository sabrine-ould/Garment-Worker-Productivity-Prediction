
# shared_methodology.py

import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold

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
    return df


# =====================================
# 3. Identify feature columns
# =====================================

def get_feature_columns(X):
    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

 # Team is categorical even if stored as numbers
    if "team" in numerical_features:
        numerical_features.remove("team")
        categorical_features.append("team")

    return numerical_features, categorical_features


# 3. Common train/test split

def split_data(df):
    all_row_idx = np.arange(len(df))
    train_row_idx, test_row_idx = train_test_split(
        all_row_idx,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    return train_row_idx, test_row_idx

# 4. Common 5-fold cross-validation
def get_cv_splits(X_train):
    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    return list(cv.split(X_train))

# =====================================
# 5. Build preprocessing pipeline
# =====================================

def build_preprocessor(numerical_features,
                       categorical_features,
                       scale=True):

# Imputation
    # Numerical features
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    if scale:
        numerical_pipeline.steps.append(
            ("scaler", StandardScaler())
        )

    # Categorical features
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# =====================================
# 6. Build PCA
# =====================================

def build_pca(n_components=0.95):
    return PCA(n_components=n_components)
