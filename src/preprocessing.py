import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import BOOL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def rellenar_nulos(x):
    return np.where(pd.isna(x), np.nan, x.astype(str))


def build_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("to_string", FunctionTransformer(rellenar_nulos)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            min_frequency=10,
        )),
    ])
    boolean = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
        ("bool", boolean, BOOL_FEATURES),
    ])