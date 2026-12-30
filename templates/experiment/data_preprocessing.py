"""Baseline data preprocessing module for an isolated experiment."""

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


MAX_CATEGORIES = 20


def _coerce_bool_columns(df: pd.DataFrame, *, bool_columns: list[str]) -> pd.DataFrame:
    """Convert boolean columns to float64 so numeric imputers/scalers accept them."""
    if not bool_columns:
        return df
    out = df.copy()
    for col in bool_columns:
        out[col] = out[col].astype("float64")
    return out


def preprocess_fit(
    x_train: pd.DataFrame,
    *,
    y_train: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Fit preprocessing transformations on mixed numeric/categorical training data.

    Parameters
    ----------
    x_train : pd.DataFrame
        Raw training feature matrix.
    y_train : pd.Series
        Raw training target series.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series, dict[str, Any]]
        Transformed features, target series, and serializable preprocessing artifacts.
    """
    feature_columns = list(x_train.columns)
    bool_columns = list(x_train.select_dtypes(include=["bool"]).columns)
    x_clean = _coerce_bool_columns(x_train[feature_columns], bool_columns=bool_columns)

    numeric_columns = list(x_clean.select_dtypes(include=["number"]).columns)
    categorical_columns = [col for col in feature_columns if col not in numeric_columns]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    # High-cardinality columns would not fit in memory as dense one-hot.
                    max_categories=MAX_CATEGORIES,
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_columns),
            ("cat", categorical_pipe, categorical_columns),
        ],
        remainder="drop",
    )
    transformed = transformer.fit_transform(x_clean)
    output_columns = list(transformer.get_feature_names_out())
    x_out = pd.DataFrame(transformed, columns=output_columns, index=x_train.index)

    artifacts: dict[str, Any] = {
        "transformer": transformer,
        "feature_columns": feature_columns,
        "bool_columns": bool_columns,
        "output_columns": output_columns,
    }
    return x_out, y_train, artifacts


def preprocess_transform(artifacts: dict[str, Any], *, x_df: pd.DataFrame) -> pd.DataFrame:
    """Apply fitted preprocessing transformations to a feature matrix.

    Parameters
    ----------
    artifacts : dict[str, Any]
        Preprocessing artifacts returned by ``preprocess_fit()``.
    x_df : pd.DataFrame
        Raw feature matrix to transform.

    Returns
    -------
    pd.DataFrame
        Transformed feature matrix aligned to training output columns.
    """
    feature_columns: list[str] = artifacts["feature_columns"]
    bool_columns: list[str] = artifacts["bool_columns"]
    output_columns: list[str] = artifacts["output_columns"]
    transformer: ColumnTransformer = artifacts["transformer"]

    x_clean = _coerce_bool_columns(x_df[feature_columns], bool_columns=bool_columns)
    transformed = transformer.transform(x_clean)
    return pd.DataFrame(transformed, columns=output_columns, index=x_df.index)
