"""Baseline model training module for an isolated experiment."""

from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression


def train(
    x_train: pd.DataFrame,
    *,
    y_train: pd.Series,
    x_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
) -> dict[str, Any]:
    """Train a baseline model on preprocessed training features.

    Parameters
    ----------
    x_train : pd.DataFrame
        Preprocessed training feature matrix.
    y_train : pd.Series
        Training target series.
    x_val : pd.DataFrame | None, optional
        Optional preprocessed validation features for early stopping.
    y_val : pd.Series | None, optional
        Optional validation target series.

    Returns
    -------
    dict[str, Any]
        Serializable dictionary containing trained model artifacts.
    """
    _ = (x_val, y_val)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(x_train, y_train)
    return {"model": model}
