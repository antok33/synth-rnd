"""Baseline inference module for an isolated experiment."""

from typing import Any

import numpy as np
import pandas as pd

from .data_preprocessing import preprocess_transform


def predict(artifacts: dict[str, Any], *, x_df: pd.DataFrame) -> np.ndarray:
    """Run preprocessing and model inference on raw input features.

    Parameters
    ----------
    artifacts : dict[str, Any]
        Combined artifacts dictionary with ``"preprocess"`` and ``"model"`` keys.
    x_df : pd.DataFrame
        Raw input feature matrix.

    Returns
    -------
    np.ndarray
        Model predictions with length ``len(x_df)`` and no NaN values.
    """
    x_processed = preprocess_transform(artifacts["preprocess"], x_df=x_df)
    model = artifacts["model"]["model"]

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(x_processed), dtype=np.float64)
        if probabilities.ndim == 2 and probabilities.shape[1] == 2:
            return np.asarray(probabilities[:, 1], dtype=np.float64)
        return probabilities

    return np.asarray(model.predict(x_processed), dtype=np.float64)
