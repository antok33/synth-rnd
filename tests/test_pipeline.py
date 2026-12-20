"""Unit tests for the 3-file experiment template contract and torch availability."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_classification

from templates.experiment.data_preprocessing import preprocess_fit
from templates.experiment.predict import predict
from templates.experiment.training import train


def test_experiment_template_end_to_end_and_serialization(tmp_path: Path) -> None:
    """Verify preprocess_fit -> train -> predict contract and joblib round-trip."""
    features, target = make_classification(
        n_samples=120,
        n_features=10,
        n_informative=5,
        random_state=42,
    )
    x_df = pd.DataFrame(features, columns=[f"feature_{idx}" for idx in range(10)])
    y_series = pd.Series(target, name="target")

    x_train_raw, y_train_raw = x_df.iloc[:80], y_series.iloc[:80]
    x_val_raw = x_df.iloc[80:]

    x_train_proc, y_train_proc, preprocess_artifacts = preprocess_fit(
        x_train_raw,
        y_train=y_train_raw,
    )
    model_artifacts = train(x_train_proc, y_train=y_train_proc)

    combined = {"preprocess": preprocess_artifacts, "model": model_artifacts}
    artifact_path = tmp_path / "experiment.joblib"
    joblib.dump(combined, artifact_path)
    loaded = joblib.load(artifact_path)

    preds = predict(loaded, x_df=x_val_raw)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (len(x_val_raw),)
    assert not np.isnan(preds).any()
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_torch_is_importable_and_functional() -> None:
    """Verify PyTorch is installed and can run a basic tensor operation."""
    tensor = torch.tensor([1.0, 2.0, 3.0])
    assert float(tensor.sum().item()) == 6.0
