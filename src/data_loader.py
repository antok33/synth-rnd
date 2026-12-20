"""Dataset schema and split loader for human-provided parquet/csv datasets."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import VALID_DATA_EXTENSIONS, HarnessConfig


@dataclass(frozen=True)
class DatasetSchema:
    """Schema defining feature columns and target column for a use-case dataset.

    Attributes
    ----------
    feature_columns : tuple[str, ...]
        Ordered feature column names used for training and inference.
    target_column : str
        Name of the target column.
    """

    feature_columns: tuple[str, ...]
    target_column: str


def load_dataset_schema(schema_path: Path) -> DatasetSchema:
    """Load and validate a dataset schema JSON file.

    Expected JSON format::

        {
            "feature_columns": ["col_a", "col_b"],
            "target_column": "target"
        }

    Parameters
    ----------
    schema_path : Path
        Path to the JSON schema file.

    Returns
    -------
    DatasetSchema
        Parsed and validated dataset schema.
    """
    raw: dict[str, Any] = json.loads(schema_path.read_text(encoding="utf-8"))
    raw_features = raw.get("feature_columns") or raw.get("features")
    if not isinstance(raw_features, list) or not raw_features:
        raise ValueError(
            "Schema JSON must contain a non-empty 'feature_columns' or 'features' list"
        )

    target_column = raw.get("target_column") or raw.get("target")
    if not isinstance(target_column, str) or not target_column:
        raise ValueError("Schema JSON must contain a non-empty 'target_column' or 'target' string")

    feature_columns = tuple(str(col) for col in raw_features)
    if target_column in feature_columns:
        raise ValueError(f"target_column {target_column!r} must not appear in feature_columns")

    return DatasetSchema(feature_columns=feature_columns, target_column=target_column)


def _read_tabular_file(path: Path) -> pd.DataFrame:
    """Read a ``.parquet`` or ``.csv`` file into a DataFrame."""
    suffix = path.suffix.lower()
    if suffix not in VALID_DATA_EXTENSIONS:
        raise ValueError(
            f"Unsupported data file extension for {path.name!r}; "
            f"expected one of {sorted(VALID_DATA_EXTENSIONS)}"
        )
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_split(split_path: Path, *, schema: DatasetSchema) -> tuple[pd.DataFrame, pd.Series]:
    """Load a single dataset split and extract features and target per schema.

    Parameters
    ----------
    split_path : Path
        Path to the ``.parquet`` or ``.csv`` split file.
    schema : DatasetSchema
        Expected feature and target column schema.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        Feature DataFrame and target Series.
    """
    df = _read_tabular_file(split_path)
    required_columns = set(schema.feature_columns) | {schema.target_column}
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError(f"Split {split_path.name!r} is missing required columns: {missing}")

    x_df = df[list(schema.feature_columns)].copy()
    y_series = df[schema.target_column].copy()
    return x_df, y_series


def _encode_target_mapping(y_train: pd.Series) -> dict[Any, int] | None:
    """Build a deterministic sorted label-to-int mapping if ``y_train`` is non-numeric."""
    if pd.api.types.is_numeric_dtype(y_train):
        return None
    classes = sorted(y_train.dropna().unique().tolist())
    return {label: idx for idx, label in enumerate(classes)}


def _apply_target_mapping(y_series: pd.Series, *, mapping: dict[Any, int] | None) -> pd.Series:
    """Map string/categorical target labels to integer IDs when ``mapping`` is provided."""
    if mapping is None:
        return y_series
    mapped = y_series.map(mapping)
    if mapped.isna().any():
        unknown = sorted(set(y_series[mapped.isna()].tolist()))
        raise ValueError(f"Unknown target labels not seen in train split: {unknown}")
    return mapped.astype("int64")


def load_dev_splits(
    config: HarnessConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load training and validation splits without touching the holdout test split.

    Non-numeric classification targets (e.g. ``'No'``/``'Yes'``) are deterministically
    encoded to ``0..K-1`` using sorted training class order.

    Parameters
    ----------
    config : HarnessConfig
        Harness configuration pointing to the dataset directory and files.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]
        ``(X_train, y_train, X_val, y_val)``.
    """
    schema = load_dataset_schema(config.data.schema_path)
    x_train, y_train = load_split(config.data.train_path, schema=schema)
    x_val, y_val = load_split(config.data.val_path, schema=schema)

    if config.project.problem_type in {"binary_classification", "multiclass"}:
        mapping = _encode_target_mapping(y_train)
        y_train = _apply_target_mapping(y_train, mapping=mapping)
        y_val = _apply_target_mapping(y_val, mapping=mapping)

    return x_train, y_train, x_val, y_val


def load_test_split(config: HarnessConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Load the holdout test split for post-batch evaluation.

    Parameters
    ----------
    config : HarnessConfig
        Harness configuration pointing to the dataset directory and test file.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        ``(X_test, y_test)``.
    """
    schema = load_dataset_schema(config.data.schema_path)
    x_test, y_test = load_split(config.data.test_path, schema=schema)

    if config.project.problem_type in {"binary_classification", "multiclass"}:
        _, y_train = load_split(config.data.train_path, schema=schema)
        mapping = _encode_target_mapping(y_train)
        y_test = _apply_target_mapping(y_test, mapping=mapping)

    return x_test, y_test
