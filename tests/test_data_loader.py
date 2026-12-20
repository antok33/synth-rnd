"""Unit tests for manual dataset schema and parquet/csv split loading."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.config import load_config
from src.data_loader import (
    load_dataset_schema,
    load_dev_splits,
    load_split,
    load_test_split,
)


def _create_sample_dataset(
    dataset_dir: Path,
    *,
    train_file: str,
    val_file: str,
    test_file: str,
    schema_file: str,
) -> None:
    """Create sample train, val, test files and schema JSON in dataset_dir."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    schema_payload = {
        "feature_columns": ["f1", "f2"],
        "target_column": "label",
    }
    (dataset_dir / schema_file).write_text(json.dumps(schema_payload), encoding="utf-8")

    splits = {
        train_file: pd.DataFrame(
            {"f1": [0.1, 0.2, 0.3], "f2": [1.0, 2.0, 3.0], "label": [0, 1, 0]}
        ),
        val_file: pd.DataFrame({"f1": [0.4, 0.5], "f2": [4.0, 5.0], "label": [1, 0]}),
        test_file: pd.DataFrame({"f1": [0.6], "f2": [6.0], "label": [1]}),
    }
    for filename, df in splits.items():
        path = dataset_dir / filename
        if path.suffix == ".parquet":
            df.to_parquet(path, index=False)
        else:
            df.to_csv(path, index=False)


def test_load_dataset_schema_parses_json(tmp_path: Path) -> None:
    """Verify schema JSON is parsed into DatasetSchema for both key conventions."""
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        json.dumps({"feature_columns": ["a", "b"], "target_column": "y"}),
        encoding="utf-8",
    )

    schema = load_dataset_schema(schema_path)
    assert schema.feature_columns == ("a", "b")
    assert schema.target_column == "y"

    alt_schema_path = tmp_path / "alt_schema.json"
    alt_schema_path.write_text(
        json.dumps({"features": ["c", "d"], "target": "label"}),
        encoding="utf-8",
    )
    alt_schema = load_dataset_schema(alt_schema_path)
    assert alt_schema.feature_columns == ("c", "d")
    assert alt_schema.target_column == "label"


@pytest.mark.parametrize("ext", [".parquet", ".csv"])
def test_load_dev_and_test_splits_supports_parquet_and_csv(tmp_path: Path, ext: str) -> None:
    """Verify load_dev_splits and load_test_split work for both parquet and csv."""
    root_config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    raw = yaml.safe_load(root_config_path.read_text(encoding="utf-8"))
    raw["data"]["train_file"] = f"train{ext}"
    raw["data"]["val_file"] = f"val{ext}"
    raw["data"]["test_file"] = f"test{ext}"

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_config(config_path, base_dir=tmp_path)

    _create_sample_dataset(
        config.data.dataset_dir,
        train_file=raw["data"]["train_file"],
        val_file=raw["data"]["val_file"],
        test_file=raw["data"]["test_file"],
        schema_file=raw["data"]["schema_file"],
    )

    x_train, y_train, x_val, y_val = load_dev_splits(config)
    x_test, y_test = load_test_split(config)

    assert list(x_train.columns) == ["f1", "f2"]
    assert len(x_train) == len(y_train) == 3
    assert len(x_val) == len(y_val) == 2
    assert len(x_test) == len(y_test) == 1


def test_load_split_rejects_missing_columns(tmp_path: Path) -> None:
    """Verify load_split raises ValueError when required schema columns are missing."""
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        json.dumps({"feature_columns": ["f1", "missing_col"], "target_column": "label"}),
        encoding="utf-8",
    )
    schema = load_dataset_schema(schema_path)

    csv_path = tmp_path / "train.csv"
    pd.DataFrame({"f1": [1.0, 2.0], "label": [0, 1]}).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_split(csv_path, schema=schema)


def test_load_split_rejects_unsupported_extension(tmp_path: Path) -> None:
    """Verify load_split rejects files other than .parquet or .csv."""
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        json.dumps({"feature_columns": ["f1"], "target_column": "label"}),
        encoding="utf-8",
    )
    schema = load_dataset_schema(schema_path)

    txt_path = tmp_path / "train.txt"
    txt_path.write_text("f1,label\n1,0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported data file extension"):
        load_split(txt_path, schema=schema)


def test_load_dev_and_test_splits_encodes_string_targets(tmp_path: Path) -> None:
    """Verify non-numeric classification targets are consistently encoded to 0..K-1."""
    root_config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    raw = yaml.safe_load(root_config_path.read_text(encoding="utf-8"))
    raw["data"]["train_file"] = "train.csv"
    raw["data"]["val_file"] = "val.csv"
    raw["data"]["test_file"] = "test.csv"

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_config(config_path, base_dir=tmp_path)

    config.data.dataset_dir.mkdir(parents=True, exist_ok=True)
    (config.data.schema_path).write_text(
        json.dumps({"features": ["f1"], "target": "attrition"}),
        encoding="utf-8",
    )
    pd.DataFrame({"f1": [1.0, 2.0, 3.0], "attrition": ["No", "Yes", "No"]}).to_csv(
        config.data.train_path, index=False
    )
    pd.DataFrame({"f1": [4.0, 5.0], "attrition": ["Yes", "No"]}).to_csv(
        config.data.val_path, index=False
    )
    pd.DataFrame({"f1": [6.0, 7.0], "attrition": ["Yes", "No"]}).to_csv(
        config.data.test_path, index=False
    )

    _, y_train, _, y_val = load_dev_splits(config)
    _, y_test = load_test_split(config)

    assert y_train.tolist() == [0, 1, 0]
    assert y_val.tolist() == [1, 0]
    assert y_test.tolist() == [1, 0]
