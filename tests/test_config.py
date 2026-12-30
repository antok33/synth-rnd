"""Unit tests for configuration loading and validation."""

from pathlib import Path

import pytest
import yaml

from src.config import load_config


def test_load_config_matches_yaml(tmp_path: Path) -> None:
    """Verify load_config parses fields and resolves relative paths."""
    root_config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    raw = yaml.safe_load(root_config_path.read_text(encoding="utf-8"))

    loaded = load_config(root_config_path, base_dir=tmp_path)
    expected_dataset_dir = tmp_path / raw["data"]["dataset_dir"]

    assert loaded.version == str(raw["version"])
    assert loaded.project.name == raw["project"]["name"]
    assert loaded.project.problem_type == raw["project"]["problem_type"]
    assert loaded.data.dataset_dir == expected_dataset_dir
    assert loaded.data.schema_path == expected_dataset_dir / raw["data"]["schema_file"]
    assert loaded.data.train_path == expected_dataset_dir / raw["data"]["train_file"]
    assert loaded.data.val_path == expected_dataset_dir / raw["data"]["val_file"]
    assert loaded.data.test_path == expected_dataset_dir / raw["data"]["test_file"]
    assert loaded.run.max_experiments_per_run == raw["run"]["max_experiments_per_run"]
    assert loaded.run.runs_dir == tmp_path / raw["run"]["runs_dir"]
    assert loaded.run.reports_dir == tmp_path / raw["run"]["reports_dir"]
    assert loaded.run.memory_dir == tmp_path / raw["run"]["memory_dir"]
    assert loaded.evaluation.primary_metric == raw["evaluation"]["primary_metric"]
    assert loaded.evaluation.metric_direction == raw["evaluation"]["metric_direction"]
    assert loaded.resource_limits.cpu_affinity_cores == tuple(
        raw["resource_limits"]["cpu_affinity_cores"]
    )


def test_load_config_rejects_invalid_problem_type(tmp_path: Path) -> None:
    """Verify invalid problem_type raises ValueError."""
    root_config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    raw = yaml.safe_load(root_config_path.read_text(encoding="utf-8"))
    raw["project"]["problem_type"] = "unsupported_task"

    bad_config = tmp_path / "bad_config.yaml"
    bad_config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid problem_type"):
        load_config(bad_config)


def test_load_config_rejects_invalid_metric_direction(tmp_path: Path) -> None:
    """Verify invalid metric_direction raises ValueError."""
    root_config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    raw = yaml.safe_load(root_config_path.read_text(encoding="utf-8"))
    raw["evaluation"]["metric_direction"] = "sideways"

    bad_config = tmp_path / "bad_config.yaml"
    bad_config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid metric_direction"):
        load_config(bad_config)


def test_load_config_rejects_unsupported_data_extension(tmp_path: Path) -> None:
    """Verify non-parquet/non-csv split files are rejected."""
    root_config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    raw = yaml.safe_load(root_config_path.read_text(encoding="utf-8"))
    raw["data"]["train_file"] = "train.json"

    bad_config = tmp_path / "bad_config.yaml"
    bad_config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported data file extension"):
        load_config(bad_config)


def test_load_config_rejects_non_positive_max_experiments(tmp_path: Path) -> None:
    """Verify max_experiments_per_run < 1 raises ValueError."""
    root_config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    raw = yaml.safe_load(root_config_path.read_text(encoding="utf-8"))
    raw["run"]["max_experiments_per_run"] = 0

    bad_config = tmp_path / "bad_config.yaml"
    bad_config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="max_experiments_per_run must be >= 1"):
        load_config(bad_config)


def test_load_config_parses_plateau_section(tmp_path: Path) -> None:
    """Verify plateau settings load from YAML and invalid values are rejected."""
    root_config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    raw = yaml.safe_load(root_config_path.read_text(encoding="utf-8"))
    loaded = load_config(root_config_path, base_dir=tmp_path)
    assert loaded.plateau.patience == raw["plateau"]["patience"]

    raw["plateau"]["patience"] = 0
    bad_config = tmp_path / "bad_config.yaml"
    bad_config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="plateau.patience must be >= 1"):
        load_config(bad_config)


def test_run_and_memory_folders_are_grouped_by_project() -> None:
    """Runs and memory of one use case sit in folders named after the project."""
    config = load_config(Path(__file__).resolve().parent.parent / "config.yaml")

    assert config.get_run_dir("run_x") == config.run.runs_dir / config.project.name / "run_x"
    assert config.get_memory_dir() == config.run.memory_dir / config.project.name
