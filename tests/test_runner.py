"""Unit tests for isolated experiment runner and hidden test evaluator."""

import json
from pathlib import Path

import pandas as pd
import yaml

from src.config import load_config
from src.runner import (
    create_experiment_from_template,
    evaluate_selected_on_test,
    run_experiment,
)


def _setup_run_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Create a temporary config.yaml and synthetic mixed-type CSV dataset."""
    root_config = Path(__file__).resolve().parent.parent / "config.yaml"
    raw = yaml.safe_load(root_config.read_text(encoding="utf-8"))
    raw["data"]["dataset_dir"] = "data/test-case"
    raw["data"]["schema_file"] = "schema.json"
    raw["data"]["train_file"] = "train.csv"
    raw["data"]["val_file"] = "val.csv"
    raw["data"]["test_file"] = "test.csv"
    raw["run"]["max_experiments_per_run"] = 2
    # Scripted LLM replies in the loop tests stay in step without the extra explorer calls.
    raw["roles"]["explore"] = False

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    dataset_dir = tmp_path / "data" / "test-case"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    schema = {"features": ["num_col", "cat_col", "bool_col"], "target": "attrition"}
    (dataset_dir / "schema.json").write_text(json.dumps(schema), encoding="utf-8")

    train_df = pd.DataFrame(
        {
            "num_col": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "cat_col": ["A", "B", "A", "B", "A", "B"],
            "bool_col": [True, False, True, False, True, False],
            "attrition": ["No", "Yes", "No", "Yes", "No", "Yes"],
        }
    )
    val_df = pd.DataFrame(
        {
            "num_col": [1.5, 4.5],
            "cat_col": ["A", "B"],
            "bool_col": [True, False],
            "attrition": ["No", "Yes"],
        }
    )
    test_df = pd.DataFrame(
        {
            "num_col": [2.5, 5.5],
            "cat_col": ["B", "A"],
            "bool_col": [False, True],
            "attrition": ["Yes", "No"],
        }
    )
    train_df.to_csv(dataset_dir / "train.csv", index=False)
    val_df.to_csv(dataset_dir / "val.csv", index=False)
    test_df.to_csv(dataset_dir / "test.csv", index=False)
    return config_path, dataset_dir


def test_run_experiment_and_end_of_run_test_eval(tmp_path: Path) -> None:
    """Verify isolated experiment run, leaderboard generation, and test evaluation."""
    config_path, _ = _setup_run_fixture(tmp_path)
    config = load_config(config_path)

    run_id = "run_001"
    run_dir = config.run.runs_dir / run_id
    create_experiment_from_template(run_dir, experiment_id="exp_001")

    entry = run_experiment(
        config,
        config_path=config_path,
        run_id=run_id,
        experiment_id="exp_001",
        notes="baseline mixed-type logistic regression",
    )

    assert entry.status == "SUCCESS"
    assert entry.val_primary_metric >= 0.0
    assert (run_dir / "leaderboard.csv").exists()
    assert (run_dir / "leaderboard_data.js").exists()
    assert (run_dir / "leaderboard.html").exists()

    global_entries = evaluate_selected_on_test(
        config,
        config_path=config_path,
        run_id=run_id,
        selections=[("exp_001", "baseline validation winner")],
    )

    assert len(global_entries) == 1
    assert global_entries[0].experiment_id == "exp_001"
    assert global_entries[0].test_primary_metric >= 0.0
    assert (config.run.reports_dir / "global_leaderboard.csv").exists()
    assert (config.run.reports_dir / "leaderboard.html").exists()


def test_training_timeout_stops_experiment_and_allows_next(tmp_path: Path) -> None:
    """Verify exceeding max_train_time_seconds records TIMEOUT and lets next exp run."""
    config_path, _ = _setup_run_fixture(tmp_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["resource_limits"]["max_train_time_seconds"] = 1
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_config(config_path)

    run_id = "run_timeout"
    run_dir = config.run.runs_dir / run_id
    slow_dir = create_experiment_from_template(run_dir, experiment_id="exp_001")
    (slow_dir / "training.py").write_text(
        "import time\n"
        "from typing import Any\n"
        "import pandas as pd\n\n"
        "def train(x_train: pd.DataFrame, *, y_train: pd.Series, "
        "x_val: pd.DataFrame | None = None, y_val: pd.Series | None = None) -> dict[str, Any]:\n"
        "    _ = (x_train, y_train, x_val, y_val)\n"
        "    time.sleep(3)\n"
        "    return {}\n",
        encoding="utf-8",
    )

    timed_out = run_experiment(
        config,
        config_path=config_path,
        run_id=run_id,
        experiment_id="exp_001",
        notes="slow training",
    )
    assert timed_out.status == "TIMEOUT"
    assert "training exceeded budget" in timed_out.notes

    create_experiment_from_template(run_dir, experiment_id="exp_002")
    recovered = run_experiment(
        config,
        config_path=config_path,
        run_id=run_id,
        experiment_id="exp_002",
        notes="fast baseline",
    )
    assert recovered.status == "SUCCESS"


def test_direct_sibling_import_in_predict_succeeds(tmp_path: Path) -> None:
    """Verify predict.py can import data_preprocessing directly without relative dots."""
    config_path, _ = _setup_run_fixture(tmp_path)
    config = load_config(config_path)

    run_dir = config.run.runs_dir / "run_direct_import"
    exp_dir = create_experiment_from_template(run_dir, experiment_id="exp_001")
    predict_text = (exp_dir / "predict.py").read_text(encoding="utf-8")
    (exp_dir / "predict.py").write_text(
        predict_text.replace(
            "from .data_preprocessing import preprocess_transform",
            "from data_preprocessing import preprocess_transform",
        ),
        encoding="utf-8",
    )

    entry = run_experiment(
        config,
        config_path=config_path,
        run_id="run_direct_import",
        experiment_id="exp_001",
        notes="direct sibling import",
    )
    assert entry.status == "SUCCESS"
