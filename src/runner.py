"""Isolated experiment runner, latency profiler, and end-of-run test evaluator."""

import argparse
import csv
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType, ModuleType
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)

from src.config import HarnessConfig, load_config
from src.data_loader import load_dev_splits, load_test_split
from src.leaderboard import (
    GlobalLeaderboardEntry,
    RunLeaderboardEntry,
    append_global_leaderboard,
    append_run_leaderboard,
)


DEFAULT_EXPERIMENT_TEMPLATE = Path(__file__).resolve().parent.parent / "templates" / "experiment"
PASSED_ENV_VARS = ("PATH", "HOME", "TMPDIR", "LANG")
SINGLE_THREAD_ENV_VARS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def create_experiment_from_template(
    run_dir: Path,
    *,
    experiment_id: str,
    template_dir: Path | None = None,
) -> Path:
    """Copy the 3-file experiment template into ``run_dir / experiment_id``.

    Parameters
    ----------
    run_dir : Path
        Directory for the current run.
    experiment_id : str
        Identifier for the new experiment (e.g., ``exp_001``).
    template_dir : Path | None, optional
        Source template directory. Defaults to ``templates/experiment``.

    Returns
    -------
    Path
        Path to the created experiment directory.
    """
    src_dir = DEFAULT_EXPERIMENT_TEMPLATE if template_dir is None else template_dir
    dest_dir = run_dir / experiment_id
    if dest_dir.exists():
        raise FileExistsError(f"Experiment directory already exists: {dest_dir}")
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, dest_dir)
    return dest_dir


def _load_experiment_module(exp_dir: Path, *, module_name: str) -> ModuleType:
    """Load a module from ``exp_dir`` supporting relative and sibling imports."""
    exp_dir_str = str(exp_dir)
    if exp_dir_str not in sys.path:
        sys.path.insert(0, exp_dir_str)
    pkg_name = f"_exp_{exp_dir.name}"
    if pkg_name not in sys.modules:
        init_path = exp_dir / "__init__.py"
        pkg_spec = importlib.util.spec_from_file_location(
            pkg_name,
            init_path if init_path.exists() else None,
            submodule_search_locations=[str(exp_dir)],
        )
        if pkg_spec is None:
            raise ImportError(f"Unable to create package spec for {exp_dir}")
        pkg_module = importlib.util.module_from_spec(pkg_spec)
        sys.modules[pkg_name] = pkg_module
        if pkg_spec.loader is not None and init_path.exists():
            pkg_spec.loader.exec_module(pkg_module)

    full_name = f"{pkg_name}.{module_name}"
    module_path = exp_dir / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(full_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def compute_metric(
    y_true: pd.Series,
    *,
    y_pred: np.ndarray,
    metric_name: str,
    problem_type: str,
) -> float:
    """Compute a deterministic evaluation metric for predictions.

    Parameters
    ----------
    y_true : pd.Series
        Ground-truth target values.
    y_pred : np.ndarray
        Predicted probabilities or continuous values.
    metric_name : str
        Metric identifier (e.g., ``log_loss``, ``roc_auc``, ``accuracy``, ``rmse``, ``mae``).
    problem_type : str
        Problem type from config.

    Returns
    -------
    float
        Computed scalar metric value.
    """
    if np.isnan(y_pred).any():
        raise ValueError("Predictions contain NaN values")
    if len(y_pred) != len(y_true):
        raise ValueError(f"Prediction length {len(y_pred)} != target length {len(y_true)}")

    if metric_name == "log_loss":
        labels = sorted(y_true.unique().tolist())
        return float(log_loss(y_true, y_pred, labels=labels))
    if metric_name == "roc_auc":
        if problem_type == "binary_classification":
            labels = sorted(y_true.unique().tolist())
            y_binary = (y_true == labels[1]).astype(int) if len(labels) == 2 else y_true
            return float(roc_auc_score(y_binary, y_pred))
        return float(roc_auc_score(y_true, y_pred, multi_class="ovr"))
    if metric_name == "accuracy":
        if y_pred.ndim == 2:
            labels = sorted(y_true.unique().tolist())
            pred_labels = [labels[idx] for idx in np.argmax(y_pred, axis=1)]
            return float(accuracy_score(y_true, pred_labels))
        labels = sorted(y_true.unique().tolist())
        if len(labels) == 2 and not pd.api.types.is_numeric_dtype(y_true):
            pred_labels = [labels[1] if p >= 0.5 else labels[0] for p in y_pred]
            return float(accuracy_score(y_true, pred_labels))
        return float(accuracy_score(y_true, (y_pred >= 0.5).astype(int)))
    if metric_name == "rmse":
        return float(root_mean_squared_error(y_true, y_pred))
    if metric_name == "mae":
        return float(mean_absolute_error(y_true, y_pred))

    raise ValueError(f"Unsupported metric_name: {metric_name!r}")


def measure_latency(
    predict_fn: Callable[..., np.ndarray],
    *,
    artifacts: dict[str, Any],
    x_df: pd.DataFrame,
    n_warmup: int = 3,
    n_runs: int = 20,
    batch_size: int = 1,
) -> tuple[float, float]:
    """Measure mean and P95 single-batch inference latency in milliseconds.

    Parameters
    ----------
    predict_fn : Callable[..., np.ndarray]
        Experiment ``predict(artifacts, x_df=...)`` callable.
    artifacts : dict[str, Any]
        Loaded experiment artifacts.
    x_df : pd.DataFrame
        Feature matrix to sample inference batches from.
    n_warmup : int, optional
        Number of un-timed warm-up calls.
    n_runs : int, optional
        Number of timed inference calls.
    batch_size : int, optional
        Number of rows per inference call.

    Returns
    -------
    tuple[float, float]
        ``(mean_latency_ms, p95_latency_ms)``.
    """
    sample = x_df.iloc[: min(batch_size, len(x_df))]
    for _ in range(n_warmup):
        predict_fn(artifacts, x_df=sample)

    timings_ms: list[float] = []
    for idx in range(n_runs):
        start_row = (idx * batch_size) % max(1, len(x_df) - batch_size + 1)
        batch = x_df.iloc[start_row : start_row + batch_size]
        t0 = time.perf_counter()
        predict_fn(artifacts, x_df=batch)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 95))


class StageTimeoutError(TimeoutError):
    """Raised when a specific pipeline stage exceeds its configured time budget."""

    def __init__(self, stage: str, *, limit_seconds: int) -> None:
        self.stage = stage
        self.limit_seconds = limit_seconds
        super().__init__(f"{stage} exceeded budget of {limit_seconds}s")


@contextmanager
def _stage_alarm(stage: str, *, limit_seconds: int) -> Iterator[None]:
    """Arm a wall-clock SIGALRM timer around a pipeline stage on Unix."""
    if not hasattr(signal, "setitimer") or limit_seconds <= 0:
        yield
        return

    def _handle_alarm(signum: int, frame: FrameType | None) -> None:
        _ = (signum, frame)
        raise StageTimeoutError(stage, limit_seconds=limit_seconds)

    previous_handler = signal.signal(signal.SIGALRM, _handle_alarm)
    signal.setitimer(signal.ITIMER_REAL, float(limit_seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def _worker_run_dev(config_path: Path, *, exp_dir: Path, result_path: Path) -> None:
    """Execute preprocess -> train -> predict on validation data inside a subprocess."""
    config = load_config(config_path)
    x_train, y_train, x_val, y_val = load_dev_splits(config)

    prep_mod = _load_experiment_module(exp_dir, module_name="data_preprocessing")
    train_mod = _load_experiment_module(exp_dir, module_name="training")
    pred_mod = _load_experiment_module(exp_dir, module_name="predict")

    try:
        with _stage_alarm("training", limit_seconds=config.resource_limits.max_train_time_seconds):
            t0 = time.perf_counter()
            x_train_proc, y_train_proc, prep_artifacts = prep_mod.preprocess_fit(
                x_train, y_train=y_train
            )
            x_val_proc = prep_mod.preprocess_transform(prep_artifacts, x_df=x_val)
            model_artifacts = train_mod.train(
                x_train_proc,
                y_train=y_train_proc,
                x_val=x_val_proc,
                y_val=y_val,
            )
            train_runtime_sec = time.perf_counter() - t0

        combined_artifacts = {"preprocess": prep_artifacts, "model": model_artifacts}
        artifact_path = exp_dir / "artifacts.joblib"
        joblib.dump(combined_artifacts, artifact_path)
        artifact_size_mb = artifact_path.stat().st_size / (1024.0 * 1024.0)

        if artifact_size_mb > config.resource_limits.max_artifact_size_mb:
            raise ValueError(
                f"Artifact size {artifact_size_mb:.2f} MB exceeds limit "
                f"{config.resource_limits.max_artifact_size_mb:.2f} MB"
            )

        with _stage_alarm(
            "inference", limit_seconds=config.resource_limits.max_inference_time_seconds
        ):
            loaded_artifacts: dict[str, Any] = joblib.load(artifact_path)
            y_pred = pred_mod.predict(loaded_artifacts, x_df=x_val)
            val_metric = compute_metric(
                y_val,
                y_pred=y_pred,
                metric_name=config.evaluation.primary_metric,
                problem_type=config.project.problem_type,
            )
            mean_lat, p95_lat = measure_latency(
                pred_mod.predict,
                artifacts=loaded_artifacts,
                x_df=x_val,
            )
    except StageTimeoutError as exc:
        result_path.write_text(
            json.dumps({"status": "TIMEOUT", "stage": exc.stage, "error": str(exc)}),
            encoding="utf-8",
        )
        sys.exit(124)

    payload = {
        "status": "SUCCESS",
        "val_primary_metric": val_metric,
        "mean_latency_ms": mean_lat,
        "p95_latency_ms": p95_lat,
        "train_runtime_sec": train_runtime_sec,
        "artifact_size_mb": artifact_size_mb,
    }
    result_path.write_text(json.dumps(payload), encoding="utf-8")


def _worker_run_test(config_path: Path, *, exp_dir: Path, result_path: Path) -> None:
    """Execute predict on hidden test data inside a subprocess."""
    config = load_config(config_path)
    x_test, y_test = load_test_split(config)

    pred_mod = _load_experiment_module(exp_dir, module_name="predict")
    artifact_path = exp_dir / "artifacts.joblib"
    loaded_artifacts: dict[str, Any] = joblib.load(artifact_path)

    y_pred = pred_mod.predict(loaded_artifacts, x_df=x_test)
    test_metric = compute_metric(
        y_test,
        y_pred=y_pred,
        metric_name=config.evaluation.primary_metric,
        problem_type=config.project.problem_type,
    )
    _, p95_lat = measure_latency(
        pred_mod.predict,
        artifacts=loaded_artifacts,
        x_df=x_test,
    )

    payload = {
        "test_primary_metric": test_metric,
        "test_p95_latency_ms": p95_lat,
    }
    result_path.write_text(json.dumps(payload), encoding="utf-8")


def build_isolated_env() -> dict[str, str]:
    """Build the environment of code written by the agent.

    Only basic variables are passed on, so API keys never reach it, and BLAS/OpenMP are
    single-threaded.
    """
    env = {key: os.environ[key] for key in PASSED_ENV_VARS if key in os.environ}
    env.update(SINGLE_THREAD_ENV_VARS)
    return env


def run_experiment(
    config: HarnessConfig,
    *,
    config_path: Path,
    run_id: str,
    experiment_id: str,
    notes: str = "",
) -> RunLeaderboardEntry:
    """Execute an isolated experiment in a subprocess and log to the run leaderboard.

    Parameters
    ----------
    config : HarnessConfig
        Loaded harness configuration.
    config_path : Path
        Path to ``config.yaml`` passed to the isolated worker subprocess.
    run_id : str
        Identifier of the active run.
    experiment_id : str
        Identifier of the experiment directory inside ``runs_dir / run_id``.
    notes : str, optional
        Human-readable summary of the experiment hypothesis.

    Returns
    -------
    RunLeaderboardEntry
        Recorded leaderboard entry for this experiment.
    """
    run_dir = config.run.runs_dir / run_id
    exp_dir = run_dir / experiment_id
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    csv_path = run_dir / "leaderboard.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            existing_count = sum(1 for _ in csv.DictReader(handle))
        if existing_count >= config.run.max_experiments_per_run:
            raise ValueError(
                f"Run {run_id!r} reached max_experiments_per_run="
                f"{config.run.max_experiments_per_run}"
            )

    result_path = exp_dir / "val_result.json"
    timeout_sec = (
        config.resource_limits.max_train_time_seconds
        + config.resource_limits.max_inference_time_seconds
    )
    repo_root = Path(__file__).resolve().parent.parent
    timestamp = datetime.now(UTC).isoformat()

    status = "SUCCESS"
    val_metric = float("nan")
    mean_lat = 0.0
    p95_lat = 0.0
    train_runtime = 0.0
    artifact_size = 0.0
    final_notes = notes

    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.runner",
                "worker-dev",
                "--config",
                str(config_path),
                "--exp-dir",
                str(exp_dir),
                "--result",
                str(result_path),
            ],
            cwd=repo_root,
            env=build_isolated_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 124 and result_path.exists():
            timeout_info: dict[str, str] = json.loads(result_path.read_text(encoding="utf-8"))
            status = "TIMEOUT"
            final_notes = f"{notes} | {timeout_info.get('error', 'TIMEOUT')}".strip(" |")
        elif proc.returncode != 0:
            status = "FAILED"
            err_lines = (proc.stderr or proc.stdout).strip().splitlines()[-8:]
            err_msg = " | ".join(line.strip() for line in err_lines if line.strip())
            if not err_msg:
                err_msg = f"exit code {proc.returncode}"
            final_notes = f"{notes} | ERROR: {err_msg}".strip(" |")
        else:
            metrics: dict[str, Any] = json.loads(result_path.read_text(encoding="utf-8"))
            val_metric = float(metrics["val_primary_metric"])
            mean_lat = float(metrics["mean_latency_ms"])
            p95_lat = float(metrics["p95_latency_ms"])
            train_runtime = float(metrics["train_runtime_sec"])
            artifact_size = float(metrics["artifact_size_mb"])
    except subprocess.TimeoutExpired:
        status = "TIMEOUT"
        final_notes = f"{notes} | TIMEOUT after {timeout_sec}s".strip(" |")

    entry = RunLeaderboardEntry(
        experiment_id=experiment_id,
        timestamp=timestamp,
        status=status,
        val_primary_metric=round(val_metric, 6) if not np.isnan(val_metric) else float("nan"),
        mean_latency_ms=round(mean_lat, 4),
        p95_latency_ms=round(p95_lat, 4),
        train_runtime_sec=round(train_runtime, 4),
        artifact_size_mb=round(artifact_size, 4),
        notes=final_notes,
    )
    append_run_leaderboard(
        run_dir,
        entry=entry,
        primary_metric=config.evaluation.primary_metric,
        metric_direction=config.evaluation.metric_direction,
    )
    return entry


def evaluate_selected_on_test(
    config: HarnessConfig,
    *,
    config_path: Path,
    run_id: str,
    selections: list[tuple[str, str]],
) -> list[GlobalLeaderboardEntry]:
    """Evaluate agent-selected experiments on the hidden test set and update global leaderboard.

    Parameters
    ----------
    config : HarnessConfig
        Loaded harness configuration.
    config_path : Path
        Path to ``config.yaml`` passed to the isolated test worker.
    run_id : str
        Identifier of the completed run.
    selections : list[tuple[str, str]]
        List of ``(experiment_id, selection_reason)`` chosen for hidden test evaluation.

    Returns
    -------
    list[GlobalLeaderboardEntry]
        Evaluated global leaderboard entries.
    """
    if not selections:
        raise ValueError("selections must contain at least one (experiment_id, reason) pair")

    run_dir = config.run.runs_dir / run_id
    val_metrics_by_id: dict[str, float] = {}
    csv_path = run_dir / "leaderboard.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["status"] == "SUCCESS":
                    val_metrics_by_id[row["experiment_id"]] = float(row["val_primary_metric"])

    repo_root = Path(__file__).resolve().parent.parent
    timeout_sec = max(60, config.resource_limits.max_inference_time_seconds * 6)
    global_entries: list[GlobalLeaderboardEntry] = []

    for experiment_id, reason in selections:
        exp_dir = run_dir / experiment_id
        artifact_path = exp_dir / "artifacts.joblib"
        if not artifact_path.exists():
            raise ValueError(
                f"Cannot evaluate {experiment_id!r} on test set: missing {artifact_path.name} "
                "(experiment did not succeed)"
            )
        result_path = exp_dir / "test_result.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.runner",
                "worker-test",
                "--config",
                str(config_path),
                "--exp-dir",
                str(exp_dir),
                "--result",
                str(result_path),
            ],
            cwd=repo_root,
            env=build_isolated_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=True,
        )
        _ = proc
        test_metrics: dict[str, float] = json.loads(result_path.read_text(encoding="utf-8"))
        val_metric = val_metrics_by_id.get(experiment_id, float("nan"))
        test_metric = test_metrics["test_primary_metric"]
        gap = abs(val_metric - test_metric) if not np.isnan(val_metric) else float("nan")

        global_entries.append(
            GlobalLeaderboardEntry(
                run_id=run_id,
                experiment_id=experiment_id,
                use_case=config.project.name,
                timestamp=datetime.now(UTC).isoformat(),
                val_primary_metric=round(val_metric, 6) if not np.isnan(val_metric) else val_metric,
                test_primary_metric=round(test_metric, 6),
                test_p95_latency_ms=round(test_metrics["test_p95_latency_ms"], 4),
                generalization_gap=round(gap, 6) if not np.isnan(gap) else gap,
                selection_reason=reason,
            )
        )

    append_global_leaderboard(
        config.run.reports_dir,
        entries=global_entries,
        primary_metric=config.evaluation.primary_metric,
        metric_direction=config.evaluation.metric_direction,
    )
    return global_entries


def _main() -> None:
    """CLI entry point for isolated worker subprocesses."""
    parser = argparse.ArgumentParser(description="Isolated experiment runner worker")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for cmd in ("worker-dev", "worker-test"):
        sub = subparsers.add_parser(cmd)
        sub.add_argument("--config", type=Path, required=True)
        sub.add_argument("--exp-dir", type=Path, required=True)
        sub.add_argument("--result", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "worker-dev":
        _worker_run_dev(args.config, exp_dir=args.exp_dir, result_path=args.result)
    elif args.command == "worker-test":
        _worker_run_test(args.config, exp_dir=args.exp_dir, result_path=args.result)


if __name__ == "__main__":
    _main()
