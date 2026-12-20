"""CSV and static HTML/JS leaderboard writers for runs and global reports."""

import csv
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "leaderboard.html"


@dataclass(frozen=True)
class RunLeaderboardEntry:
    """Single experiment row in a per-run validation leaderboard.

    Attributes
    ----------
    experiment_id : str
        Unique experiment identifier within the run (e.g., ``exp_001``).
    timestamp : str
        ISO-8601 UTC timestamp of experiment completion.
    status : str
        Execution outcome (``SUCCESS``, ``FAILED``, ``TIMEOUT``, ``OOM``).
    val_primary_metric : float
        Validation score on the primary metric.
    mean_latency_ms : float
        Mean single-batch inference latency in milliseconds.
    p95_latency_ms : float
        95th percentile inference latency in milliseconds.
    train_runtime_sec : float
        Elapsed training time in seconds.
    artifact_size_mb : float
        Serialized artifact size in megabytes.
    notes : str
        Brief experiment description or failure summary.
    """

    experiment_id: str
    timestamp: str
    status: str
    val_primary_metric: float
    mean_latency_ms: float
    p95_latency_ms: float
    train_runtime_sec: float
    artifact_size_mb: float
    notes: str = ""


@dataclass(frozen=True)
class GlobalLeaderboardEntry:
    """Single evaluated experiment row in the cross-run global test leaderboard.

    Attributes
    ----------
    run_id : str
        Identifier of the run that produced the experiment.
    experiment_id : str
        Identifier of the agent-selected experiment within the run.
    use_case : str
        Project/use-case name.
    timestamp : str
        ISO-8601 UTC timestamp of test evaluation.
    val_primary_metric : float
        Validation score achieved during the run.
    test_primary_metric : float
        Score evaluated on the hidden test set.
    test_p95_latency_ms : float
        95th percentile inference latency on the hidden test set.
    generalization_gap : float
        Absolute difference between validation and test primary metrics.
    selection_reason : str
        Agent's rationale for selecting this experiment for hidden test evaluation.
    """

    run_id: str
    experiment_id: str
    use_case: str
    timestamp: str
    val_primary_metric: float
    test_primary_metric: float
    test_p95_latency_ms: float
    generalization_gap: float
    selection_reason: str = ""


def _append_rows_to_csv(csv_path: Path, *, rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Append rows to a CSV file and return all rows currently stored in it."""
    if not rows:
        return []

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_html_assets(
    target_dir: Path,
    *,
    rows: list[dict[str, str]],
    title: str,
    scope: str,
    primary_metric: str,
    metric_direction: str,
    template_path: Path,
) -> Path:
    """Write ``leaderboard_data.js`` and copy ``leaderboard.html`` if missing."""
    target_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "title": title,
        "scope": scope,
        "primary_metric": primary_metric,
        "metric_direction": metric_direction,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    js_payload = (
        f"window.LEADERBOARD_META = {json.dumps(meta, indent=2)};\n"
        f"window.LEADERBOARD_ROWS = {json.dumps(rows, indent=2)};\n"
    )
    (target_dir / "leaderboard_data.js").write_text(js_payload, encoding="utf-8")

    html_dest = target_dir / "leaderboard.html"
    if not html_dest.exists():
        shutil.copy2(template_path, html_dest)
    return html_dest


def append_run_leaderboard(
    run_dir: Path,
    *,
    entry: RunLeaderboardEntry,
    primary_metric: str,
    metric_direction: str,
    template_path: Path | None = None,
) -> Path:
    """Append an experiment result to a run's CSV and HTML/JS leaderboard.

    Parameters
    ----------
    run_dir : Path
        Directory for the active run.
    entry : RunLeaderboardEntry
        Experiment metrics and metadata to record.
    primary_metric : str
        Name of the primary evaluation metric.
    metric_direction : str
        Optimization direction (``minimize`` or ``maximize``).
    template_path : Path | None, optional
        Custom path to ``leaderboard.html`` template.

    Returns
    -------
    Path
        Path to the run's ``leaderboard.html`` file.
    """
    csv_path = run_dir / "leaderboard.csv"
    all_rows = _append_rows_to_csv(csv_path, rows=[asdict(entry)])
    resolved_template = DEFAULT_TEMPLATE_PATH if template_path is None else template_path
    return _write_html_assets(
        run_dir,
        rows=all_rows,
        title=f"Run Leaderboard — {run_dir.name}",
        scope="run_validation",
        primary_metric=primary_metric,
        metric_direction=metric_direction,
        template_path=resolved_template,
    )


def append_global_leaderboard(
    reports_dir: Path,
    *,
    entries: list[GlobalLeaderboardEntry],
    primary_metric: str,
    metric_direction: str,
    template_path: Path | None = None,
) -> Path:
    """Append hidden-test results to the global cross-run leaderboard.

    Parameters
    ----------
    reports_dir : Path
        Directory storing global leaderboard outputs.
    entries : list[GlobalLeaderboardEntry]
        Selected experiment results evaluated on the hidden test set.
    primary_metric : str
        Name of the primary evaluation metric.
    metric_direction : str
        Optimization direction (``minimize`` or ``maximize``).
    template_path : Path | None, optional
        Custom path to ``leaderboard.html`` template.

    Returns
    -------
    Path
        Path to the global ``leaderboard.html`` file.
    """
    if not entries:
        raise ValueError("entries must contain at least one GlobalLeaderboardEntry")

    csv_path = reports_dir / "global_leaderboard.csv"
    all_rows = _append_rows_to_csv(csv_path, rows=[asdict(entry) for entry in entries])
    resolved_template = DEFAULT_TEMPLATE_PATH if template_path is None else template_path
    return _write_html_assets(
        reports_dir,
        rows=all_rows,
        title="Global Leaderboard (Hidden Test)",
        scope="global_test",
        primary_metric=primary_metric,
        metric_direction=metric_direction,
        template_path=resolved_template,
    )
