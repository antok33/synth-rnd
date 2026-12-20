"""Unit tests for CSV and HTML/JS leaderboard writers."""

import csv
from pathlib import Path

import pytest

from src.config import load_config
from src.leaderboard import (
    GlobalLeaderboardEntry,
    RunLeaderboardEntry,
    append_global_leaderboard,
    append_run_leaderboard,
)


def test_append_run_leaderboard_writes_csv_js_and_html(tmp_path: Path) -> None:
    """Verify run leaderboard writes CSV, leaderboard_data.js, and leaderboard.html."""
    config = load_config(Path(__file__).resolve().parent.parent / "config.yaml", base_dir=tmp_path)
    run_dir = config.run.runs_dir / "run_001"

    entry_1 = RunLeaderboardEntry(
        experiment_id="exp_001",
        timestamp="2026-12-19T11:30:00Z",
        status="SUCCESS",
        val_primary_metric=0.45,
        mean_latency_ms=1.2,
        p95_latency_ms=2.1,
        train_runtime_sec=0.8,
        artifact_size_mb=0.05,
        notes="baseline logistic regression",
    )
    entry_2 = RunLeaderboardEntry(
        experiment_id="exp_002",
        timestamp="2026-12-19T11:31:00Z",
        status="SUCCESS",
        val_primary_metric=0.39,
        mean_latency_ms=2.5,
        p95_latency_ms=4.0,
        train_runtime_sec=3.2,
        artifact_size_mb=1.4,
        notes="torch mlp",
    )

    html_path = append_run_leaderboard(
        run_dir,
        entry=entry_1,
        primary_metric=config.evaluation.primary_metric,
        metric_direction=config.evaluation.metric_direction,
    )
    append_run_leaderboard(
        run_dir,
        entry=entry_2,
        primary_metric=config.evaluation.primary_metric,
        metric_direction=config.evaluation.metric_direction,
    )

    assert html_path.exists()
    csv_path = run_dir / "leaderboard.csv"
    js_path = run_dir / "leaderboard_data.js"
    assert csv_path.exists()
    assert js_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["experiment_id"] for row in rows] == ["exp_001", "exp_002"]

    js_text = js_path.read_text(encoding="utf-8")
    assert "window.LEADERBOARD_META" in js_text
    assert "window.LEADERBOARD_ROWS" in js_text
    assert "exp_002" in js_text


def test_append_global_leaderboard_supports_multiple_selected_experiments(tmp_path: Path) -> None:
    """Verify global leaderboard records multiple agent-selected experiments per run."""
    config = load_config(Path(__file__).resolve().parent.parent / "config.yaml", base_dir=tmp_path)

    entries = [
        GlobalLeaderboardEntry(
            run_id="run_001",
            experiment_id="exp_002",
            use_case=config.project.name,
            timestamp="2026-12-19T11:35:00Z",
            val_primary_metric=0.39,
            test_primary_metric=0.41,
            test_p95_latency_ms=4.1,
            generalization_gap=0.02,
            selection_reason="best validation metric",
        ),
        GlobalLeaderboardEntry(
            run_id="run_001",
            experiment_id="exp_001",
            use_case=config.project.name,
            timestamp="2026-12-19T11:35:05Z",
            val_primary_metric=0.45,
            test_primary_metric=0.46,
            test_p95_latency_ms=2.0,
            generalization_gap=0.01,
            selection_reason="fastest pareto candidate",
        ),
    ]

    html_path = append_global_leaderboard(
        config.run.reports_dir,
        entries=entries,
        primary_metric=config.evaluation.primary_metric,
        metric_direction=config.evaluation.metric_direction,
    )

    assert html_path.exists()
    csv_path = config.run.reports_dir / "global_leaderboard.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["selection_reason"] == "best validation metric"
    assert rows[1]["selection_reason"] == "fastest pareto candidate"


def test_append_global_leaderboard_rejects_empty_entries(tmp_path: Path) -> None:
    """Verify empty entries list raises ValueError."""
    config = load_config(Path(__file__).resolve().parent.parent / "config.yaml", base_dir=tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        append_global_leaderboard(
            config.run.reports_dir,
            entries=[],
            primary_metric=config.evaluation.primary_metric,
            metric_direction=config.evaluation.metric_direction,
        )
