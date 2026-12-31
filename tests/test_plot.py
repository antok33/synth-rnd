"""Unit tests for the progress chart."""

import math
from pathlib import Path

from src.config import HarnessConfig, load_config
from src.plot import best_so_far, load_points, write_progress_chart
from tests.test_runner import _setup_run_fixture


def _write_run(config: HarnessConfig, *, run_id: str, rows: list[str]) -> None:
    run_dir = config.get_run_dir(run_id)
    run_dir.mkdir(parents=True)
    header = "experiment_id,status,val_primary_metric,notes"
    (run_dir / "leaderboard.csv").write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")


def test_points_are_sorted_by_run_then_experiment(tmp_path: Path) -> None:
    """Run ids sort by their numbers, and a repair replaces the failed row."""
    config = load_config(_setup_run_fixture(tmp_path)[0])
    _write_run(config, run_id="run_10", rows=["exp_001,SUCCESS,0.7,c"])
    _write_run(
        config,
        run_id="run_2",
        rows=["exp_002,FAILED,nan,a", "exp_001,SUCCESS,0.5,a", "exp_002,SUCCESS,0.6,repair"],
    )

    points = load_points(config)

    assert [(p.run_id, p.experiment_id, p.score) for p in points] == [
        ("run_2", "exp_001", 0.5),
        ("run_2", "exp_002", 0.6),
        ("run_10", "exp_001", 0.7),
    ]


def test_best_so_far_follows_the_metric_direction(tmp_path: Path) -> None:
    """Failures keep the previous best."""
    config = load_config(_setup_run_fixture(tmp_path)[0])
    _write_run(
        config,
        run_id="r",
        rows=["exp_001,SUCCESS,0.5,a", "exp_002,TIMEOUT,nan,b", "exp_003,SUCCESS,0.4,c"],
    )
    points = load_points(config)

    assert best_so_far(points, metric_direction="maximize") == [0.5, 0.5, 0.5]
    assert best_so_far(points, metric_direction="minimize") == [0.5, 0.5, 0.4]
    assert math.isnan(points[1].score)


def test_chart_is_written_and_escapes_notes(tmp_path: Path) -> None:
    """The page marks failures and never inserts notes as markup."""
    config = load_config(_setup_run_fixture(tmp_path)[0])
    _write_run(
        config,
        run_id="r",
        rows=["exp_001,SUCCESS,0.5,<script>x</script>", "exp_002,TIMEOUT,nan,slow"],
    )

    page = write_progress_chart(config).read_text(encoding="utf-8")

    assert page.count('class="score"') == 1
    assert page.count('class="failed"') == 1
    assert "<script>" not in page
