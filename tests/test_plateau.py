"""Unit tests for plateau detection and the progress-check prompt."""

from src.plateau import build_plateau_prompt, detect_plateau


PATIENCE = 3


def _rows(values: list[float | None]) -> list[dict[str, str]]:
    """Build leaderboard rows; ``None`` becomes a FAILED row."""
    rows: list[dict[str, str]] = []
    for idx, value in enumerate(values, start=1):
        failed = value is None
        rows.append(
            {
                "experiment_id": f"exp_{idx:03d}",
                "status": "FAILED" if failed else "SUCCESS",
                "val_primary_metric": "nan" if failed else str(value),
                "notes": f"idea {idx}",
            }
        )
    return rows


def _detect(values: list[float | None], *, direction: str = "minimize") -> tuple[bool, int]:
    state = detect_plateau(_rows(values), metric_direction=direction, patience=PATIENCE)
    return state.is_plateau, state.experiments_since_best


def test_detect_plateau_improving_run_is_not_plateau() -> None:
    """Verify a run that keeps setting new bests never triggers a plateau."""
    assert _detect([0.50, 0.45, 0.40, 0.35, 0.30]) == (False, 0)


def test_detect_plateau_triggers_after_patience_without_new_best() -> None:
    """Verify patience successful experiments without a new best trigger a plateau."""
    assert _detect([0.50, 0.30, 0.31, 0.32, 0.31]) == (True, PATIENCE)
    assert _detect([0.50, 0.30, 0.31, 0.32]) == (False, 2)


def test_detect_plateau_new_best_resets_counter() -> None:
    """Verify any new best, however small, resets the counter."""
    assert _detect([0.50, 0.30, 0.31, 0.32, 0.299]) == (False, 0)


def test_detect_plateau_ignores_failed_experiments() -> None:
    """Verify failed experiments neither count toward nor reset the plateau."""
    assert _detect([0.30, None, 0.31, None, 0.32]) == (False, 2)


def test_detect_plateau_maximize_direction() -> None:
    """Verify maximize runs treat higher values as improvements."""
    assert _detect([0.60, 0.80, 0.70, 0.71, 0.72], direction="maximize") == (True, PATIENCE)
    assert _detect([0.60, 0.80], direction="maximize") == (False, 0)


def test_detect_plateau_empty_rows() -> None:
    """Verify no successful experiments gives an empty, non-plateau state."""
    state = detect_plateau([], metric_direction="minimize", patience=PATIENCE)
    assert state.best_metric is None
    assert state.recent_scores == ()
    assert state.is_plateau is False


def test_build_plateau_prompt_gives_facts_and_leaves_decision_to_agent() -> None:
    """Verify the prompt shows recent scores and tried ideas and asks the agent to decide."""
    rows = _rows([0.30, 0.31, 0.32, 0.31])
    state = detect_plateau(rows, metric_direction="minimize", patience=PATIENCE)
    prompt = build_plateau_prompt(state, rows=rows)
    assert "PROGRESS CHECK" in prompt
    assert "Decide for yourself" in prompt
    assert "0.31000" in prompt
    assert "exp_004: idea 4" in prompt
