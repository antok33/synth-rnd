"""Plateau detection and the "consider changing strategy" prompt for the R&D loop."""

from dataclasses import dataclass


MAX_NOTES_IN_PROMPT = 12
MAX_NOTE_CHARS = 160


@dataclass(frozen=True)
class PlateauState:
    """Progress summary over the successful experiments of a run.

    Attributes
    ----------
    best_metric : float | None
        Best validation metric seen so far (``None`` without successful experiments).
    experiments_since_best : int
        Successful experiments since the best metric was last improved.
    recent_scores : tuple[float, ...]
        Validation metrics of the most recent successful experiments (up to ``patience``).
    is_plateau : bool
        Whether ``experiments_since_best`` reached the configured patience.
    """

    best_metric: float | None
    experiments_since_best: int
    recent_scores: tuple[float, ...]
    is_plateau: bool


def detect_plateau(
    rows: list[dict[str, str]],
    *,
    metric_direction: str,
    patience: int,
) -> PlateauState:
    """Detect whether the best metric has not improved for ``patience`` experiments.

    Failed and timed-out experiments are ignored. No noise tolerance is applied: the agent
    is shown the recent scores and judges whether the differences matter.

    Parameters
    ----------
    rows : list[dict[str, str]]
        Leaderboard rows in experiment order.
    metric_direction : str
        ``minimize`` or ``maximize``.
    patience : int
        Number of successful experiments without a new best that defines a plateau.

    Returns
    -------
    PlateauState
        Best metric, experiments since the best, recent scores, and the plateau flag.
    """
    scores: list[float] = []
    best: float | None = None
    since_best = 0
    for row in rows:
        if row.get("status") != "SUCCESS":
            continue
        try:
            value = float(row["val_primary_metric"])
        except (KeyError, ValueError):
            continue
        if value != value:  # NaN
            continue
        scores.append(value)
        improved = best is None or (
            value < best if metric_direction == "minimize" else value > best
        )
        if improved:
            best = value
            since_best = 0
        else:
            since_best += 1
    return PlateauState(
        best_metric=best,
        experiments_since_best=since_best,
        recent_scores=tuple(scores[-patience:]),
        is_plateau=since_best >= patience,
    )


def build_plateau_prompt(state: PlateauState, *, rows: list[dict[str, str]]) -> str:
    """Build the prompt block that asks the agent to reconsider its strategy.

    Parameters
    ----------
    state : PlateauState
        Plateau state computed by :func:`detect_plateau`.
    rows : list[dict[str, str]]
        Leaderboard rows, used to list recently tried ideas.

    Returns
    -------
    str
        Text to append to the proposal prompt.
    """
    recent_notes = [
        f"- {row['experiment_id']}: {row.get('notes', '')[:MAX_NOTE_CHARS]}"
        for row in rows[-MAX_NOTES_IN_PROMPT:]
    ]
    scores = ", ".join(f"{score:.5f}" for score in state.recent_scores)
    return (
        "\n\nPROGRESS CHECK: the best validation metric "
        f"({state.best_metric}) has not improved in the last {state.experiments_since_best} "
        f"successful experiments. Recent scores: {scores}.\n"
        "Decide for yourself whether this is a plateau: if the recent differences are small "
        "enough to be noise, more tuning of the same approach is unlikely to help and you "
        "should change strategy. Options: a different model family (linear model, neural "
        "network with torch, random forest / extra trees), a different feature approach "
        "(target/frequency encoding, interactions, dropping noisy features), or a blend of "
        "diverse models. You may rewrite all three files. If you keep the current approach, "
        "state why in your notes.\n"
        "Recently tried (avoid repeating these ideas):\n" + "\n".join(recent_notes)
    )
