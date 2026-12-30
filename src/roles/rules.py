"""Rules of the agent roles: who acts when, and which files each may change.

- Data explorer: at the start, then on every stall. Changes no experiment file.
- Feature engineer and modeller: take turns.
- Ensembler: every ``roles.ensemble_every`` experiments, once the modeller has succeeded
  ``MIN_MODELLER_SUCCESSES`` times.

What each role is told is in ``templates/roles/``.
"""

from dataclasses import dataclass


EXPLORER = "explorer"
FEATURE_ENGINEER = "feature_engineer"
MODELLER = "modeller"
ENSEMBLER = "ensembler"
# An ensemble needs something to combine, so the modeller must have succeeded this often first.
MIN_MODELLER_SUCCESSES = 2


@dataclass(frozen=True)
class Role:
    """One role that proposes experiments.

    Attributes
    ----------
    name : str
        Role identifier, recorded in the leaderboard notes. Its prompt is
        ``templates/roles/<name>.md``.
    files : tuple[str, ...]
        Experiment files the role may change.
    """

    name: str
    files: tuple[str, ...]


ROLES: dict[str, Role] = {
    role.name: role
    for role in (
        Role(FEATURE_ENGINEER, ("data_preprocessing.py",)),
        Role(MODELLER, ("training.py", "predict.py")),
        Role(ENSEMBLER, ("training.py", "predict.py")),
    )
}


def should_explore(*, explored: bool, experiments_since_best: int, patience: int) -> bool:
    """Decide whether the data explorer runs before the next experiment.

    It runs at the start of a run, then once per further ``patience`` experiments without a
    new best.

    Parameters
    ----------
    explored : bool
        Whether the explorer has already run in this run.
    experiments_since_best : int
        Successful experiments since the best score improved.
    patience : int
        Experiments without a new best that count as a stall.

    Returns
    -------
    bool
        True if the explorer is due.
    """
    stalled = experiments_since_best > 0 and experiments_since_best % patience == 0
    return not explored or stalled


def role_note(name: str, *, note: str) -> str:
    """Prefix a leaderboard note with the role that produced the experiment."""
    # Models often start their own note with the tag they saw in the leaderboard.
    return f"[{name}] {note.removeprefix(f'[{name}]').strip()}"


def choose_role(rows: list[dict[str, str]], *, ensemble_every: int) -> Role:
    """Pick the role that proposes the next experiment.

    Feature engineer and modeller alternate. Every ``ensemble_every``-th proposal goes to the
    ensembler, once the modeller has succeeded often enough.

    Parameters
    ----------
    rows : list[dict[str, str]]
        Leaderboard rows in experiment order.
    ensemble_every : int
        How often the ensembler takes a turn.

    Returns
    -------
    Role
        Role for the next experiment.
    """
    # Repairs add rows for the same experiment, so count experiments by id.
    by_id: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_id.setdefault(row["experiment_id"], []).append(row)

    turns: list[str] = []
    modeller_successes = 0
    for attempts in by_id.values():
        name = attempts[0].get("notes", "").partition("]")[0].lstrip("[")
        if name not in ROLES:
            continue
        turns.append(name)
        if name == MODELLER and any(row["status"] == "SUCCESS" for row in attempts):
            modeller_successes += 1

    if modeller_successes >= MIN_MODELLER_SUCCESSES and (len(turns) + 1) % ensemble_every == 0:
        return ROLES[ENSEMBLER]
    solo_turns = sum(1 for name in turns if name != ENSEMBLER)
    return ROLES[FEATURE_ENGINEER if solo_turns % 2 == 0 else MODELLER]
