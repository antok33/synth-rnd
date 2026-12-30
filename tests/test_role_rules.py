"""Unit tests for the role rules and prompts."""

from src.roles.prompts import load_role_prompt
from src.roles.rules import (
    ENSEMBLER,
    FEATURE_ENGINEER,
    MODELLER,
    ROLES,
    choose_role,
    role_note,
    should_explore,
)


def _row(number: int, *, role: str, status: str = "SUCCESS") -> dict[str, str]:
    return {
        "experiment_id": f"exp_{number:03d}",
        "status": status,
        "notes": role_note(role, note="x"),
    }


def test_role_note_does_not_repeat_the_tag() -> None:
    """A note that already carries the tag keeps a single one."""
    assert role_note(MODELLER, note=f"[{MODELLER}] idea") == role_note(MODELLER, note="idea")


def test_feature_engineer_and_modeller_alternate() -> None:
    """The baseline is not a role turn, and the two solo roles take turns."""
    rows = [{"experiment_id": "exp_001", "status": "SUCCESS", "notes": "auto baseline"}]
    assert choose_role(rows, ensemble_every=4).name == FEATURE_ENGINEER
    rows.append(_row(2, role=FEATURE_ENGINEER))
    assert choose_role(rows, ensemble_every=4).name == MODELLER
    rows.append(_row(3, role=MODELLER))
    assert choose_role(rows, ensemble_every=4).name == FEATURE_ENGINEER


def test_ensembler_waits_for_two_successful_model_experiments() -> None:
    """The ensembler's turn is skipped until there is something to combine."""
    rows = [
        _row(2, role=FEATURE_ENGINEER),
        _row(3, role=MODELLER),
        _row(4, role=FEATURE_ENGINEER),
    ]
    assert choose_role(rows, ensemble_every=4).name == MODELLER

    rows[2] = _row(4, role=MODELLER)
    assert choose_role(rows, ensemble_every=4).name == ENSEMBLER


def test_repair_rows_count_as_one_experiment() -> None:
    """A failed attempt and its repair are one turn."""
    rows = [_row(2, role=FEATURE_ENGINEER, status="FAILED"), _row(2, role=FEATURE_ENGINEER)]
    assert choose_role(rows, ensemble_every=4).name == MODELLER


def test_roles_are_limited_to_their_files() -> None:
    """Feature work cannot change the model and model work cannot change the features."""
    assert ROLES[FEATURE_ENGINEER].files == ("data_preprocessing.py",)
    assert "data_preprocessing.py" not in ROLES[MODELLER].files


def test_explorer_runs_at_the_start_and_on_each_stall() -> None:
    """Once first, then every ``patience`` experiments without a new best."""
    assert should_explore(explored=False, experiments_since_best=0, patience=3)
    assert not should_explore(explored=True, experiments_since_best=0, patience=3)
    assert not should_explore(explored=True, experiments_since_best=4, patience=3)
    assert should_explore(explored=True, experiments_since_best=6, patience=3)


def test_every_role_has_a_prompt_file() -> None:
    """A role without its Markdown file would fail in the middle of a run."""
    for name in ROLES:
        assert load_role_prompt(name)
