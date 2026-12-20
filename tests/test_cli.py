"""Unit tests for the ML R&D Harness CLI."""

from pathlib import Path

from src.cli import main, parse_selection_arg
from tests.test_runner import _setup_run_fixture


def test_parse_selection_arg() -> None:
    """Verify exp_id:reason parsing with and without explicit reason."""
    assert parse_selection_arg("exp_002:best val log_loss") == (
        "exp_002",
        "best val log_loss",
    )
    assert parse_selection_arg("exp_001") == ("exp_001", "selected by agent")


def test_cli_end_to_end_workflow(tmp_path: Path) -> None:
    """Verify show-context, new-exp, run-exp, eval-test, and save-memory CLI flow."""
    config_path, _ = _setup_run_fixture(tmp_path)

    assert main(["show-context", "--config", str(config_path)]) == 0
    assert (
        main(["new-exp", "--config", str(config_path), "--run-id", "r1", "--exp-id", "exp_001"])
        == 0
    )
    assert (
        main(
            [
                "run-exp",
                "--config",
                str(config_path),
                "--run-id",
                "r1",
                "--exp-id",
                "exp_001",
                "--notes",
                "cli baseline",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "eval-test",
                "--config",
                str(config_path),
                "--run-id",
                "r1",
                "--select",
                "exp_001:baseline check",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "save-memory",
                "--config",
                str(config_path),
                "--run-id",
                "r1",
                "--summary",
                "- Baseline ran cleanly.",
            ]
        )
        == 0
    )
