"""Unit tests for the Makefile."""

import re
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_plain_make_lists_every_target() -> None:
    """Running ``make`` alone shows each target of the Makefile and runs nothing else."""
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    targets = re.findall(r"^([a-zA-Z_-]+):", makefile, flags=re.MULTILINE)

    proc = subprocess.run(["make"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    shown = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout)

    assert targets
    for target in targets:
        assert re.search(rf"^\s+{target}\s+\S", shown, flags=re.MULTILINE), target
    assert "pytest" not in shown


def test_make_run_passes_config_and_run_id() -> None:
    """``make run`` hands both settings to the orchestrator (dry run, nothing starts)."""
    command = ["make", "-n", "run", "RUN_ID=my_run", "CONFIG=other.yaml"]

    proc = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=True)

    assert 'src.orchestrator --config "other.yaml" --run-id "my_run"' in proc.stdout


def test_make_run_needs_a_run_id() -> None:
    """Without a run id it stops with a hint before starting anything."""
    proc = subprocess.run(
        ["make", "run", "RUN_ID="], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )

    assert proc.returncode != 0
    assert "RUN_ID is missing" in proc.stdout
