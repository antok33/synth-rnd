"""Unit test for the Makefile menu."""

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
