"""Unit tests for the data explorer's script runner and findings file."""

from pathlib import Path

import pytest

from src.config import load_config
from src.memory import read_findings, save_findings
from src.roles.explorer import run_analysis
from tests.test_runner import _setup_run_fixture


def test_analysis_sees_only_training_data_and_no_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script folder holds the training split alone and keys are not passed on."""
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    config = load_config(_setup_run_fixture(tmp_path)[0])
    script = (
        "import os, pandas as pd\n"
        "from pathlib import Path\n"
        "print(sorted(p.name for p in Path('.').iterdir()))\n"
        "print(len(pd.read_parquet('train.parquet')), 'GEMINI_API_KEY' in os.environ)\n"
    )

    succeeded, output = run_analysis(config, script=script)

    assert succeeded
    assert output.splitlines() == ["['analysis.py', 'train.parquet']", "6 False"]


def test_analysis_reports_a_failing_script(tmp_path: Path) -> None:
    """The error text comes back so the model can fix the script."""
    config = load_config(_setup_run_fixture(tmp_path)[0])

    succeeded, output = run_analysis(config, script="raise RuntimeError('boom')")

    assert not succeeded
    assert "boom" in output


def test_findings_are_saved_within_their_limit(tmp_path: Path) -> None:
    """Saved facts are replaced and cut to the configured size."""
    config = load_config(_setup_run_fixture(tmp_path)[0])
    assert read_findings(config) == ""

    save_findings(config, findings="x" * (config.roles.max_findings_chars + 100))

    assert len(read_findings(config)) == config.roles.max_findings_chars
