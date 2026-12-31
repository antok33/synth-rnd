"""Unit tests for the harness-driven LiteLLM orchestrator."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from src.config import load_config
from src.experiments import detect_failing_file, validate_and_write_file
from src.llm import TokenUsage
from src.orchestrator import (
    _format_postfix,
    _is_better_metric,
    _next_experiment_number,
    build_system_prompt,
    run_autonomous_loop,
)
from tests.test_runner import _setup_run_fixture


def _make_llm_response(
    tool_calls: list[tuple[str, str, dict[str, Any]]],
    *,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
) -> SimpleNamespace:
    """Build a minimal LiteLLM-compatible response object for testing."""
    tc_objs = [
        SimpleNamespace(
            id=tc_id,
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for tc_id, name, args in tool_calls
    ]
    message = SimpleNamespace(content="", tool_calls=tc_objs)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_validate_and_write_file_rejects_bad_syntax_and_filename(tmp_path: Path) -> None:
    """Verify _validate_and_write_file rejects disallowed filenames and SyntaxError."""
    exp_dir = tmp_path / "exp_001"
    exp_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ValueError, match="Invalid experiment filename"):
        validate_and_write_file(exp_dir, filename="test.csv", content="x = 1\n")

    with pytest.raises(ValueError, match="SyntaxError"):
        validate_and_write_file(
            exp_dir,
            filename="training.py",
            content="[omitted; use read_exp_file if needed]",
        )


def test_detect_failing_file_identifies_module() -> None:
    """Verify _detect_failing_file extracts the failing module from traceback notes."""
    assert detect_failing_file('File ".../data_preprocessing.py", line 10') == (
        "data_preprocessing.py"
    )
    assert detect_failing_file('File ".../predict.py", line 5') == "predict.py"
    assert detect_failing_file("some generic error") == "training.py"


def test_run_autonomous_loop_auto_baseline_proposes_and_finishes(tmp_path: Path) -> None:
    """Verify exp_001 auto-runs, LLM proposes exp_002, and finish_run evaluates test."""
    config_path, _ = _setup_run_fixture(tmp_path)
    config = load_config(config_path)

    step_responses = [
        _make_llm_response(
            [
                (
                    "c1",
                    "propose_experiment",
                    {
                        "notes": "tuned C=0.5",
                        "training_py": (
                            Path("templates/experiment/training.py")
                            .read_text(encoding="utf-8")
                            .replace("max_iter=1000", "max_iter=500")
                        ),
                    },
                )
            ],
            prompt_tokens=120,
            completion_tokens=40,
        ),
        _make_llm_response(
            [
                (
                    "c2",
                    "finish_run",
                    {
                        "selections": [{"exp_id": "exp_001", "reason": "baseline"}],
                        "memory_summary": "- Auto baseline + tuned C=0.5 ran cleanly.",
                    },
                )
            ],
            prompt_tokens=140,
            completion_tokens=60,
        ),
    ]
    idx = 0

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        nonlocal idx
        _ = kwargs
        resp = step_responses[idx]
        idx += 1
        return resp

    result = run_autonomous_loop(
        config,
        config_path=config_path,
        run_id="auto_r1",
        completion_fn=fake_completion,
        show_progress=False,
    )

    assert result.stopped_reason == "finished"
    assert result.experiments_run == 2  # exp_001 auto-baseline + exp_002 proposed
    assert result.test_evaluated is True
    assert result.token_usage.total_tokens == 360
    assert (config.run.reports_dir / "global_leaderboard.csv").exists()
    assert (config.get_memory_dir() / "SUMMARY.md").exists()
    assert (config.run.reports_dir / config.project.name / "progress.html").exists()


def test_run_autonomous_loop_repairs_failing_experiment(tmp_path: Path) -> None:
    """Verify targeted repair fixes a failing training.py and re-runs."""
    config_path, _ = _setup_run_fixture(tmp_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["run"]["max_experiments_per_run"] = 3
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_config(config_path)

    valid_training = Path("templates/experiment/training.py").read_text(encoding="utf-8")
    step_responses = [
        _make_llm_response(
            [
                (
                    "c1",
                    "propose_experiment",
                    {
                        "notes": "broken training",
                        "training_py": "def train(*args, **kwargs):\n    raise RuntimeError('x')\n",
                    },
                )
            ]
        ),
        _make_llm_response(
            [
                (
                    "c2",
                    "repair_file",
                    {"filename": "training.py", "content": valid_training},
                )
            ]
        ),
        _make_llm_response(
            [
                (
                    "c3",
                    "finish_run",
                    {
                        "selections": [{"exp_id": "exp_002", "reason": "repaired"}],
                        "memory_summary": "- Repaired exp_002.",
                    },
                )
            ]
        ),
    ]
    idx = 0

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        nonlocal idx
        _ = kwargs
        resp = step_responses[idx]
        idx += 1
        return resp

    result = run_autonomous_loop(
        config,
        config_path=config_path,
        run_id="r_repair",
        completion_fn=fake_completion,
        show_progress=False,
    )

    assert result.stopped_reason == "finished"
    assert result.experiments_run == 3  # exp_001 + failed exp_002 + repaired exp_002
    assert result.test_evaluated is True


def test_run_autonomous_loop_enforces_token_budget(tmp_path: Path) -> None:
    """Verify loop stops proposing new experiments when max_tokens_per_run is hit."""
    config_path, _ = _setup_run_fixture(tmp_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["run"]["max_experiments_per_run"] = 5
    raw["agent"] = {"max_tokens_per_run": 100}
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_config(config_path)

    def expensive_completion(**kwargs: Any) -> SimpleNamespace:
        _ = kwargs
        return _make_llm_response(
            [("c1", "propose_experiment", {"notes": "step"})],
            prompt_tokens=80,
            completion_tokens=40,
        )

    result = run_autonomous_loop(
        config,
        config_path=config_path,
        run_id="auto_budget",
        completion_fn=expensive_completion,
        show_progress=False,
    )

    assert result.stopped_reason == "token_budget"
    assert result.token_usage.total_tokens >= config.agent.max_tokens_per_run


def test_progress_bar_helpers() -> None:
    """Verify progress bar postfix formatting and best-metric comparison."""
    usage = TokenUsage(
        prompt_tokens=1200,
        completion_tokens=300,
        total_tokens=1500,
        cost_usd=0.0125,
    )
    assert _format_postfix(last_status="exp_001:SUCCESS", best_metric=0.35, usage=usage) == {
        "last": "exp_001:SUCCESS",
        "tok": "1,500 (in:1,200/out:300)",
        "cost": "$0.0125",
        "best": "0.35000",
    }
    assert _is_better_metric(0.34, current_best=0.35, direction="minimize") is True
    assert _is_better_metric(0.36, current_best=0.35, direction="minimize") is False
    assert _is_better_metric(0.91, current_best=0.90, direction="maximize") is True


def test_build_system_prompt_lists_allowed_packages_and_forbids_installs(tmp_path: Path) -> None:
    """Verify system prompt explicitly constrains allowed libraries and forbids installs."""
    config_path, _ = _setup_run_fixture(tmp_path)
    config = load_config(config_path)
    prompt = build_system_prompt(config)
    assert "scikit-learn" in prompt
    assert "lightgbm" in prompt
    assert "torch" in prompt
    assert "FORBIDDEN" in prompt
    assert "NEVER install packages" in prompt
    assert "String/categorical columns" in prompt
    assert "classes=[0, 1]" in prompt


def test_next_experiment_number_resumes_after_existing_rows() -> None:
    """Verify _next_experiment_number continues sequentially from existing rows."""
    rows = [{"experiment_id": "exp_001"}, {"experiment_id": "exp_037"}]
    assert _next_experiment_number(rows) == 38
    assert _next_experiment_number([]) == 2


def test_run_autonomous_loop_recovers_from_transient_api_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify transient OSError retries once and persistent failure still evaluates best model."""
    monkeypatch.setattr("src.llm.time.sleep", lambda _: None)
    config_path, _ = _setup_run_fixture(tmp_path)
    config = load_config(config_path)

    attempts = 0

    def flaky_completion(**kwargs: Any) -> SimpleNamespace:
        nonlocal attempts
        _ = kwargs
        attempts += 1
        raise OSError("Connection reset by peer")

    result = run_autonomous_loop(
        config,
        config_path=config_path,
        run_id="r_flaky",
        completion_fn=flaky_completion,
        show_progress=False,
    )
    assert attempts == 4  # 1 initial + 3 retries
    assert result.stopped_reason == "api_error"
    assert result.experiments_run == 1  # auto baseline exp_001
    assert result.test_evaluated is True  # best_exp_id (exp_001) still evaluated on test


def test_run_autonomous_loop_forces_strategy_change_on_plateau(tmp_path: Path) -> None:
    """Verify the proposal prompt gains a PROGRESS CHECK once patience is exhausted."""
    config_path, _ = _setup_run_fixture(tmp_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["run"]["max_experiments_per_run"] = 4
    raw["plateau"] = {"patience": 1}
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_config(config_path)

    responses = [
        _make_llm_response([("c1", "propose_experiment", {"notes": "tweak"})]),
        _make_llm_response([("c2", "propose_experiment", {"notes": "stop", "stop_run": True})]),
        _make_llm_response(
            [("c3", "finish_run", {"selections": [], "memory_summary": "- plateau."})]
        ),
    ]
    user_prompts: list[str] = []

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        user_prompts.append(kwargs["messages"][1]["content"])
        return responses[len(user_prompts) - 1]

    run_autonomous_loop(
        config,
        config_path=config_path,
        run_id="r_plateau",
        completion_fn=fake_completion,
        show_progress=False,
    )

    assert "PROGRESS CHECK" not in user_prompts[0]  # only the baseline exists
    assert "PROGRESS CHECK" in user_prompts[1]  # exp_002 did not beat the baseline


def test_run_autonomous_loop_explores_then_assigns_roles(tmp_path: Path) -> None:
    """The explorer records facts first, then each role gets only its own files."""
    config_path, _ = _setup_run_fixture(tmp_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["roles"]["explore"] = True
    raw["run"]["max_experiments_per_run"] = 3
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_config(config_path)
    prompts: dict[str, list[str]] = {}
    offered: list[set[str]] = []

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        function = kwargs["tools"][0]["function"]
        name = function["name"]
        prompts.setdefault(name, []).append(kwargs["messages"][1]["content"])
        args: dict[str, Any]
        if name == "run_analysis":
            args = {"script": "print('positive rate 0.5')"}
        elif name == "record_findings":
            args = {"findings": "F1: balanced target"}
        elif name == "propose_experiment":
            offered.append(set(function["parameters"]["properties"]))
            # Not the modeller's to change on its turn, nor the feature engineer's.
            args = {"notes": "idea", "predict_py": "raise RuntimeError('not allowed')\n"}
        else:
            args = {"selections": [], "memory_summary": "- done"}
        return _make_llm_response([("c", name, args)])

    result = run_autonomous_loop(
        config,
        config_path=config_path,
        run_id="r_roles",
        completion_fn=fake_completion,
        show_progress=False,
    )

    assert result.experiments_run == 3
    assert "positive rate 0.5" in prompts["record_findings"][0]
    feature_prompt = prompts["propose_experiment"][0]
    assert "F1: balanced target" in feature_prompt
    assert "feature engineer" in feature_prompt
    assert offered[0] == {"notes", "data_preprocessing_py", "stop_run"}
    assert offered[1] == {"notes", "training_py", "predict_py", "stop_run"}
    # The unchanged copy did not beat the baseline, and the next role is told so.
    assert "exp_002 was DISCARDED" in prompts["propose_experiment"][1]
    feature_dir = config.get_run_dir("r_roles") / "exp_002"
    assert "not allowed" not in (feature_dir / "predict.py").read_text(encoding="utf-8")
