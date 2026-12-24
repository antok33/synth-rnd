"""Provider-agnostic harness-driven ML R&D orchestrator powered by LiteLLM."""

import argparse
import ast
import csv
import json
import math
import re
import shutil
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import litellm
from dotenv import load_dotenv
from tqdm import tqdm

from src.config import HarnessConfig, load_config
from src.data_loader import DatasetSchema, load_dataset_schema, load_dev_splits
from src.memory import append_use_case_memory, read_use_case_memory
from src.plateau import build_plateau_prompt, detect_plateau
from src.runner import (
    create_experiment_from_template,
    evaluate_selected_on_test,
    run_experiment,
)


ALLOWED_EXP_FILES = frozenset({"data_preprocessing.py", "training.py", "predict.py"})
DEFAULT_SYSTEM_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "templates" / "system_prompt.md"
)
litellm.drop_params = True

PROPOSE_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "propose_experiment",
            "description": (
                "Propose changes for the next experiment (cloned from the current best). "
                "Provide ONLY the file(s) you want to change, or set stop_run=true if converged."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "notes": {"type": "string", "description": "Short hypothesis for this exp"},
                    "data_preprocessing_py": {
                        "type": "string",
                        "description": "Optional full replacement for data_preprocessing.py",
                    },
                    "training_py": {
                        "type": "string",
                        "description": "Optional full replacement for training.py",
                    },
                    "predict_py": {
                        "type": "string",
                        "description": "Optional full replacement for predict.py",
                    },
                    "stop_run": {
                        "type": "boolean",
                        "description": "Set true to stop iterating and move to test evaluation",
                    },
                },
                "required": ["notes"],
            },
        },
    }
]

REPAIR_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "repair_file",
            "description": "Provide the fixed full Python code for the failing experiment file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "enum": sorted(ALLOWED_EXP_FILES),
                    },
                    "content": {"type": "string", "description": "Fixed full Python file"},
                },
                "required": ["filename", "content"],
            },
        },
    }
]

FINISH_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "finish_run",
            "description": (
                "Select important successful experiments for hidden test evaluation "
                "and summarize learnings for use-case memory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "selections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "exp_id": {"type": "string"},
                                "reason": {"type": "string"},
                            },
                            "required": ["exp_id", "reason"],
                        },
                    },
                    "memory_summary": {
                        "type": "string",
                        "description": "Concise markdown summary of learnings for future runs",
                    },
                },
                "required": ["selections", "memory_summary"],
            },
        },
    }
]


@dataclass(frozen=True)
class TokenUsage:
    """Cumulative LLM token usage and estimated USD cost across a run.

    Attributes
    ----------
    prompt_tokens : int
        Total input tokens consumed.
    completion_tokens : int
        Total output tokens generated.
    total_tokens : int
        Sum of prompt and completion tokens.
    cost_usd : float
        Estimated USD cost across all LLM calls.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True)
class OrchestratorResult:
    """Summary of a completed autonomous orchestrator run.

    Attributes
    ----------
    run_id : str
        Identifier of the executed run.
    experiments_run : int
        Number of experiment rows recorded during the run.
    test_evaluated : bool
        Whether selected experiments were evaluated on the hidden test set.
    token_usage : TokenUsage
        Total LLM token usage and cost for the run.
    stopped_reason : str
        Why the loop ended (``finished``, ``token_budget``, ``max_experiments``,
        or ``no_tool_call``).
    """

    run_id: str
    experiments_run: int
    test_evaluated: bool
    token_usage: TokenUsage
    stopped_reason: str


def _validate_exp_filename(filename: str) -> str:
    """Ensure only allowed experiment filenames can be read or written."""
    if filename not in ALLOWED_EXP_FILES:
        raise ValueError(
            f"Invalid experiment filename {filename!r}; expected one of {sorted(ALLOWED_EXP_FILES)}"
        )
    return filename


def _validate_exp_id(exp_id: str) -> str:
    """Ensure exp_id is a simple directory name without path traversal."""
    if not exp_id or "/" in exp_id or "\\" in exp_id or exp_id in {".", ".."}:
        raise ValueError(f"Invalid exp_id: {exp_id!r}")
    return exp_id


def _validate_and_write_file(exp_dir: Path, *, filename: str, content: str) -> None:
    """Validate Python syntax via ``ast.parse`` and write an experiment file."""
    _validate_exp_filename(filename)
    if not content.strip():
        raise ValueError(f"Refusing to write empty file: {exp_dir.name}/{filename}")
    try:
        ast.parse(content)
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in {filename} at line {exc.lineno}: {exc.msg}") from exc
    (exp_dir / filename).write_text(content, encoding="utf-8")


def _clone_experiment(run_dir: Path, *, src_exp_id: str, dest_exp_id: str) -> Path:
    """Clone the 3 experiment files and ``__init__.py`` into a new experiment dir."""
    src_dir = run_dir / src_exp_id
    dest_dir = run_dir / dest_exp_id
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("__init__.py", *sorted(ALLOWED_EXP_FILES)):
        src_file = src_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, dest_dir / fname)
    return dest_dir


def _detect_failing_file(notes: str) -> str:
    """Infer which of the 3 experiment files caused a failure from traceback notes."""
    for fname in ("data_preprocessing.py", "training.py", "predict.py"):
        if fname in notes:
            return fname
    return "training.py"


def _load_allowed_packages() -> list[str]:
    """Read declared project dependencies from ``pyproject.toml``."""
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if not pyproject_path.exists():
        return ["scikit-learn", "torch", "pandas", "numpy", "joblib", "pyyaml"]
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    raw_deps: list[str] = data.get("project", {}).get("dependencies", [])
    packages: list[str] = []
    for dep in raw_deps:
        name = re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0].strip()
        if name:
            packages.append(name)
    return packages


def _build_train_data_profile(config: HarnessConfig, *, schema: DatasetSchema) -> str:
    """Summarize train-only column types and target classes without touching test data."""
    if not config.data.train_path.exists() or not config.data.val_path.exists():
        return "Train data profile unavailable (train/val file not found)."
    x_train, y_train, _, _ = load_dev_splits(config)
    numeric_cols = list(x_train.select_dtypes(include=["number", "bool"]).columns)
    cat_cols = list(x_train.select_dtypes(exclude=["number", "bool"]).columns)
    target_info = f"dtype={y_train.dtype}"
    if config.project.problem_type in {"binary_classification", "multiclass"}:
        classes = sorted(y_train.dropna().unique().tolist())
        target_info += f", classes={classes}"
    return (
        f"Train rows: {len(x_train)}\n"
        f"Numeric/bool columns ({len(numeric_cols)}): {numeric_cols}\n"
        f"String/categorical columns ({len(cat_cols)}): {cat_cols}\n"
        f"Target '{schema.target_column}': {target_info}"
    )


def build_system_prompt(
    config: HarnessConfig,
    *,
    template_path: Path | None = None,
) -> str:
    """Build the system prompt from ``templates/system_prompt.md``."""
    schema = load_dataset_schema(config.data.schema_path)
    memory = read_use_case_memory(config)
    allowed_packages = ", ".join(_load_allowed_packages())
    data_profile = _build_train_data_profile(config, schema=schema)
    prompt_path = DEFAULT_SYSTEM_PROMPT_PATH if template_path is None else template_path
    template = prompt_path.read_text(encoding="utf-8")
    return template.format(
        project_name=config.project.name,
        problem_type=config.project.problem_type,
        primary_metric=config.evaluation.primary_metric,
        metric_direction=config.evaluation.metric_direction,
        max_inference_latency_ms=config.evaluation.max_inference_latency_ms,
        max_train_time_seconds=config.resource_limits.max_train_time_seconds,
        max_experiments_per_run=config.run.max_experiments_per_run,
        data_profile=data_profile,
        allowed_packages=allowed_packages,
        memory=memory,
    )


def _read_leaderboard_rows(run_dir: Path) -> list[dict[str, str]]:
    """Read all rows from ``run_dir / leaderboard.csv`` if present."""
    csv_path = run_dir / "leaderboard.csv"
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _find_best_experiment(
    rows: list[dict[str, str]],
    *,
    metric_direction: str,
) -> tuple[str | None, float | None]:
    """Return ``(best_exp_id, best_val_metric)`` across successful experiments."""
    best_id: str | None = None
    best_val: float | None = None
    for row in rows:
        if row.get("status") != "SUCCESS":
            continue
        try:
            val = float(row["val_primary_metric"])
        except (KeyError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        if _is_better_metric(val, current_best=best_val, direction=metric_direction):
            best_val = val
            best_id = row["experiment_id"]
    return best_id, best_val


def _is_better_metric(candidate: float, *, current_best: float | None, direction: str) -> bool:
    """Return True if ``candidate`` improves on ``current_best``."""
    if current_best is None:
        return True
    return candidate < current_best if direction == "minimize" else candidate > current_best


def _extract_cost_usd(response: Any) -> float:
    """Safely estimate USD cost for a LiteLLM response, returning 0.0 if unavailable."""
    try:
        return float(litellm.completion_cost(completion_response=response))
    except Exception:
        return 0.0


def _extract_usage(response: Any) -> TokenUsage:
    """Extract prompt, completion, total tokens, and estimated cost from a response."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_t = int(getattr(usage, "completion_tokens", 0) or 0)
    total_t = int(getattr(usage, "total_tokens", prompt_t + completion_t) or 0)
    return TokenUsage(
        prompt_tokens=prompt_t,
        completion_tokens=completion_t,
        total_tokens=total_t,
        cost_usd=_extract_cost_usd(response),
    )


def _add_usage(total: TokenUsage, *, step: TokenUsage) -> TokenUsage:
    """Accumulate ``step`` token usage and cost into ``total``."""
    return TokenUsage(
        prompt_tokens=total.prompt_tokens + step.prompt_tokens,
        completion_tokens=total.completion_tokens + step.completion_tokens,
        total_tokens=total.total_tokens + step.total_tokens,
        cost_usd=total.cost_usd + step.cost_usd,
    )


def _format_postfix(
    *,
    last_status: str,
    best_metric: float | None,
    usage: TokenUsage,
) -> dict[str, str]:
    """Build postfix fields for the live tqdm progress bar."""
    tok_str = f"{usage.total_tokens:,} (in:{usage.prompt_tokens:,}/out:{usage.completion_tokens:,})"
    postfix: dict[str, str] = {
        "last": last_status,
        "tok": tok_str,
        "cost": f"${usage.cost_usd:.4f}",
    }
    if best_metric is not None:
        postfix["best"] = f"{best_metric:.5f}"
    return postfix


def _next_experiment_number(rows: list[dict[str, str]]) -> int:
    """Return the next sequential experiment index based on existing leaderboard rows."""
    max_num = 1
    for row in rows:
        exp_id = row.get("experiment_id", "")
        match = re.fullmatch(r"exp_(\d+)", exp_id)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return max_num + 1


def _call_single_tool(
    call_llm: Callable[..., Any],
    *,
    config: HarnessConfig,
    model: str,
    system_prompt: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    max_retries: int = 3,
) -> tuple[str | None, dict[str, Any], TokenUsage]:
    """Invoke the LLM once with transient network retry and parse its first tool call."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "tools": tools,
        "temperature": config.agent.temperature,
    }
    if config.agent.api_base is not None:
        kwargs["api_base"] = config.agent.api_base

    last_exc: Exception | None = None
    response: Any = None
    for attempt in range(max_retries + 1):
        try:
            response = call_llm(**kwargs)
            break
        except (
            litellm.APIConnectionError,
            litellm.RateLimitError,
            litellm.ServiceUnavailableError,
            litellm.Timeout,
            OSError,
        ) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(2.0 * (2**attempt))

    if response is None and last_exc is not None:
        raise last_exc

    step_usage = _extract_usage(response)
    message = response.choices[0].message
    tool_calls = getattr(message, "tool_calls", None) or []
    if not tool_calls:
        return None, {}, step_usage

    tc = tool_calls[0]
    raw_args = tc.function.arguments
    parsed_args: dict[str, Any] = (
        json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
    )
    return str(tc.function.name), parsed_args, step_usage


def _format_exp_files_context(exp_dir: Path) -> str:
    """Read the 3 files of an experiment for single-turn LLM context."""
    parts: list[str] = []
    for fname in ("data_preprocessing.py", "training.py", "predict.py"):
        fpath = exp_dir / fname
        if fpath.exists():
            parts.append(f"### {fname}\n```python\n{fpath.read_text(encoding='utf-8')}\n```")
    return "\n\n".join(parts)


def _log_experiment(
    pbar: Any,
    *,
    exp_id: str,
    status: str,
    val_metric: float,
    p95_ms: float,
    usage: TokenUsage,
    show_progress: bool,
) -> None:
    """Write a concise per-experiment status line without breaking the progress bar."""
    if show_progress:
        val_str = "None" if math.isnan(val_metric) else f"{val_metric}"
        pbar.write(
            f"[{exp_id}] status={status} val={val_str} p95={p95_ms}ms "
            f"| tok={usage.total_tokens:,} (in={usage.prompt_tokens:,}, "
            f"out={usage.completion_tokens:,}) | cost=${usage.cost_usd:.4f}"
        )


def run_autonomous_loop(
    config: HarnessConfig,
    *,
    config_path: Path,
    run_id: str,
    model_override: str | None = None,
    completion_fn: Callable[..., Any] | None = None,
    show_progress: bool = True,
) -> OrchestratorResult:
    """Run the harness-driven ML R&D loop using any LiteLLM-supported model.

    The harness deterministically scaffolds and runs ``exp_001`` from the verified
    template, then for each subsequent experiment asks the LLM which file(s) to
    modify, runs the experiment immediately, performs targeted file repair on errors,
    and finishes with hidden test evaluation and use-case memory updates.

    Parameters
    ----------
    config : HarnessConfig
        Loaded harness configuration.
    config_path : Path
        Path to ``config.yaml``.
    run_id : str
        Identifier for the run directory.
    model_override : str | None, optional
        Optional model name overriding ``config.agent.model``.
    completion_fn : Callable[..., Any] | None, optional
        Optional completion callable for testing. Defaults to ``litellm.completion``.
    show_progress : bool, optional
        Whether to render a live ``tqdm`` progress bar in the terminal.

    Returns
    -------
    OrchestratorResult
        Summary of experiments run, test evaluation status, and token usage.
    """
    call_llm = litellm.completion if completion_fn is None else completion_fn
    model = model_override if model_override is not None else config.agent.model
    run_dir = config.run.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = build_system_prompt(config)

    usage_total = TokenUsage()
    stopped_reason = "max_experiments"
    test_evaluated = False
    last_status = "starting"
    best_metric: float | None = None

    pbar = tqdm(
        total=config.run.max_experiments_per_run,
        desc=f"Run {run_id}",
        unit="exp",
        disable=not show_progress,
    )
    pbar.set_postfix(
        _format_postfix(last_status=last_status, best_metric=best_metric, usage=usage_total)
    )

    try:
        # 1. Auto-baseline (exp_001) without spending LLM tokens.
        existing_rows = _read_leaderboard_rows(run_dir)
        best_exp_id, best_metric = _find_best_experiment(
            existing_rows, metric_direction=config.evaluation.metric_direction
        )
        if not existing_rows:
            if not (run_dir / "exp_001").exists():
                create_experiment_from_template(run_dir, experiment_id="exp_001")
            entry = run_experiment(
                config,
                config_path=config_path,
                run_id=run_id,
                experiment_id="exp_001",
                notes="auto baseline from template",
            )
            last_status = f"exp_001:{entry.status}"
            if entry.status == "SUCCESS":
                best_exp_id = "exp_001"
                best_metric = entry.val_primary_metric
            pbar.update(1)
            pbar.set_postfix(
                _format_postfix(last_status=last_status, best_metric=best_metric, usage=usage_total)
            )
            _log_experiment(
                pbar,
                exp_id="exp_001",
                status=entry.status,
                val_metric=entry.val_primary_metric,
                p95_ms=entry.p95_latency_ms,
                usage=usage_total,
                show_progress=show_progress,
            )

        # 2. Guided per-experiment loop up to max_experiments_per_run.
        exp_num = _next_experiment_number(_read_leaderboard_rows(run_dir))
        if existing_rows:
            pbar.update(min(len(existing_rows), config.run.max_experiments_per_run))
        while len(_read_leaderboard_rows(run_dir)) < config.run.max_experiments_per_run:
            if usage_total.total_tokens >= config.agent.max_tokens_per_run:
                stopped_reason = "token_budget"
                break

            exp_id = f"exp_{exp_num:03d}"
            exp_num += 1
            base_id = best_exp_id if best_exp_id is not None else "exp_001"
            exp_dir = _clone_experiment(run_dir, src_exp_id=base_id, dest_exp_id=exp_id)

            lb_csv = (run_dir / "leaderboard.csv").read_text(encoding="utf-8").strip()
            user_prompt = (
                f"Current leaderboard.csv:\n{lb_csv}\n\n"
                f"Base experiment ({base_id}) files:\n{_format_exp_files_context(exp_dir)}\n\n"
                f"Propose {exp_id} by calling propose_experiment. Provide ONLY the file(s) you "
                "want to change (leave unchanged files omitted), or set stop_run=true."
            )
            plateau_rows = _read_leaderboard_rows(run_dir)
            plateau_state = detect_plateau(
                plateau_rows,
                metric_direction=config.evaluation.metric_direction,
                patience=config.plateau.patience,
            )
            if plateau_state.is_plateau:
                user_prompt += build_plateau_prompt(plateau_state, rows=plateau_rows)

            try:
                tool_name, args, step_usage = _call_single_tool(
                    call_llm,
                    config=config,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    tools=PROPOSE_TOOL_SCHEMA,
                )
            except (
                litellm.APIConnectionError,
                litellm.RateLimitError,
                litellm.ServiceUnavailableError,
                litellm.Timeout,
                OSError,
            ):
                shutil.rmtree(exp_dir, ignore_errors=True)
                stopped_reason = "api_error"
                break
            usage_total = _add_usage(usage_total, step=step_usage)
            pbar.set_postfix(
                _format_postfix(last_status=last_status, best_metric=best_metric, usage=usage_total)
            )

            if tool_name is None:
                shutil.rmtree(exp_dir, ignore_errors=True)
                stopped_reason = "no_tool_call"
                break

            if args.get("stop_run"):
                shutil.rmtree(exp_dir, ignore_errors=True)
                stopped_reason = "finished"
                break

            notes = str(args.get("notes", f"proposed {exp_id}"))
            file_map = {
                "data_preprocessing.py": args.get("data_preprocessing_py"),
                "training.py": args.get("training_py"),
                "predict.py": args.get("predict_py"),
            }
            for fname, content in file_map.items():
                if isinstance(content, str) and content.strip():
                    try:
                        _validate_and_write_file(exp_dir, filename=fname, content=content)
                    except ValueError as exc:
                        notes = f"{notes} | write error ({fname}): {exc}"

            entry = run_experiment(
                config,
                config_path=config_path,
                run_id=run_id,
                experiment_id=exp_id,
                notes=notes,
            )
            last_status = f"{exp_id}:{entry.status}"
            pbar.update(1)
            pbar.set_postfix(
                _format_postfix(last_status=last_status, best_metric=best_metric, usage=usage_total)
            )
            _log_experiment(
                pbar,
                exp_id=exp_id,
                status=entry.status,
                val_metric=entry.val_primary_metric,
                p95_ms=entry.p95_latency_ms,
                usage=usage_total,
                show_progress=show_progress,
            )

            # Targeted repair if the experiment failed and budget remains.
            repairs = 0
            while (
                entry.status == "FAILED"
                and repairs < 2
                and len(_read_leaderboard_rows(run_dir)) < config.run.max_experiments_per_run
                and usage_total.total_tokens < config.agent.max_tokens_per_run
            ):
                repairs += 1
                failing_file = _detect_failing_file(entry.notes)
                current_code = (exp_dir / failing_file).read_text(encoding="utf-8")
                repair_prompt = (
                    f"{exp_id} FAILED with:\n{entry.notes}\n\n"
                    f"Current {failing_file}:\n```python\n{current_code}\n```\n\n"
                    "Fix ONLY this file by calling repair_file."
                )
                r_tool, r_args, r_usage = _call_single_tool(
                    call_llm,
                    config=config,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=repair_prompt,
                    tools=REPAIR_TOOL_SCHEMA,
                )
                usage_total = _add_usage(usage_total, step=r_usage)
                if r_tool != "repair_file":
                    break
                target_file = str(r_args.get("filename", failing_file))
                fixed_code = str(r_args.get("content", ""))
                try:
                    _validate_and_write_file(exp_dir, filename=target_file, content=fixed_code)
                except ValueError:
                    break
                entry = run_experiment(
                    config,
                    config_path=config_path,
                    run_id=run_id,
                    experiment_id=exp_id,
                    notes=f"repair {repairs} ({target_file})",
                )
                last_status = f"{exp_id}:{entry.status}"
                pbar.update(1)
                pbar.set_postfix(
                    _format_postfix(
                        last_status=last_status, best_metric=best_metric, usage=usage_total
                    )
                )
                _log_experiment(
                    pbar,
                    exp_id=exp_id,
                    status=entry.status,
                    val_metric=entry.val_primary_metric,
                    p95_ms=entry.p95_latency_ms,
                    usage=usage_total,
                    show_progress=show_progress,
                )

            if entry.status == "SUCCESS" and _is_better_metric(
                entry.val_primary_metric,
                current_best=best_metric,
                direction=config.evaluation.metric_direction,
            ):
                best_metric = entry.val_primary_metric
                best_exp_id = exp_id

        # 3. End-of-run hidden test evaluation and memory update.
        final_rows = _read_leaderboard_rows(run_dir)
        best_exp_id, _ = _find_best_experiment(
            final_rows, metric_direction=config.evaluation.metric_direction
        )
        if best_exp_id is not None:
            selections: list[tuple[str, str]] = []
            summary = f"- Best validation experiment: {best_exp_id} ({best_metric})."
            if (
                usage_total.total_tokens < config.agent.max_tokens_per_run
                and stopped_reason != "api_error"
            ):
                lb_csv = (run_dir / "leaderboard.csv").read_text(encoding="utf-8").strip()
                finish_prompt = (
                    f"Run '{run_id}' experiments are complete. Leaderboard:\n{lb_csv}\n\n"
                    "Call finish_run with the successful experiment(s) to evaluate on the hidden "
                    "test set and a concise memory_summary of learnings."
                )
                f_tool, f_args, f_usage = _call_single_tool(
                    call_llm,
                    config=config,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=finish_prompt,
                    tools=FINISH_TOOL_SCHEMA,
                )
                usage_total = _add_usage(usage_total, step=f_usage)

                if f_tool == "finish_run":
                    raw_sel = f_args.get("selections", [])
                    selections = [
                        (_validate_exp_id(str(s["exp_id"])), str(s.get("reason", "selected")))
                        for s in raw_sel
                    ]
                    summary = str(f_args.get("memory_summary", summary))

            if not selections:
                selections = [(best_exp_id, "best validation metric")]

            evaluate_selected_on_test(
                config,
                config_path=config_path,
                run_id=run_id,
                selections=selections,
            )
            append_use_case_memory(config, run_id=run_id, summary=summary)
            test_evaluated = True
            if stopped_reason == "max_experiments":
                stopped_reason = "finished"
    finally:
        pbar.close()

    return OrchestratorResult(
        run_id=run_id,
        experiments_run=len(_read_leaderboard_rows(run_dir)),
        test_evaluated=test_evaluated,
        token_usage=usage_total,
        stopped_reason=stopped_reason,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the provider-agnostic autonomous orchestrator."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Autonomous ML R&D Orchestrator (LiteLLM)")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", default=None, help="Optional LiteLLM model override")
    args = parser.parse_args(argv)

    config_path = args.config.resolve()
    config = load_config(config_path)
    result = run_autonomous_loop(
        config,
        config_path=config_path,
        run_id=args.run_id,
        model_override=args.model,
    )
    print(
        f"Run {result.run_id} stopped ({result.stopped_reason}): "
        f"experiments={result.experiments_run}, test_evaluated={result.test_evaluated}, "
        f"tokens={result.token_usage.total_tokens:,}, cost=${result.token_usage.cost_usd:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
