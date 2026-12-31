"""Harness-driven ML R&D loop: explore, propose, run, repair, then evaluate on test."""

import argparse
import csv
import math
import re
import shutil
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
from src.experiments import (
    clone_experiment,
    detect_failing_file,
    format_exp_files_context,
    validate_and_write_file,
    validate_exp_id,
)
from src.leaderboard import RunLeaderboardEntry
from src.llm import API_ERRORS, TokenUsage, add_usage, call_single_tool
from src.memory import append_use_case_memory, read_findings, read_use_case_memory
from src.plateau import PlateauState, build_plateau_prompt, detect_plateau
from src.plot import write_progress_chart
from src.roles.explorer import explore_data
from src.roles.prompts import load_role_prompt
from src.roles.rules import EXPLORER, Role, choose_role, role_note, should_explore
from src.runner import (
    create_experiment_from_template,
    evaluate_selected_on_test,
    run_experiment,
)
from src.tools import FINISH_TOOL_SCHEMA, REPAIR_TOOL_SCHEMA, propose_schema


DEFAULT_SYSTEM_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "templates" / "system_prompt.md"
)
MAX_REPAIRS = 2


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


@dataclass(frozen=True)
class RunContext:
    """What stays the same during a run.

    Attributes
    ----------
    config : HarnessConfig
        Loaded harness configuration.
    config_path : Path
        Path to ``config.yaml``.
    run_id : str
        Identifier of the run.
    run_dir : Path
        Directory of the run.
    model : str
        LiteLLM model identifier.
    call_llm : Callable[..., Any]
        LiteLLM completion function.
    system_prompt : str
        System prompt of every call.
    pbar : Any
        Progress bar.
    show_progress : bool
        Whether to print a line per experiment.
    """

    config: HarnessConfig
    config_path: Path
    run_id: str
    run_dir: Path
    model: str
    call_llm: Callable[..., Any]
    system_prompt: str
    pbar: Any
    show_progress: bool


@dataclass
class RunState:
    """What changes during a run.

    Attributes
    ----------
    best_id : str | None
        Best successful experiment, the base of the next one.
    best_metric : float | None
        Its validation metric.
    usage : TokenUsage
        Tokens and cost so far.
    last_status : str
        Status of the last experiment, shown in the progress bar.
    explored : bool
        Whether the data explorer has run.
    """

    best_id: str | None = None
    best_metric: float | None = None
    usage: TokenUsage = TokenUsage()
    last_status: str = "starting"
    explored: bool = False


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
    x_train, y_train, x_val, _ = load_dev_splits(config)
    numeric_cols = list(x_train.select_dtypes(include=["number", "bool"]).columns)
    cat_cols = list(x_train.select_dtypes(exclude=["number", "bool"]).columns)
    target_info = f"dtype={y_train.dtype}"
    if config.project.problem_type in {"binary_classification", "multiclass"}:
        classes = sorted(y_train.dropna().unique().tolist())
        target_info += f", classes={classes}"
    return (
        f"Train rows: {len(x_train)}\n"
        f"Validation rows: {len(x_val)}\n"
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
        max_inference_time_seconds=config.resource_limits.max_inference_time_seconds,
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


def _feedback(rows: list[dict[str, str]], *, best_id: str | None) -> str:
    """Say whether the last experiment became the new base or was thrown away."""
    last = rows[-1]["experiment_id"]
    if last == best_id:
        return f"{last} was KEPT: it is the best so far and the base of this experiment."
    score = rows[-1]["val_primary_metric"]
    return (
        f"{last} was DISCARDED (status {rows[-1]['status']}, score {score}). Its changes are NOT "
        f"in the base files, which come from {best_id}."
    )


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


def _refresh_progress(ctx: RunContext, *, state: RunState) -> None:
    """Show the latest status, best score and usage in the progress bar."""
    ctx.pbar.set_postfix(
        _format_postfix(
            last_status=state.last_status, best_metric=state.best_metric, usage=state.usage
        )
    )


def _report(ctx: RunContext, *, state: RunState, entry: RunLeaderboardEntry) -> None:
    """Advance the progress bar and print the result of an experiment."""
    state.last_status = f"{entry.experiment_id}:{entry.status}"
    ctx.pbar.update(1)
    _refresh_progress(ctx, state=state)
    _log_experiment(
        ctx.pbar,
        exp_id=entry.experiment_id,
        status=entry.status,
        val_metric=entry.val_primary_metric,
        p95_ms=entry.p95_latency_ms,
        usage=state.usage,
        show_progress=ctx.show_progress,
    )


def _run(ctx: RunContext, *, exp_id: str, notes: str) -> RunLeaderboardEntry:
    """Run one experiment of this run."""
    return run_experiment(
        ctx.config,
        config_path=ctx.config_path,
        run_id=ctx.run_id,
        experiment_id=exp_id,
        notes=notes,
    )


def _keep_if_better(ctx: RunContext, *, state: RunState, entry: RunLeaderboardEntry) -> None:
    """Make a successful experiment the new base if it beats the best score."""
    if entry.status == "SUCCESS" and _is_better_metric(
        entry.val_primary_metric,
        current_best=state.best_metric,
        direction=ctx.config.evaluation.metric_direction,
    ):
        state.best_metric = entry.val_primary_metric
        state.best_id = entry.experiment_id


def _has_room(ctx: RunContext) -> bool:
    """Return True while the run may record more experiments."""
    return len(_read_leaderboard_rows(ctx.run_dir)) < ctx.config.run.max_experiments_per_run


def _over_budget(ctx: RunContext, *, state: RunState) -> bool:
    """Return True once the token budget of the run is used up."""
    return state.usage.total_tokens >= ctx.config.agent.max_tokens_per_run


def _run_baseline(ctx: RunContext, *, state: RunState) -> None:
    """Run the template as ``exp_001``, without spending tokens."""
    if not (ctx.run_dir / "exp_001").exists():
        create_experiment_from_template(ctx.run_dir, experiment_id="exp_001")
    entry = _run(ctx, exp_id="exp_001", notes="auto baseline from template")
    _keep_if_better(ctx, state=state, entry=entry)
    _report(ctx, state=state, entry=entry)


def _explore_if_due(ctx: RunContext, *, state: RunState, plateau: PlateauState) -> str:
    """Run the data explorer when the rules ask for it.

    Returns why the run has to stop, or an empty string.
    """
    if not ctx.config.roles.explore or not should_explore(
        explored=state.explored,
        experiments_since_best=plateau.experiments_since_best,
        patience=ctx.config.plateau.patience,
    ):
        return ""
    state.explored = True
    ctx.pbar.write(f"[{EXPLORER}] analysing the training data")
    try:
        usage = explore_data(
            ctx.config,
            call_llm=ctx.call_llm,
            model=ctx.model,
            system_prompt=ctx.system_prompt,
            leaderboard=(ctx.run_dir / "leaderboard.csv").read_text(encoding="utf-8"),
        )
    except API_ERRORS:
        return "api_error"
    state.usage = add_usage(state.usage, step=usage)
    return "token_budget" if _over_budget(ctx, state=state) else ""


def _build_proposal_prompt(
    ctx: RunContext,
    *,
    state: RunState,
    rows: list[dict[str, str]],
    plateau: PlateauState,
    role: Role,
    exp_id: str,
    exp_dir: Path,
) -> str:
    """Assemble what a role sees before it proposes an experiment."""
    leaderboard = (ctx.run_dir / "leaderboard.csv").read_text(encoding="utf-8").strip()
    prompt = (
        f"Current leaderboard.csv:\n{leaderboard}\n\n"
        f"{_feedback(rows, best_id=state.best_id)}\n\n"
        f"Data facts:\n{read_findings(ctx.config) or 'None yet.'}\n\n"
        f"Your role: {load_role_prompt(role.name)}\n"
        f"You may only change: {', '.join(role.files)}.\n\n"
        f"Base experiment ({state.best_id or 'exp_001'}) files:\n"
        f"{format_exp_files_context(exp_dir)}\n\n"
        f"Propose {exp_id} by calling propose_experiment. Provide ONLY the file(s) you "
        "want to change (leave unchanged files omitted), or set stop_run=true."
    )
    if plateau.is_plateau:
        prompt += build_plateau_prompt(plateau, rows=rows)
    return prompt


def _write_proposal(exp_dir: Path, *, args: dict[str, Any], role: Role, notes: str) -> str:
    """Write the proposed files the role may change and return the notes, with any errors."""
    for name in role.files:
        content = args.get(name.replace(".", "_"))
        if isinstance(content, str) and content.strip():
            try:
                validate_and_write_file(exp_dir, filename=name, content=content)
            except ValueError as exc:
                notes = f"{notes} | write error ({name}): {exc}"
    return notes


def _repair(
    ctx: RunContext,
    *,
    state: RunState,
    entry: RunLeaderboardEntry,
    role: Role,
) -> RunLeaderboardEntry:
    """Let the model fix a failed experiment, at most ``MAX_REPAIRS`` times."""
    exp_id = entry.experiment_id
    exp_dir = ctx.run_dir / exp_id
    for attempt in range(1, MAX_REPAIRS + 1):
        if entry.status != "FAILED" or not _has_room(ctx) or _over_budget(ctx, state=state):
            break
        failing_file = detect_failing_file(entry.notes)
        current_code = (exp_dir / failing_file).read_text(encoding="utf-8")
        tool_name, args, usage = call_single_tool(
            ctx.call_llm,
            config=ctx.config,
            model=ctx.model,
            system_prompt=ctx.system_prompt,
            user_prompt=(
                f"{exp_id} FAILED with:\n{entry.notes}\n\n"
                f"Current {failing_file}:\n```python\n{current_code}\n```\n\n"
                "Fix ONLY this file by calling repair_file."
            ),
            tools=REPAIR_TOOL_SCHEMA,
        )
        state.usage = add_usage(state.usage, step=usage)
        if tool_name != "repair_file":
            break
        target_file = str(args.get("filename", failing_file))
        try:
            validate_and_write_file(
                exp_dir, filename=target_file, content=str(args.get("content", ""))
            )
        except ValueError:
            break
        notes = role_note(role.name, note=f"repair {attempt} ({target_file})")
        entry = _run(ctx, exp_id=exp_id, notes=notes)
        _report(ctx, state=state, entry=entry)
    return entry


def _run_next_experiment(
    ctx: RunContext,
    *,
    state: RunState,
    rows: list[dict[str, str]],
    plateau: PlateauState,
    exp_id: str,
) -> str:
    """Let the role whose turn it is propose an experiment, then run and repair it.

    Returns why the run has to stop, or an empty string.
    """
    role = choose_role(rows, ensemble_every=ctx.config.roles.ensemble_every)
    exp_dir = clone_experiment(
        ctx.run_dir, src_exp_id=state.best_id or "exp_001", dest_exp_id=exp_id
    )
    prompt = _build_proposal_prompt(
        ctx,
        state=state,
        rows=rows,
        plateau=plateau,
        role=role,
        exp_id=exp_id,
        exp_dir=exp_dir,
    )

    def _discard(reason: str) -> str:
        shutil.rmtree(exp_dir, ignore_errors=True)
        return reason

    try:
        tool_name, args, usage = call_single_tool(
            ctx.call_llm,
            config=ctx.config,
            model=ctx.model,
            system_prompt=ctx.system_prompt,
            user_prompt=prompt,
            tools=propose_schema(role),
        )
    except API_ERRORS:
        return _discard("api_error")
    state.usage = add_usage(state.usage, step=usage)
    _refresh_progress(ctx, state=state)
    if tool_name is None:
        return _discard("no_tool_call")
    if args.get("stop_run"):
        return _discard("finished")

    notes = role_note(role.name, note=str(args.get("notes", f"proposed {exp_id}")))
    notes = _write_proposal(exp_dir, args=args, role=role, notes=notes)
    entry = _run(ctx, exp_id=exp_id, notes=notes)
    _report(ctx, state=state, entry=entry)
    entry = _repair(ctx, state=state, entry=entry, role=role)
    _keep_if_better(ctx, state=state, entry=entry)
    return ""


def _run_experiments(ctx: RunContext, *, state: RunState) -> str:
    """Run experiments until a limit is reached and return why they ended."""
    exp_num = _next_experiment_number(_read_leaderboard_rows(ctx.run_dir))
    while _has_room(ctx):
        if _over_budget(ctx, state=state):
            return "token_budget"
        rows = _read_leaderboard_rows(ctx.run_dir)
        plateau = detect_plateau(
            rows,
            metric_direction=ctx.config.evaluation.metric_direction,
            patience=ctx.config.plateau.patience,
        )
        stop = _explore_if_due(ctx, state=state, plateau=plateau) or _run_next_experiment(
            ctx,
            state=state,
            rows=rows,
            plateau=plateau,
            exp_id=f"exp_{exp_num:03d}",
        )
        if stop:
            return stop
        exp_num += 1
    return "max_experiments"


def _finish(ctx: RunContext, *, state: RunState, stopped_reason: str) -> bool:
    """Evaluate on the hidden test set and save the run summary.

    Returns False if no experiment succeeded, so there was nothing to evaluate.
    """
    rows = _read_leaderboard_rows(ctx.run_dir)
    best_id, _ = _find_best_experiment(
        rows, metric_direction=ctx.config.evaluation.metric_direction
    )
    if best_id is None:
        return False

    selections: list[tuple[str, str]] = []
    summary = f"- Best validation experiment: {best_id} ({state.best_metric})."
    if not _over_budget(ctx, state=state) and stopped_reason != "api_error":
        leaderboard = (ctx.run_dir / "leaderboard.csv").read_text(encoding="utf-8").strip()
        tool_name, args, usage = call_single_tool(
            ctx.call_llm,
            config=ctx.config,
            model=ctx.model,
            system_prompt=ctx.system_prompt,
            user_prompt=(
                f"Run '{ctx.run_id}' experiments are complete. Leaderboard:\n{leaderboard}\n\n"
                "Call finish_run with the successful experiment(s) to evaluate on the hidden "
                "test set and a concise memory_summary of learnings."
            ),
            tools=FINISH_TOOL_SCHEMA,
        )
        state.usage = add_usage(state.usage, step=usage)
        if tool_name == "finish_run":
            selections = [
                (validate_exp_id(str(s["exp_id"])), str(s.get("reason", "selected")))
                for s in args.get("selections", [])
            ]
            summary = str(args.get("memory_summary", summary))

    evaluate_selected_on_test(
        ctx.config,
        config_path=ctx.config_path,
        run_id=ctx.run_id,
        selections=selections or [(best_id, "best validation metric")],
    )
    append_use_case_memory(ctx.config, run_id=ctx.run_id, summary=summary)
    return True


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
    run_dir = config.get_run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = build_system_prompt(config)
    pbar = tqdm(
        total=config.run.max_experiments_per_run,
        desc=f"Run {run_id}",
        unit="exp",
        disable=not show_progress,
    )
    ctx = RunContext(
        config=config,
        config_path=config_path,
        run_id=run_id,
        run_dir=run_dir,
        model=model_override if model_override is not None else config.agent.model,
        call_llm=litellm.completion if completion_fn is None else completion_fn,
        system_prompt=system_prompt,
        pbar=pbar,
        show_progress=show_progress,
    )
    state = RunState()
    _refresh_progress(ctx, state=state)

    try:
        # 1. Baseline, unless the run is being resumed.
        existing_rows = _read_leaderboard_rows(run_dir)
        state.best_id, state.best_metric = _find_best_experiment(
            existing_rows, metric_direction=config.evaluation.metric_direction
        )
        if existing_rows:
            pbar.update(min(len(existing_rows), config.run.max_experiments_per_run))
        else:
            _run_baseline(ctx, state=state)

        # 2. Experiments proposed by the roles.
        stopped_reason = _run_experiments(ctx, state=state)

        # 3. Hidden test evaluation and memory.
        test_evaluated = _finish(ctx, state=state, stopped_reason=stopped_reason)
        if test_evaluated and stopped_reason == "max_experiments":
            stopped_reason = "finished"
    finally:
        pbar.close()

    write_progress_chart(config)
    return OrchestratorResult(
        run_id=run_id,
        experiments_run=len(_read_leaderboard_rows(run_dir)),
        test_evaluated=test_evaluated,
        token_usage=state.usage,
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
