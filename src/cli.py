"""CLI entry point for running experiments, evaluating tests, and updating memory."""

import argparse
from pathlib import Path

from src.config import load_config
from src.data_loader import load_dataset_schema
from src.memory import append_use_case_memory, read_use_case_memory
from src.runner import (
    create_experiment_from_template,
    evaluate_selected_on_test,
    run_experiment,
)


def parse_selection_arg(raw: str) -> tuple[str, str]:
    """Parse an ``exp_id:reason`` selection argument into a tuple.

    Parameters
    ----------
    raw : str
        Selection string formatted as ``experiment_id:reason`` or ``experiment_id``.

    Returns
    -------
    tuple[str, str]
        ``(experiment_id, selection_reason)``.
    """
    if ":" in raw:
        exp_id, reason = raw.split(":", 1)
        return exp_id.strip(), reason.strip()
    return raw.strip(), "selected by agent"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ML R&D harness CLI.

    Returns
    -------
    argparse.ArgumentParser
        Configured CLI parser.
    """
    parser = argparse.ArgumentParser(description="ML R&D Harness CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    show_cmd = subparsers.add_parser("show-context", help="Show config, schema, and memory")
    show_cmd.add_argument("--config", type=Path, default=Path("config.yaml"))

    new_cmd = subparsers.add_parser("new-exp", help="Create experiment from template")
    new_cmd.add_argument("--config", type=Path, default=Path("config.yaml"))
    new_cmd.add_argument("--run-id", required=True)
    new_cmd.add_argument("--exp-id", required=True)

    run_cmd = subparsers.add_parser("run-exp", help="Run an isolated experiment")
    run_cmd.add_argument("--config", type=Path, default=Path("config.yaml"))
    run_cmd.add_argument("--run-id", required=True)
    run_cmd.add_argument("--exp-id", required=True)
    run_cmd.add_argument("--notes", default="")

    eval_cmd = subparsers.add_parser(
        "eval-test", help="Evaluate agent-selected experiments on hidden test set"
    )
    eval_cmd.add_argument("--config", type=Path, default=Path("config.yaml"))
    eval_cmd.add_argument("--run-id", required=True)
    eval_cmd.add_argument(
        "--select",
        action="append",
        required=True,
        help="Experiment selection in 'exp_id:reason' format (repeatable)",
    )

    mem_cmd = subparsers.add_parser("save-memory", help="Append run learnings to use-case memory")
    mem_cmd.add_argument("--config", type=Path, default=Path("config.yaml"))
    mem_cmd.add_argument("--run-id", required=True)
    mem_cmd.add_argument("--summary", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute a CLI command and return a process exit code.

    Parameters
    ----------
    argv : list[str] | None, optional
        Optional argument list for testing. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status code (0 on success).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path: Path = args.config.resolve()
    config = load_config(config_path)

    if args.command == "show-context":
        schema = load_dataset_schema(config.data.schema_path)
        memory = read_use_case_memory(config)
        print(f"Use Case: {config.project.name} ({config.project.problem_type})")
        print(f"Metric: {config.evaluation.primary_metric} ({config.evaluation.metric_direction})")
        print(f"Max Experiments/Run: {config.run.max_experiments_per_run}")
        print(f"Train Timeout (s): {config.resource_limits.max_train_time_seconds}")
        print(f"Features ({len(schema.feature_columns)}): {list(schema.feature_columns)}")
        print(f"Target: {schema.target_column}")
        print("\n--- Use-Case Memory ---")
        print(memory)
        return 0

    if args.command == "new-exp":
        run_dir = config.run.runs_dir / args.run_id
        exp_dir = create_experiment_from_template(run_dir, experiment_id=args.exp_id)
        print(f"Created experiment: {exp_dir}")
        return 0

    if args.command == "run-exp":
        entry = run_experiment(
            config,
            config_path=config_path,
            run_id=args.run_id,
            experiment_id=args.exp_id,
            notes=args.notes,
        )
        print(
            f"{entry.experiment_id}: status={entry.status} "
            f"val={entry.val_primary_metric} p95_ms={entry.p95_latency_ms} "
            f"train_s={entry.train_runtime_sec}"
        )
        return 0

    if args.command == "eval-test":
        selections = [parse_selection_arg(item) for item in args.select]
        entries = evaluate_selected_on_test(
            config,
            config_path=config_path,
            run_id=args.run_id,
            selections=selections,
        )
        for item in entries:
            print(
                f"{item.experiment_id}: test={item.test_primary_metric} "
                f"gap={item.generalization_gap} reason={item.selection_reason}"
            )
        return 0

    if args.command == "save-memory":
        path = append_use_case_memory(config, run_id=args.run_id, summary=args.summary)
        print(f"Updated memory: {path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
