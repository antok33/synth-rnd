"""The data explorer: it studies the training data with its own script and records facts."""

import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import HarnessConfig
from src.data_loader import load_dataset_schema, load_split
from src.llm import TokenUsage, add_usage, call_single_tool
from src.memory import read_findings, save_findings
from src.roles.prompts import load_role_prompt
from src.runner import build_isolated_env
from src.tools import ANALYSIS_TOOL_SCHEMA, FINDINGS_TOOL_SCHEMA


ANALYSIS_DATA_NAME = "train.parquet"
MAX_ANALYSIS_ATTEMPTS = 2


def run_analysis(config: HarnessConfig, *, script: str) -> tuple[bool, str]:
    """Run an analysis script in a temporary folder that holds only training data.

    The folder gets ``train.parquet`` with the schema features and the target. The script runs
    without API keys, but it is not sandboxed.

    Parameters
    ----------
    config : HarnessConfig
        Loaded harness configuration.
    script : str
        Python source written by the data explorer.

    Returns
    -------
    tuple[bool, str]
        Whether the script succeeded, and its output (the error on failure), shortened to
        ``roles.max_analysis_chars``.
    """
    schema = load_dataset_schema(config.data.schema_path)
    x_train, y_train = load_split(config.data.train_path, schema=schema)
    limit = config.roles.max_analysis_chars
    timeout = config.roles.analysis_timeout_seconds

    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        data = pd.concat([x_train, y_train], axis=1)
        data.to_parquet(folder / ANALYSIS_DATA_NAME, index=False)
        (folder / "analysis.py").write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "analysis.py"],
                cwd=folder,
                env=build_isolated_env(),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"analysis exceeded {timeout}s"

    if proc.returncode != 0:
        # The end of a traceback says what went wrong.
        return False, proc.stderr.strip()[-limit:]
    return True, proc.stdout.strip()[:limit]


def explore_data(
    config: HarnessConfig,
    *,
    call_llm: Callable[..., Any],
    model: str,
    system_prompt: str,
    leaderboard: str,
) -> TokenUsage:
    """Let the data explorer analyse the training data and update the data facts.

    Parameters
    ----------
    config : HarnessConfig
        Loaded harness configuration.
    call_llm : Callable[..., Any]
        LiteLLM completion function.
    model : str
        Model to call.
    system_prompt : str
        System prompt of the run.
    leaderboard : str
        Scores so far, so the analysis can target weak points.

    Returns
    -------
    TokenUsage
        Tokens used.
    """
    findings = read_findings(config) or "None yet."
    prompt = load_role_prompt(
        "explorer",
        findings=findings,
        leaderboard=leaderboard,
        data_file=ANALYSIS_DATA_NAME,
        timeout_seconds=config.roles.analysis_timeout_seconds,
        max_output_chars=config.roles.max_analysis_chars,
    )
    usage = TokenUsage()
    output = ""
    succeeded = False
    for _ in range(MAX_ANALYSIS_ATTEMPTS):
        _, args, step = call_single_tool(
            call_llm,
            config=config,
            model=model,
            system_prompt=system_prompt,
            user_prompt=prompt,
            tools=ANALYSIS_TOOL_SCHEMA,
        )
        usage = add_usage(usage, step=step)
        script = str(args.get("script", ""))
        if not script.strip():
            return usage
        succeeded, output = run_analysis(config, script=script)
        if succeeded:
            break
        prompt += f"\n\nThe previous script failed, fix it:\n{output}"
    if not succeeded:
        return usage

    _, args, step = call_single_tool(
        call_llm,
        config=config,
        model=model,
        system_prompt=system_prompt,
        user_prompt=load_role_prompt(
            "explorer_findings",
            findings=findings,
            leaderboard=leaderboard,
            output=output,
            max_findings_chars=config.roles.max_findings_chars,
        ),
        tools=FINDINGS_TOOL_SCHEMA,
    )
    findings = str(args.get("findings", ""))
    if findings.strip():
        save_findings(config, findings=findings)
    return add_usage(usage, step=step)
