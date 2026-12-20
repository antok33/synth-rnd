"""Per-use-case markdown memory reader and updater across runs."""

from datetime import UTC, datetime
from pathlib import Path

from src.config import HarnessConfig


def get_memory_path(config: HarnessConfig) -> Path:
    """Return the markdown memory file path for the configured use case.

    Parameters
    ----------
    config : HarnessConfig
        Harness configuration containing project name and memory directory.

    Returns
    -------
    Path
        Path to ``<memory_dir>/<project.name>.md``.
    """
    return config.run.memory_dir / f"{config.project.name}.md"


def read_use_case_memory(config: HarnessConfig) -> str:
    """Read existing use-case memory or return a default starter header.

    Parameters
    ----------
    config : HarnessConfig
        Harness configuration for the target use case.

    Returns
    -------
    str
        Markdown content of the use-case memory file.
    """
    memory_path = get_memory_path(config)
    if memory_path.exists():
        return memory_path.read_text(encoding="utf-8")
    return f"# Use-Case Memory: {config.project.name}\n\nNo prior runs recorded.\n"


def append_use_case_memory(
    config: HarnessConfig,
    *,
    run_id: str,
    summary: str,
) -> Path:
    """Append post-run learnings to the use-case markdown memory file.

    Parameters
    ----------
    config : HarnessConfig
        Harness configuration for the target use case.
    run_id : str
        Identifier of the completed run.
    summary : str
        Markdown summary of findings, effective features, and model insights.

    Returns
    -------
    Path
        Path to the updated memory file.
    """
    memory_path = get_memory_path(config)
    memory_path.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).isoformat()
    section = f"\n## Run `{run_id}` ({timestamp})\n\n{summary.strip()}\n"

    if not memory_path.exists():
        header = f"# Use-Case Memory: {config.project.name}\n"
        memory_path.write_text(header + section, encoding="utf-8")
    else:
        with memory_path.open("a", encoding="utf-8") as handle:
            handle.write(section)

    return memory_path
