"""Copy, check and write the files of an experiment."""

import ast
import shutil
from pathlib import Path


ALLOWED_EXP_FILES = frozenset({"data_preprocessing.py", "training.py", "predict.py"})


def _validate_exp_filename(filename: str) -> str:
    """Ensure only allowed experiment filenames can be read or written."""
    if filename not in ALLOWED_EXP_FILES:
        raise ValueError(
            f"Invalid experiment filename {filename!r}; expected one of {sorted(ALLOWED_EXP_FILES)}"
        )
    return filename


def validate_exp_id(exp_id: str) -> str:
    """Ensure exp_id is a simple directory name without path traversal."""
    if not exp_id or "/" in exp_id or "\\" in exp_id or exp_id in {".", ".."}:
        raise ValueError(f"Invalid exp_id: {exp_id!r}")
    return exp_id


def validate_and_write_file(exp_dir: Path, *, filename: str, content: str) -> None:
    """Validate Python syntax via ``ast.parse`` and write an experiment file."""
    _validate_exp_filename(filename)
    if not content.strip():
        raise ValueError(f"Refusing to write empty file: {exp_dir.name}/{filename}")
    try:
        ast.parse(content)
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in {filename} at line {exc.lineno}: {exc.msg}") from exc
    (exp_dir / filename).write_text(content, encoding="utf-8")


def clone_experiment(run_dir: Path, *, src_exp_id: str, dest_exp_id: str) -> Path:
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


def detect_failing_file(notes: str) -> str:
    """Infer which of the 3 experiment files caused a failure from traceback notes."""
    for fname in ("data_preprocessing.py", "training.py", "predict.py"):
        if fname in notes:
            return fname
    return "training.py"


def format_exp_files_context(exp_dir: Path) -> str:
    """Read the 3 files of an experiment for single-turn LLM context."""
    parts: list[str] = []
    for fname in ("data_preprocessing.py", "training.py", "predict.py"):
        fpath = exp_dir / fname
        if fpath.exists():
            parts.append(f"### {fname}\n```python\n{fpath.read_text(encoding='utf-8')}\n```")
    return "\n\n".join(parts)
