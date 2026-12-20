"""Unit tests for per-use-case markdown memory."""

from pathlib import Path

from src.config import load_config
from src.memory import append_use_case_memory, get_memory_path, read_use_case_memory


def test_use_case_memory_read_and_append(tmp_path: Path) -> None:
    """Verify memory file defaults when missing and appends across runs."""
    config = load_config(Path(__file__).resolve().parent.parent / "config.yaml", base_dir=tmp_path)

    initial = read_use_case_memory(config)
    assert config.project.name in initial
    assert not get_memory_path(config).exists()

    memory_path = append_use_case_memory(
        config,
        run_id="run_001",
        summary="- StandardScaler + LogisticRegression achieved 0.45 log_loss.",
    )
    append_use_case_memory(
        config,
        run_id="run_002",
        summary="- 2-layer PyTorch MLP improved validation log_loss to 0.39.",
    )

    content = read_use_case_memory(config)
    assert memory_path == get_memory_path(config)
    assert "run_001" in content
    assert "run_002" in content
    assert "LogisticRegression" in content
    assert "PyTorch MLP" in content
