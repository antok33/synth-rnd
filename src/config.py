"""Configuration schema and YAML loader for the ML R&D Harness."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


VALID_PROBLEM_TYPES = frozenset({"binary_classification", "multiclass", "regression"})
VALID_METRIC_DIRECTIONS = frozenset({"minimize", "maximize"})
VALID_DATA_EXTENSIONS = frozenset({".parquet", ".csv"})


@dataclass(frozen=True)
class ProjectConfig:
    """Project metadata and ML task type.

    Attributes
    ----------
    name : str
        Use-case identifier (e.g., ``tabular-churn-risk``).
    problem_type : str
        ML problem type: ``binary_classification``, ``multiclass``, or ``regression``.
    """

    name: str
    problem_type: str


@dataclass(frozen=True)
class DataConfig:
    """Filesystem paths for a use-case dataset directory.

    Attributes
    ----------
    dataset_dir : Path
        Root directory for the use-case dataset (e.g., ``data/<use-case-name>``).
    schema_path : Path
        Path to JSON file defining feature column names and target column name.
    train_path : Path
        Path to training split file (``.parquet`` or ``.csv``).
    val_path : Path
        Path to validation split file (``.parquet`` or ``.csv``).
    test_path : Path
        Path to hidden test split file (``.parquet`` or ``.csv``).
    """

    dataset_dir: Path
    schema_path: Path
    train_path: Path
    val_path: Path
    test_path: Path


@dataclass(frozen=True)
class RunConfig:
    """Run-level limits and output directories.

    Attributes
    ----------
    max_experiments_per_run : int
        Maximum number of isolated experiments allowed in a single run.
    runs_dir : Path
        Directory storing one folder per project, with its runs and experiments.
    reports_dir : Path
        Directory storing the global leaderboard across all runs.
    memory_dir : Path
        Directory storing per-use-case markdown memory files.
    """

    max_experiments_per_run: int
    runs_dir: Path
    reports_dir: Path
    memory_dir: Path


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation metric and inference latency targets.

    Attributes
    ----------
    primary_metric : str
        Name of the primary evaluation metric (e.g., ``log_loss``).
    metric_direction : str
        Optimization direction: ``minimize`` or ``maximize``.
    latency_percentile : int
        Percentile used for latency evaluation (e.g., ``95``).
    max_inference_latency_ms : float
        Maximum acceptable inference latency in milliseconds.
    """

    primary_metric: str
    metric_direction: str
    latency_percentile: int
    max_inference_latency_ms: float


@dataclass(frozen=True)
class ResourceLimitsConfig:
    """Execution time, memory, artifact size, and CPU affinity constraints.

    Attributes
    ----------
    max_train_time_seconds : int
        Maximum allowed wall-clock time for training.
    max_inference_time_seconds : int
        Maximum allowed wall-clock time for inference.
    max_memory_gb : float
        Maximum allowed memory usage in gigabytes.
    max_artifact_size_mb : float
        Maximum allowed serialized artifact size in megabytes.
    cpu_affinity_cores : tuple[int, ...]
        CPU core indices assigned to isolated subprocesses.
    """

    max_train_time_seconds: int
    max_inference_time_seconds: int
    max_memory_gb: float
    max_artifact_size_mb: float
    cpu_affinity_cores: tuple[int, ...]


@dataclass(frozen=True)
class AgentConfig:
    """Provider-agnostic LLM orchestrator configuration.

    Attributes
    ----------
    model : str
        LiteLLM model identifier (e.g., ``ollama/qwen2.5-coder:14b``, ``gemini/gemini-2.5-flash``).
    api_base : str | None
        Optional custom API base URL for local or self-hosted endpoints (Ollama, vLLM, LM Studio).
    temperature : float
        Sampling temperature for LLM generation.
    max_tokens_per_run : int
        Hard token budget per autonomous run.
    max_steps_per_run : int
        Maximum LLM tool-calling steps per run.
    """

    model: str
    api_base: str | None
    temperature: float
    max_tokens_per_run: int
    max_steps_per_run: int


@dataclass(frozen=True)
class PlateauConfig:
    """Plateau detection settings for the experiment loop.

    Attributes
    ----------
    patience : int
        Successful experiments without a new best that make the agent reconsider its strategy.
    """

    patience: int


@dataclass(frozen=True)
class RolesConfig:
    """Settings of the agent roles.

    Attributes
    ----------
    explore : bool
        Whether the data explorer runs at the start and on a plateau.
    ensemble_every : int
        Every this many experiments the ensembler takes a turn.
    analysis_timeout_seconds : int
        Longest an analysis script may run.
    max_analysis_chars : int
        Script output shown to the model.
    max_findings_chars : int
        Size of the data facts kept and shown to every role.
    """

    explore: bool = True
    ensemble_every: int = 4
    analysis_timeout_seconds: int = 300
    max_analysis_chars: int = 12_000
    max_findings_chars: int = 8_000


@dataclass(frozen=True)
class HarnessConfig:
    """Top-level configuration for the ML R&D Harness.

    Attributes
    ----------
    version : str
        Configuration schema version.
    project : ProjectConfig
        Project metadata and task configuration.
    data : DataConfig
        Dataset paths configuration.
    run : RunConfig
        Run execution limits and output directories.
    evaluation : EvaluationConfig
        Metric and latency constraints.
    resource_limits : ResourceLimitsConfig
        Compute and storage resource limits.
    agent : AgentConfig
        Provider-agnostic LLM orchestrator settings.
    plateau : PlateauConfig
        Plateau detection settings.
    roles : RolesConfig
        Agent role settings.
    """

    version: str
    project: ProjectConfig
    data: DataConfig
    run: RunConfig
    evaluation: EvaluationConfig
    resource_limits: ResourceLimitsConfig
    agent: AgentConfig
    plateau: PlateauConfig
    roles: RolesConfig

    def get_run_dir(self, run_id: str) -> Path:
        """Return the folder of a run, ``<runs_dir>/<project.name>/<run_id>``."""
        return self.run.runs_dir / self.project.name / run_id

    def get_memory_dir(self) -> Path:
        """Return the memory folder of the use case, ``<memory_dir>/<project.name>``."""
        return self.run.memory_dir / self.project.name


def _resolve_path(raw_path: str, *, base_dir: Path) -> Path:
    """Resolve a configured path relative to ``base_dir`` if not absolute."""
    path = Path(raw_path)
    return path if path.is_absolute() else base_dir / path


def _validate_data_file(path: Path) -> Path:
    """Ensure a configured dataset split file uses ``.parquet`` or ``.csv``."""
    if path.suffix.lower() not in VALID_DATA_EXTENSIONS:
        raise ValueError(
            f"Unsupported data file extension for {path.name!r}; "
            f"expected one of {sorted(VALID_DATA_EXTENSIONS)}"
        )
    return path


def _parse_project(raw: dict[str, Any]) -> ProjectConfig:
    """Parse and validate the ``project`` config section."""
    problem_type = str(raw["problem_type"])
    if problem_type not in VALID_PROBLEM_TYPES:
        raise ValueError(
            f"Invalid problem_type {problem_type!r}; expected one of {sorted(VALID_PROBLEM_TYPES)}"
        )
    return ProjectConfig(name=str(raw["name"]), problem_type=problem_type)


def _parse_data(raw: dict[str, Any], *, base_dir: Path) -> DataConfig:
    """Parse the ``data`` config section and resolve dataset paths."""
    dataset_dir = _resolve_path(str(raw["dataset_dir"]), base_dir=base_dir)
    schema_path = _resolve_path(str(raw["schema_file"]), base_dir=dataset_dir)
    train_path = _validate_data_file(_resolve_path(str(raw["train_file"]), base_dir=dataset_dir))
    val_path = _validate_data_file(_resolve_path(str(raw["val_file"]), base_dir=dataset_dir))
    test_path = _validate_data_file(_resolve_path(str(raw["test_file"]), base_dir=dataset_dir))
    return DataConfig(
        dataset_dir=dataset_dir,
        schema_path=schema_path,
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
    )


def _parse_run(raw: dict[str, Any], *, base_dir: Path) -> RunConfig:
    """Parse and validate the ``run`` config section."""
    max_experiments = int(raw["max_experiments_per_run"])
    if max_experiments < 1:
        raise ValueError(f"max_experiments_per_run must be >= 1, got {max_experiments}")
    return RunConfig(
        max_experiments_per_run=max_experiments,
        runs_dir=_resolve_path(str(raw["runs_dir"]), base_dir=base_dir),
        reports_dir=_resolve_path(str(raw["reports_dir"]), base_dir=base_dir),
        memory_dir=_resolve_path(str(raw["memory_dir"]), base_dir=base_dir),
    )


def _parse_evaluation(raw: dict[str, Any]) -> EvaluationConfig:
    """Parse and validate the ``evaluation`` config section."""
    direction = str(raw["metric_direction"])
    if direction not in VALID_METRIC_DIRECTIONS:
        raise ValueError(
            f"Invalid metric_direction {direction!r}; "
            f"expected one of {sorted(VALID_METRIC_DIRECTIONS)}"
        )
    return EvaluationConfig(
        primary_metric=str(raw["primary_metric"]),
        metric_direction=direction,
        latency_percentile=int(raw["latency_percentile"]),
        max_inference_latency_ms=float(raw["max_inference_latency_ms"]),
    )


def _parse_resource_limits(raw: dict[str, Any]) -> ResourceLimitsConfig:
    """Parse the ``resource_limits`` config section."""
    cores = tuple(int(core) for core in raw["cpu_affinity_cores"])
    return ResourceLimitsConfig(
        max_train_time_seconds=int(raw["max_train_time_seconds"]),
        max_inference_time_seconds=int(raw["max_inference_time_seconds"]),
        max_memory_gb=float(raw["max_memory_gb"]),
        max_artifact_size_mb=float(raw["max_artifact_size_mb"]),
        cpu_affinity_cores=cores,
    )


def _parse_agent(raw: dict[str, Any]) -> AgentConfig:
    """Parse the ``agent`` config section with sensible defaults."""
    raw_base = raw.get("api_base")
    api_base = str(raw_base) if raw_base is not None else None
    max_tokens = int(raw.get("max_tokens_per_run", 500_000))
    max_steps = int(raw.get("max_steps_per_run", 250))
    if max_tokens < 1:
        raise ValueError(f"max_tokens_per_run must be >= 1, got {max_tokens}")
    if max_steps < 1:
        raise ValueError(f"max_steps_per_run must be >= 1, got {max_steps}")
    return AgentConfig(
        model=str(raw.get("model", "ollama/qwen2.5-coder:14b")),
        api_base=api_base,
        temperature=float(raw.get("temperature", 0.2)),
        max_tokens_per_run=max_tokens,
        max_steps_per_run=max_steps,
    )


def _parse_plateau(raw: dict[str, Any]) -> PlateauConfig:
    """Parse the optional ``plateau`` config section."""
    patience = int(raw.get("patience", 10))
    if patience < 1:
        raise ValueError(f"plateau.patience must be >= 1, got {patience}")
    return PlateauConfig(patience=patience)


def _parse_roles(raw: dict[str, Any]) -> RolesConfig:
    """Parse the optional ``roles`` config section."""
    defaults = RolesConfig()
    numbers = {
        name: int(raw.get(name, getattr(defaults, name)))
        for name in (
            "ensemble_every",
            "analysis_timeout_seconds",
            "max_analysis_chars",
            "max_findings_chars",
        )
    }
    for name, value in numbers.items():
        if value < 1:
            raise ValueError(f"roles.{name} must be >= 1, got {value}")
    return RolesConfig(explore=bool(raw.get("explore", defaults.explore)), **numbers)


def load_config(config_path: Path, *, base_dir: Path | None = None) -> HarnessConfig:
    """Load and validate ``config.yaml`` into a ``HarnessConfig`` dataclass.

    Parameters
    ----------
    config_path : Path
        Path to the YAML configuration file.
    base_dir : Path | None, optional
        Base directory used to resolve relative paths. Defaults to ``config_path.parent``.

    Returns
    -------
    HarnessConfig
        Parsed and validated harness configuration.
    """
    resolved_base = config_path.parent if base_dir is None else base_dir
    raw_text = config_path.read_text(encoding="utf-8")
    raw_data: dict[str, Any] = yaml.safe_load(raw_text)

    return HarnessConfig(
        version=str(raw_data["version"]),
        project=_parse_project(raw_data["project"]),
        data=_parse_data(raw_data["data"], base_dir=resolved_base),
        run=_parse_run(raw_data["run"], base_dir=resolved_base),
        evaluation=_parse_evaluation(raw_data["evaluation"]),
        resource_limits=_parse_resource_limits(raw_data["resource_limits"]),
        agent=_parse_agent(raw_data.get("agent", {})),
        plateau=_parse_plateau(raw_data.get("plateau", {})),
        roles=_parse_roles(raw_data.get("roles", {})),
    )
