# Autonomous ML R&D Harness (`synth-rnd`)

Lightweight, provider-agnostic ML R&D harness that runs isolated experiments (`data_preprocessing.py`, `training.py`, `predict.py`), tracks live validation leaderboards in HTML/CSV without spending LLM tokens, evaluates selected candidates on a hidden test set, and accumulates per-use-case memory across runs.

## How It Works

![Harness Workflow](assets/harness-flow.gif)

1. **Context & Memory:** Loads `config.yaml`, `schema.json`, a `train`-only profile (column types and encoded target classes), and prior `memory/<use-case-name>/SUMMARY.md`, while restricting imports to packages declared in `pyproject.toml`.
2. **Auto-Baseline & Guided Experiment Loop:** The harness scaffolds and runs `exp_001` automatically (0 LLM tokens). For each subsequent experiment up to `max_experiments_per_run`, it clones the current best experiment, asks the LLM which file(s) to modify, validates Python syntax (`ast.parse`), and executes `data_preprocessing.py` → `training.py` → `predict.py` in a single-thread subprocess with per-stage timeouts. On failure, it triggers targeted single-file repair (up to 2 retries) while showing live `tqdm` progress, input/output tokens, and estimated USD cost.
3. **Live Leaderboard (0 Tokens):** Each run updates `runs/<use-case-name>/<run_id>/leaderboard.csv` and `leaderboard_data.js` so `runs/<use-case-name>/<run_id>/leaderboard.html` auto-refreshes in your browser.
4. **Hidden Test & Memory:** At the end of the run, the harness evaluates the agent's selected experiments on `test` into `reports/global_leaderboard.csv` (`reports/leaderboard.html`) and saves learnings to `memory/<use-case-name>/SUMMARY.md`.

## Agent Roles

The harness, not the model, picks who acts. The rules are in `src/roles/rules.py`, and each role's prompt is a Markdown file in `templates/roles/`.

| Role | When | May change |
| --- | --- | --- |
| Data explorer | At the start, and every `plateau.patience` experiments without a new best | Nothing: its script studies the training data and records data facts |
| Feature engineer | Takes turns with the modeller | `data_preprocessing.py` |
| Modeller | Takes turns with the feature engineer | `training.py`, `predict.py` |
| Ensembler | Every `roles.ensemble_every` experiments, after two successful model experiments | `training.py`, `predict.py` |

Data facts are kept in `memory/<use-case-name>/FINDINGS.md` and shown to every role. Each prompt also says whether the last experiment was kept or discarded. Set `roles.explore: false` to switch the explorer off.

The explorer's script runs in a temporary folder with the training split only, and agent code gets no API keys. **This is not a sandbox:** that code runs with your user account.

## Setup

```bash
uv sync
```

## Dataset Layout

Place each use case under `data/<use-case-name>/` with `.parquet` or `.csv` splits (no other formats) and a `schema.json`:

```text
data/<use-case-name>/
├── schema.json
├── train.csv            # or train.parquet
├── val.csv              # or val.parquet
└── test.csv             # or test.parquet (used only at end of run)
```

Example `schema.json`:

```json
{
  "features": ["age", "monthly_income", "department", "work_mode"],
  "target": "attrition"
}
```

- All three splits (`train`, `val`, `test`) must contain the `features` and `target` columns.
- Mixed numeric, boolean, and string/categorical feature columns are supported.
- Non-numeric classification targets (e.g., `"No"`/`"Yes"`) are deterministically encoded to `0..K-1` by the data loader.

Update `project`, `data`, `evaluation`, `resource_limits`, and `agent` in `config.yaml`. If using API models, copy `.env.example` to `.env` and add your API key (`.env` is gitignored).

## Running the Autonomous Agent

The short form is `make run RUN_ID=<id> [CONFIG=<file>]` (`CONFIG` defaults to `config.yaml`). Run `make` to see all commands.

```bash
# Using the model configured in config.yaml (with live progress bar & token counter)
uv run python -m src.orchestrator --config config.yaml --run-id run_001

# Local open-source model via Ollama
uv run python -m src.orchestrator --config config.yaml --run-id run_001 --model ollama/qwen2.5-coder:14b

# Local OpenAI-compatible server (vLLM / LM Studio: set agent.api_base in config.yaml)
uv run python -m src.orchestrator --config config.yaml --run-id run_001 --model openai/your-local-model

# Proprietary APIs (set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY)
uv run python -m src.orchestrator --config config.yaml --run-id run_001 --model gemini/gemini-2.5-flash
```

## Kaggle Competitions

The harness will be optimized by participating in Kaggle competitions. Each competition serves as a real-world benchmark: the harness runs autonomously on the competition data, and what works (and what does not) feeds back into the harness itself (prompts, loop logic, constraints).

The results of every competition the harness participates in will be reported in this repository.

| Competition | Metric | Harness result | Notes |
| --- | --- | --- | --- |
| _No competitions yet_ | | | |

## Tested Models

- `gemini-flash-3.8`
- `gemini/gemini-3.5-flash-lite`

### Viewing Leaderboards
- **Progress Chart:** `reports/<use-case-name>/progress.html` shows the score of every experiment, run by run. It is written when a run finishes, or with `make plot CONFIG=<file>`.
- **Live Run Leaderboard:** Open `runs/<use-case-name>/<run_id>/leaderboard.html` in a browser (enable **Auto-refresh (5s)**).
- **Global Test Leaderboard:** Open `reports/leaderboard.html` after a run finishes.
- **Use-Case Memory:** Stored in `memory/<use-case-name>/SUMMARY.md` and loaded automatically on future runs.

## Tools & CLI Reference

### Orchestrator LLM Tools (`src.orchestrator`)
- `propose_experiment`: Clones the current best experiment and submits `notes` plus only the modified file(s) (`data_preprocessing_py`, `training_py`, `predict_py`), or sets `stop_run=true`.
- `repair_file`: Triggered automatically on `FAILED` runs (up to 2 retries) to fix only the failing module (`data_preprocessing.py`, `training.py`, or `predict.py`).
- `finish_run`: Selects one or more successful experiments (`selections`) for out-of-loop hidden test evaluation and writes `memory_summary` to `memory/<use-case-name>/SUMMARY.md`.

### Manual CLI (`src.cli`)

```bash
# Inspect config, schema, and use-case memory
uv run python -m src.cli show-context --config config.yaml

# Scaffold and run a single isolated experiment
uv run python -m src.cli new-exp --config config.yaml --run-id run_001 --exp-id exp_001
uv run python -m src.cli run-exp --config config.yaml --run-id run_001 --exp-id exp_001 --notes "baseline"

# Evaluate selected experiments on the hidden test set and update memory
uv run python -m src.cli eval-test --config config.yaml --run-id run_001 --select exp_001:"baseline"
uv run python -m src.cli save-memory --config config.yaml --run-id run_001 --summary "- Key findings..."

# Run tests and static checks
make test
make verify
```
