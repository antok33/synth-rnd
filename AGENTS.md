## Tech Stack & Environment
- **Language:** Python 3.13+
- **Dependency Manager:** `uv` (Never use `pip` or `poetry`)
- **Validation:** Dataclasses for configs and structured data
- **Testing & Quality:** `pytest`, `ruff`, `mypy` (strict mode)
- **ML & LLM Stack:** Declared in `pyproject.toml` (`scikit-learn`, `torch`, `pandas`, `pyarrow`, `litellm`)

## Coding Conventions
- **Type Hints:** Required for all public functions, methods, and return types (prefer dataclasses).
- **Paths:** Always use `pathlib.Path` instead of legacy `os.path` functions.
- **Docstrings:** Use numpy-style docstrings for all modules, classes, and public functions.
- **Imports:** Group imports as standard library, third-party, and local, separated by a blank line (enforced by Ruff).
- **Keyword-only arguments:** Functions with 2 or more parameters MUST use keyword-only arguments: put `*` after the
  first positional parameter (the main subject), so that call sites name every other value
  (`preprocess(df, markup_column="markup", ...)`).
  Exceptions: `self`/`cls`, a leading `ctx`/context object, methods of an ABC or Protocol and their overrides (the
  signature must match), and Click callbacks.
- **Simple readable code:** Ensure that the code is readable and understandable by humans.

## Constraints & Rules
- **Never** install system-level packages or unlisted packages at runtime; stick to `[project].dependencies` in `pyproject.toml`.
- **Never** use mutable default arguments (like `def foo(a: list = []):`).
- **Never** inspect or leak `data/<use-case>/test.*` during R&D runs; hidden test evaluation runs strictly out-of-loop via `src/runner.py`.
- **Never** manually regenerate `leaderboard.html` or `leaderboard_data.js`; they are updated deterministically from `templates/leaderboard.html`.
- **Never** commit `.env` (use `.env.example` for documenting required keys).
- **Always** write a unit test for any new utility function or CLI/orchestrator feature added.
- **Never** hard-code a config value in a test. A test that fails when a config value changes is testing the
  config, not the code: read the expected value from the loaded config instead.

## Task Workflow
1. Plan changes before editing, in order to discuss it.
2. Implement changes with matching unit tests.
3. Run `make test` and `make verify` before reporting completion. Ensure both pass with zero errors.
