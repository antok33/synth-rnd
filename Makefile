.PHONY: test verify format

test:
	uv run pytest

verify:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src templates/experiment tests

format:
	uv run ruff check --fix .
	uv run ruff format .
