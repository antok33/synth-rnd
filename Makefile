.PHONY: help run plot test verify format

# Plain `make` shows the menu.
.DEFAULT_GOAL := help

# Settings of `make run`, overridable on the command line.
CONFIG ?= config.yaml
RUN_ID ?=

# Terminal colors
BOLD  := \033[1m
DIM   := \033[2m
GREEN := \033[32m
CYAN  := \033[36m
RESET := \033[0m

# The menu lists every target that has a "##" description.
help: ## Show this menu
	@printf '\n  $(BOLD)$(GREEN)synth-rnd$(RESET)  $(DIM)Autonomous ML R&D Harness$(RESET)\n\n'
	@printf '  $(BOLD)Usage:$(RESET) make $(CYAN)<target>$(RESET)\n\n'
	@awk -F ':.*## ' '/^[a-zA-Z_-]+:.*## / {printf "    $(CYAN)%-10s$(RESET) %s\n", $$1, $$2}' $(firstword $(MAKEFILE_LIST))
	@printf '\n  $(BOLD)Start a run:$(RESET) make run RUN_ID=$(CYAN)<id>$(RESET) CONFIG=$(CYAN)$(CONFIG)$(RESET)\n\n'

run: ## Start a run (needs RUN_ID, takes CONFIG)
	@test -n "$(RUN_ID)" || { echo "RUN_ID is missing: make run RUN_ID=<id> CONFIG=<file>"; exit 1; }
	uv run python -m src.orchestrator --config "$(CONFIG)" --run-id "$(RUN_ID)"

plot: ## Chart all runs of a use case (takes CONFIG)
	uv run python -m src.plot --config "$(CONFIG)"

test: ## Run the unit tests
	uv run pytest

verify: ## Check lint, formatting and types
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src templates/experiment tests

format: ## Fix lint issues and format the code
	uv run ruff check --fix .
	uv run ruff format .
