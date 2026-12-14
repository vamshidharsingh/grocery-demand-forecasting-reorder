# Everything from a clean checkout to the reports, with no manual steps.
# `make all` is the contract: if it does not run, the project is broken.

PY := .venv/bin/python
FRESH := .venv/bin/fresh
UV := uv

.DEFAULT_GOAL := help
.PHONY: help venv install data validate eda recover backtest train reorder simulate tune dashboard lint typecheck test check all clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

venv: ## Create the virtual environment
	$(UV) venv --python 3.12 .venv

install: venv ## Install the package and its development tools
	$(UV) pip install -e ".[dev]" --python .venv/bin/python

data: ## Download the raw dataset and build the curated parquet tables
	$(FRESH) data pull
	$(FRESH) data prepare

validate: ## Run the data contract and write reports/validation
	$(FRESH) data validate

eda: ## Write the exploration figures and tables
	$(FRESH) eda --split train

recover: ## Recover censored demand and write the Phase 2 figures
	$(FRESH) recover --split all

backtest: ## Score every forecaster on rolling origins inside the training split
	$(FRESH) backtest --folds 3

train: ## Fit on the full training split and score the evaluation week, once
	$(FRESH) train

reorder: ## Turn the evaluation forecasts into orders and write the Phase 4 figures
	$(FRESH) reorder --split eval

simulate: ## Run the ordering policies through the shelf and price them
	$(FRESH) simulate --split eval

tune: ## Tune the service level, the supply choices and the model on the folds
	$(FRESH) tune

dashboard: ## Serve the dashboard from the committed result tables
	$(FRESH) dashboard

lint: ## Lint and check formatting
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

typecheck: ## Type check the package
	.venv/bin/mypy

test: ## Run the test suite on the synthetic fixture
	$(PY) -m pytest tests/ -q

check: lint typecheck test ## Everything CI runs

all: install data validate eda recover backtest train reorder simulate tune check ## Rebuild everything from raw data

clean: ## Remove derived data and reports, keeping the raw download
	rm -rf data/parquet reports/figures reports/tables reports/validation
	rm -rf .pytest_cache .ruff_cache .mypy_cache .hypothesis
