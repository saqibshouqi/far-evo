# Everyday commands. Everything runs through uv; `make install` creates .venv.
.PHONY: help install lint format typecheck test check demo dashboard verify regenerate bundle

help:
	@echo "install    create the environment (with the analysis extras)"
	@echo "check      lint + type check + tests"
	@echo "demo       run the two-minute demo (no GPU, no model); writes demo-out/"
	@echo "dashboard  rebuild dashboard/index.html from the result files (open it in any browser; press P to present)"
	@echo "verify     check code hash, registered artefacts, manifests and links"
	@echo "regenerate rebuild every result that needs only the shipped tables and compare (about 8 minutes)"
	@echo "bundle     build dist/farevo-bundle.zip for the Kaggle notebooks"

install:
	uv sync --extra analysis

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

demo:
	uv run farevo demo --data demo-data --out demo-out

dashboard:
	uv run python -m dashboard

verify:
	uv run python scripts/verify_release.py

regenerate:
	bash scripts/regenerate_results.sh

bundle:
	uv run python kaggle/build_bundle.py
