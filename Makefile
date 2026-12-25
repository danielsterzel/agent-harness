.PHONY: format install run

format:
	uv run ruff format .
install:
	uv sync
run:
	uv run python harness.py