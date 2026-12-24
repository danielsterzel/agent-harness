.PHONY: format install run

format:
	uv run ruff format .
install:
	uv sync
run:
	python harness.py