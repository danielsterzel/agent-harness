.PHONY: format install 

format:
	uv run ruff format .
install:
	uv sync