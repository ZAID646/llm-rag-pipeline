.PHONY: install dev test run docker-up docker-build lint

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest tests/ -v

run:
	uvicorn src.app.main:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker compose build

docker-up:
	docker compose up -d

lint:
	ruff check src/ tests/
