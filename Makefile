.PHONY: up down logs lint format test

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

test:
	uv run pytest
