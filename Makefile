.PHONY: install test test-all run lint samples

install:
	pip install -e ".[dev]"

test:
	pytest -q -m "not integration"

test-all:
	pytest -q

run:
	python -m talent_scout.cli

lint:
	ruff check .

samples:
	python -m talent_scout.cli --role "Data Analyst" --location "Bangalore" --out samples/clear_request
