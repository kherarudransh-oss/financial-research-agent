.PHONY: install test lint format serve ui ingest clean

install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v --cov=src/fin_research_agent --cov-report=term-missing

lint:
	ruff check src/ tests/ scripts/ api/ app/
	mypy src/

format:
	ruff format src/ tests/ scripts/ api/ app/

serve:
	uvicorn api.main:app --reload --port 8000

ui:
	streamlit run app/streamlit_app.py

ingest:
	python -m scripts.ingest_filings --ticker $(TICKER) --types 10-K 10-Q --max 10

query:
	python -m scripts.run_agent --query "$(QUERY)" --ticker $(TICKER)

docker-build:
	docker build -t fin-research-agent .

docker-run:
	docker run -p 8000:8000 --env-file .env fin-research-agent

clean:
	rm -rf data/chromadb/*
	rm -rf .pytest_cache __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
