# Financial Research Agent

An LLM-powered equity research system that combines RAG over SEC filings, FinBERT sentiment analysis, real-time market data, and a cross-signal divergence detector to produce structured research memos.

## What It Does

Given a stock ticker and a research question, the agent:

1. **Retrieves SEC filings** (10-K, 10-Q, 8-K) from EDGAR, chunks them, and indexes them in a ChromaDB vector store
2. **Fetches financial metrics** (price performance, valuation ratios, risk metrics) via Yahoo Finance
3. **Runs FinBERT sentiment analysis** on filing sections (business, risk factors, MD&A) with per-section granularity
4. **Detects cross-signal divergences** between quantitative market data and qualitative filing sentiment
5. **Generates a structured research memo** synthesizing all findings

The divergence detector flags four signal types:

| Signal | What it means |
|--------|--------------|
| Bullish divergence | Stock declining but management tone is positive |
| Bearish divergence | Stock rallying but management tone is cautious |
| Risk escalation | Risk factor language has intensified vs. prior filing |
| Tone shift | Significant change in MD&A sentiment quarter over quarter |

## Architecture

```
                     ┌──────────────┐
                     │  Streamlit   │
                     │  Interface   │
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │   FastAPI    │
                     │   Endpoint   │
                     └──────┬───────┘
                            │
               ┌────────────▼────────────┐
               │   Agent Orchestrator    │
               │   (custom tool-calling  │
               │         loop)           │
               └──┬───┬───┬───┬─────────┘
                  │   │   │   │
        ┌─────┘   │   │   └──────┐
        ▼         ▼   ▼          ▼
  ┌──────────┐ ┌─────────┐ ┌──────────┐ ┌───────────┐
  │   SEC    │ │Financial│ │Sentiment │ │   Memo    │
  │Retriever │ │ Metrics │ │  Engine  │ │  Writer   │
  │(RAG+VDB)│ │(yfinance)│ │(FinBERT) │ │(LLM gen) │
  └────┬─────┘ └─────────┘ └──────────┘ └───────────┘
       │
  ┌────▼─────┐
  │ ChromaDB │
  │  Vector  │
  │  Store   │
  └──────────┘
```

## Design Notes

The agent orchestrator implements the tool-calling loop directly against the OpenAI function-calling API, with each tool as a Python function with a JSON schema. The loop sends messages, checks for tool calls, executes them, appends results, and repeats until the LLM responds with text.

FinBERT scores are computed per filing section (business description, risk factors, MD&A) rather than on the filing as a whole. A company can have positive MD&A language while simultaneously escalating risk factor disclosures, and that contrast is itself a useful signal.

## Setup

**Prerequisites:** Python 3.10+, an OpenAI API key

```bash
git clone https://github.com/kherarudransh-oss/financial-research-agent.git
cd financial-research-agent
pip install -e ".[dev]"
cp .env.example .env
# Add your API key to .env
```

**Quickstart:**

```bash
# Ingest filings
make ingest TICKER=AAPL

# Run a research query
make query TICKER=AAPL QUERY="Analyze Apple's risk factors and management tone"

# Streamlit UI
make ui

# FastAPI server
make serve
```

## Usage

### CLI

```bash
python -m scripts.ingest_filings --ticker MSFT --types 10-K 10-Q --max 15

python -m scripts.run_agent \
  --query "How has Microsoft's risk disclosure changed since the Activision acquisition?" \
  --ticker MSFT \
  --output memo.md
```

### Python

```python
from fin_research_agent.agent.orchestrator import AgentOrchestrator
from fin_research_agent.config import get_config

agent = AgentOrchestrator(get_config())
memo = agent.run(
    "Analyze NVDA's risk profile given recent export control changes",
    ticker="NVDA"
)
print(memo)
```

### REST API

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "filing_types": ["10-K", "10-Q"], "max_filings": 10}'

curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "Analyze AAPL risk factors", "ticker": "AAPL"}'
```

## Testing

```bash
make test
make lint
make format
```

## Project Structure

```
financial-research-agent/
├── src/fin_research_agent/
│   ├── config.py
│   ├── agent/
│   │   ├── orchestrator.py
│   │   ├── tools.py
│   │   └── prompts.py
│   ├── data/
│   │   ├── edgar.py
│   │   ├── market.py
│   │   └── processing.py
│   ├── retrieval/
│   │   ├── embeddings.py
│   │   ├── vectorstore.py
│   │   └── retriever.py
│   └── analysis/
│       ├── sentiment.py
│       └── divergence.py
├── api/main.py
├── app/streamlit_app.py
├── scripts/
├── tests/
├── configs/default.yaml
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## Stack

| Component | Technology |
|-----------|-----------|
| Agent LLM | OpenAI GPT-4o |
| Embeddings | BGE-small-en-v1.5 |
| Vector Store | ChromaDB |
| Sentiment | ProsusAI/FinBERT |
| Market Data | yfinance |
| SEC Filings | EDGAR API |
| API | FastAPI |
| UI | Streamlit |
| Config | Pydantic-settings |

## Author

**Rudransh Khera**, UCLA Master of Quantitative Economics
- [GitHub](https://github.com/kherarudransh-oss)
- [LinkedIn](https://www.linkedin.com/in/rudransh-khera/)

## License

MIT
