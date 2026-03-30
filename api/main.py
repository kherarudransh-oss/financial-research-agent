"""FastAPI application for the research agent."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fin_research_agent.agent.orchestrator import AgentOrchestrator
from fin_research_agent.config import get_config
from fin_research_agent.data.edgar import EdgarClient
from fin_research_agent.data.processing import DocumentProcessor
from fin_research_agent.retrieval.vectorstore import VectorStore

logger = logging.getLogger(__name__)

_agent: AgentOrchestrator | None = None
_vector_store: VectorStore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent, _vector_store
    config = get_config()
    _agent = AgentOrchestrator(config)
    _vector_store = VectorStore(config=config.retriever)
    logger.info("API started")
    yield
    logger.info("API shutting down")


app = FastAPI(
    title="Financial Research Agent",
    description="Equity research with RAG over SEC filings",
    version="0.1.0",
    lifespan=lifespan,
)




class IngestRequest(BaseModel):
    ticker: str = Field(..., description="Stock ticker symbol", examples=["AAPL"])
    filing_types: list[str] = Field(
        default=["10-K", "10-Q"],
        description="Filing types to ingest",
    )
    max_filings: int = Field(default=10, ge=1, le=50)


class IngestResponse(BaseModel):
    ticker: str
    filings_downloaded: int
    chunks_indexed: int
    sections_found: list[str]


class ResearchRequest(BaseModel):
    query: str = Field(
        ...,
        description="Research question or analysis request",
        examples=["Analyze AAPL risk factors and recent performance"],
    )
    ticker: str | None = Field(
        default=None,
        description="Optional ticker hint (LLM will infer if not provided)",
    )


class ResearchResponse(BaseModel):
    memo: str
    tool_calls: int
    elapsed_seconds: float


class HealthResponse(BaseModel):
    status: str
    vector_store_docs: int




@app.post("/ingest", response_model=IngestResponse)
async def ingest_filings(req: IngestRequest) -> IngestResponse:
    config = get_config()
    try:
        with EdgarClient(config=config.edgar) as client:
            filings = client.get_recent_filings(
                ticker=req.ticker,
                filing_types=req.filing_types,
                max_filings=req.max_filings,
            )

            # Download full text
            for filing in filings:
                client.download_filing(filing)

        # Chunk and index
        processor = DocumentProcessor(config=config.retriever)
        chunks = processor.process_filings(filings)

        assert _vector_store is not None
        _vector_store.upsert_chunks(chunks)

        all_sections = set()
        for filing in filings:
            all_sections.update(filing.sections.keys())

        return IngestResponse(
            ticker=req.ticker.upper(),
            filings_downloaded=len(filings),
            chunks_indexed=len(chunks),
            sections_found=sorted(all_sections),
        )

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        logger.error("Ingestion failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}") from e


@app.post("/research", response_model=ResearchResponse)
async def run_research(req: ResearchRequest) -> ResearchResponse:
    assert _agent is not None
    try:
        # Use the streaming interface to track progress
        tool_count = 0
        final_text = ""
        elapsed = 0.0

        for event_type, data in _agent.run_streaming(req.query, req.ticker):
            if event_type == "tool_call":
                tool_count += 1
            elif event_type == "done":
                final_text = data["final_text"]
                elapsed = data["elapsed"]

        return ResearchResponse(
            memo=final_text,
            tool_calls=tool_count,
            elapsed_seconds=round(elapsed, 1),
        )

    except Exception as e:
        logger.error("Research failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Research failed: {e}") from e


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    assert _vector_store is not None
    stats = _vector_store.get_collection_stats()
    return HealthResponse(
        status="healthy",
        vector_store_docs=stats["document_count"],
    )


@app.get("/stats")
async def get_stats() -> dict:
    assert _vector_store is not None
    return _vector_store.get_collection_stats()
