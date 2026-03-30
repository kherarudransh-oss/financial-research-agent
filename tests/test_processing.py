"""Tests for document processing."""

from __future__ import annotations

import pytest

from fin_research_agent.config import RetrieverConfig
from fin_research_agent.data.edgar import Filing
from fin_research_agent.data.processing import Chunk, DocumentProcessor


@pytest.fixture
def processor() -> DocumentProcessor:
    config = RetrieverConfig(chunk_size=200, chunk_overlap=30)
    return DocumentProcessor(config=config)


@pytest.fixture
def sample_filing() -> Filing:
    return Filing(
        accession_number="0001234567-24-000001",
        filing_type="10-K",
        filed_date="2024-02-15",
        company_name="Apple Inc.",
        cik="0001234567",
        document_url="https://example.com/filing.htm",
        sections={
            "business": "AAPL sells iPhones, Macs, and services. Revenue was $383B in FY2023. "
            "The company operates globally across consumer electronics, "
            "software, and digital services segments.",
            "risk_factors": "Competition from Samsung and Google in smartphones. "
            "Supply chain concentration in China and Taiwan. "
            "Regulatory changes in the EU could increase compliance costs.",
        },
        raw_text="",
    )


class TestDocumentProcessor:


    def test_process_filing_returns_chunks(
        self, processor: DocumentProcessor, sample_filing: Filing
    ) -> None:
        chunks = processor.process_filing(sample_filing)
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunks_have_metadata(
        self, processor: DocumentProcessor, sample_filing: Filing
    ) -> None:
        chunks = processor.process_filing(sample_filing)
        for chunk in chunks:
            assert chunk.metadata["filing_type"] == "10-K"
            assert chunk.metadata["filed_date"] == "2024-02-15"
            assert chunk.metadata["cik"] == "0001234567"
            assert chunk.metadata["section"] in ("business", "risk_factors")

    def test_chunk_ids_are_unique(
        self, processor: DocumentProcessor, sample_filing: Filing
    ) -> None:
        chunks = processor.process_filing(sample_filing)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    def test_chunk_ids_are_deterministic(
        self, processor: DocumentProcessor, sample_filing: Filing
    ) -> None:
        chunks_1 = processor.process_filing(sample_filing)
        chunks_2 = processor.process_filing(sample_filing)
        assert [c.chunk_id for c in chunks_1] == [c.chunk_id for c in chunks_2]

    def test_short_sections_are_skipped(self, processor: DocumentProcessor) -> None:
        filing = Filing(
            accession_number="0001234567-24-000002",
            filing_type="10-K",
            filed_date="2024-01-01",
            company_name="SmallCo",
            cik="0009999999",
            document_url="https://example.com/filing2.htm",
            sections={"business": "Short.", "risk_factors": ""},
            raw_text="",
        )
        chunks = processor.process_filing(filing)
        # "Short." is under 50 chars, should be skipped
        assert len(chunks) == 0

    def test_large_text_is_split(self, processor: DocumentProcessor) -> None:
        long_text = "This is a sentence about financial risk factors. " * 100
        filing = Filing(
            accession_number="0001234567-24-000003",
            filing_type="10-K",
            filed_date="2024-03-01",
            company_name="BigCo",
            cik="0008888888",
            document_url="https://example.com/filing3.htm",
            sections={"risk_factors": long_text},
            raw_text="",
        )
        chunks = processor.process_filing(filing)
        assert len(chunks) > 1
        # Each chunk should respect the size limit (with some tolerance for overlap)
        for chunk in chunks:
            assert len(chunk.text) <= processor.chunk_size * 1.5

    def test_token_estimate(self) -> None:
        chunk = Chunk(
            chunk_id="test",
            text="This is a test sentence with about forty characters.",
        )
        # ~4 chars per token
        assert 8 <= chunk.token_estimate <= 15


class TestCleanText:


    def test_removes_table_of_contents(self, processor: DocumentProcessor) -> None:
        text = "Some text\nTable of Contents\nMore text"
        cleaned = processor._clean_text(text)
        assert "Table of Contents" not in cleaned
        assert "table of contents" not in cleaned.lower()

    def test_collapses_whitespace(self, processor: DocumentProcessor) -> None:
        text = "Hello     world\n\n\n\n\nNew paragraph"
        cleaned = processor._clean_text(text)
        assert "     " not in cleaned
        assert "\n\n\n" not in cleaned

    def test_removes_page_numbers(self, processor: DocumentProcessor) -> None:
        text = "End of page\n 42 \nStart of next"
        cleaned = processor._clean_text(text)
        assert "\n 42 \n" not in cleaned
