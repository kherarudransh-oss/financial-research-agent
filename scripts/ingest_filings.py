"""Ingest SEC filings into the vector store."""

from __future__ import annotations

import argparse
import logging
import sys

from rich.console import Console
from rich.table import Table

from fin_research_agent.config import get_config
from fin_research_agent.data.edgar import EdgarClient
from fin_research_agent.data.processing import DocumentProcessor
from fin_research_agent.retrieval.vectorstore import VectorStore

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest SEC filings into the vector store")
    parser.add_argument("--ticker", required=True, help="Stock ticker symbol")
    parser.add_argument("--types", nargs="+", default=["10-K", "10-Q"], help="Filing types")
    parser.add_argument("--max", type=int, default=10, help="Max filings to download")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    config = get_config()

    console.print(f"\n[bold]Ingesting filings for {args.ticker.upper()}[/bold]\n")

    # Step 1: Fetch filings
    with EdgarClient(config=config.edgar) as client:
        console.print("Resolving CIK...")
        filings = client.get_recent_filings(
            ticker=args.ticker,
            filing_types=args.types,
            max_filings=args.max,
        )
        console.print(f"Found [green]{len(filings)}[/green] filings\n")

        # Download each
        for i, filing in enumerate(filings, 1):
            console.print(f"  [{i}/{len(filings)}] Downloading {filing.filing_type} ({filing.filed_date})...")
            client.download_filing(filing)

    # Step 2: Chunk
    console.print("\nChunking documents...")
    processor = DocumentProcessor(config=config.retriever)
    chunks = processor.process_filings(filings)
    console.print(f"Created [green]{len(chunks)}[/green] chunks\n")

    # Step 3: Index
    console.print("Embedding and indexing...")
    store = VectorStore(config=config.retriever)
    store.upsert_chunks(chunks)

    # Summary table
    table = Table(title="Ingestion Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Ticker", args.ticker.upper())
    table.add_row("Filings Downloaded", str(len(filings)))
    table.add_row("Chunks Indexed", str(len(chunks)))
    table.add_row("Total Collection Size", str(store.get_collection_stats()["document_count"]))
    console.print(table)
    console.print("\n[green]Done![/green]\n")


if __name__ == "__main__":
    main()
