"""RAG retriever for filing passages."""

from __future__ import annotations

import logging

from fin_research_agent.config import RetrieverConfig
from fin_research_agent.retrieval.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class FilingRetriever:

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        config: RetrieverConfig | None = None,
    ) -> None:
        self.config = config or RetrieverConfig()
        self.store = vector_store or VectorStore(config=self.config)

    def retrieve(
        self,
        query: str,
        ticker: str | None = None,
        filing_type: str | None = None,
        section: str | None = None,
        top_k: int | None = None,
    ) -> str:
        """Retrieve relevant passages and format them as LLM context.

        Returns a formatted string ready to inject into the agent's
        tool response, with source attribution per passage.
        """
        filters = self._build_filters(ticker, filing_type, section)
        hits = self.store.search(query=query, top_k=top_k, filters=filters)

        if not hits:
            return f"No relevant filing passages found for query: '{query}'"

        passages: list[str] = []
        for i, hit in enumerate(hits, 1):
            meta = hit["metadata"]
            header = (
                f"[Source {i}: {meta.get('filing_type', '?')} "
                f"filed {meta.get('filed_date', '?')}, "
                f"section: {meta.get('section', 'unknown')}, "
                f"similarity: {hit['similarity']:.2f}]"
            )
            passages.append(f"{header}\n{hit['text']}")

        return "\n\n---\n\n".join(passages)

    def retrieve_by_section(
        self,
        ticker: str,
        sections: list[str],
        top_k_per_section: int = 3,
    ) -> dict[str, str]:
        """Retrieve top passages for each section type.

        Useful for structured memo generation where each section
        (risk factors, MDA, business description) needs separate context.
        """
        results: dict[str, str] = {}
        for section in sections:
            query = f"{ticker} {section.replace('_', ' ')}"
            context = self.retrieve(
                query=query,
                ticker=ticker,
                section=section,
                top_k=top_k_per_section,
            )
            results[section] = context
        return results

    @staticmethod
    def _build_filters(
        ticker: str | None,
        filing_type: str | None,
        section: str | None,
    ) -> dict | None:
        conditions: list[dict] = []
        if filing_type:
            conditions.append({"filing_type": filing_type})
        if section:
            conditions.append({"section": section})
        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}
