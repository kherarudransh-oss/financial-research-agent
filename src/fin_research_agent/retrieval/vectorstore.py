"""ChromaDB vector store for SEC filing chunks."""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from fin_research_agent.config import RetrieverConfig
from fin_research_agent.data.processing import Chunk
from fin_research_agent.retrieval.embeddings import EmbeddingEngine

logger = logging.getLogger(__name__)


class VectorStore:

    def __init__(
        self,
        config: RetrieverConfig | None = None,
        embedding_engine: EmbeddingEngine | None = None,
    ) -> None:
        self.config = config or RetrieverConfig()
        self.embedder = embedding_engine or EmbeddingEngine()

        persist_path = Path(self.config.persist_dir)
        persist_path.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=str(persist_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "Vector store: collection '%s' , %d documents",
            self.config.collection_name,
            self._collection.count(),
        )

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [c.metadata for c in chunks]

        embeddings = self.embedder.embed_texts(texts)

        batch_size = 500
        for i in range(0, len(chunks), batch_size):
            end = min(i + batch_size, len(chunks))
            self._collection.upsert(
                ids=ids[i:end],
                embeddings=embeddings[i:end],
                documents=texts[i:end],
                metadatas=metadatas[i:end],
            )

        logger.info("Upserted %d chunks into vector store", len(chunks))
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, str] | None = None,
    ) -> list[dict]:
        """Semantic search over the collection.

        Args:
            query: Natural language query string.
            top_k: Number of results to return.
            filters: ChromaDB where-clause dict for metadata filtering.
                     Example: {"filing_type": "10-K", "section": "risk_factors"}

        Returns:
            List of dicts with keys: chunk_id, text, metadata, distance.
        """
        top_k = top_k or self.config.top_k
        query_embedding = self.embedder.embed_query(query)

        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if filters:
            kwargs["where"] = filters

        results = self._collection.query(**kwargs)

        hits: list[dict] = []
        if not results["ids"] or not results["ids"][0]:
            return hits

        for idx in range(len(results["ids"][0])):
            distance = results["distances"][0][idx]
            similarity = 1.0 - (distance / 2.0)
            if similarity < self.config.similarity_threshold:
                continue

            hits.append({
                "chunk_id": results["ids"][0][idx],
                "text": results["documents"][0][idx],
                "metadata": results["metadatas"][0][idx],
                "distance": distance,
                "similarity": similarity,
            })

        logger.info(
            "Query returned %d results (threshold=%.2f)",
            len(hits),
            self.config.similarity_threshold,
        )
        return hits

    def get_collection_stats(self) -> dict:
        count = self._collection.count()
        return {
            "collection_name": self.config.collection_name,
            "document_count": count,
            "persist_dir": self.config.persist_dir,
        }
