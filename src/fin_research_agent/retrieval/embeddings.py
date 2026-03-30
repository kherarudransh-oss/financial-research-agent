"""Embedding generation using sentence-transformers."""

from __future__ import annotations

import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from fin_research_agent.config import EmbeddingConfig

logger = logging.getLogger(__name__)

_model_cache: dict[str, SentenceTransformer] = {}


class EmbeddingEngine:

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig()
        self.model = self._load_model()
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(
            "Loaded embedding model %s (dim=%d, device=%s)",
            self.config.model_name,
            self.dimension,
            self.config.device,
        )

    def _load_model(self) -> SentenceTransformer:
        name = self.config.model_name
        if name not in _model_cache:
            _model_cache[name] = SentenceTransformer(
                name,
                device=self.config.device,
            )
            _model_cache[name].max_seq_length = self.config.max_seq_length
        return _model_cache[name]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings: np.ndarray = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]
