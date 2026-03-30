"""Application configuration loaded from environment variables and YAML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class LLMConfig(BaseSettings):
    """LLM provider settings."""

    provider: Literal["openai", "anthropic"] = "openai"
    model: str = "gpt-4o"
    temperature: float = 0.1
    max_tokens: int = 4096
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")


class EmbeddingConfig(BaseSettings):
    """Embedding model settings."""

    model_name: str = "BAAI/bge-small-en-v1.5"
    device: str = "cpu"
    batch_size: int = 64
    max_seq_length: int = 512


class EdgarConfig(BaseSettings):
    """SEC EDGAR API settings."""

    user_agent: str = "Rudransh Khera kherarudransh@gmail.com"
    base_url: str = "https://efts.sec.gov/LATEST"
    filing_types: list[str] = ["10-K", "10-Q", "8-K"]
    max_filings: int = 20
    rate_limit_sleep: float = 0.12  # EDGAR rate limit: 10 req/s


class RetrieverConfig(BaseSettings):
    """RAG retrieval settings."""

    collection_name: str = "sec_filings"
    persist_dir: str = str(_PROJECT_ROOT / "data" / "chromadb")
    chunk_size: int = 1024
    chunk_overlap: int = 128
    top_k: int = 8
    similarity_threshold: float = 0.35


class SentimentConfig(BaseSettings):
    """FinBERT sentiment analysis settings."""

    model_name: str = "ProsusAI/finbert"
    device: str = "cpu"
    batch_size: int = 32
    max_length: int = 512


class AppConfig(BaseSettings):
    """Top-level application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    edgar: EdgarConfig = EdgarConfig()
    retriever: RetrieverConfig = RetrieverConfig()
    sentiment: SentimentConfig = SentimentConfig()
    log_level: str = "INFO"
    data_dir: Path = _PROJECT_ROOT / "data"

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> AppConfig:
        """Load config from a YAML file, with env vars overriding."""
        if path is None:
            path = _PROJECT_ROOT / "configs" / "default.yaml"
        path = Path(path)
        if path.exists():
            with open(path) as f:
                overrides = yaml.safe_load(f) or {}
        else:
            overrides = {}
        return cls(**overrides)


def get_config() -> AppConfig:
    """Load app configuration."""
    yaml_path = os.environ.get("FRA_CONFIG", None)
    return AppConfig.from_yaml(yaml_path)
