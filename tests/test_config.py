"""Tests for configuration management."""

from __future__ import annotations

from fin_research_agent.config import AppConfig, LLMConfig, RetrieverConfig


class TestAppConfig:
    def test_default_values(self) -> None:
        config = AppConfig()
        assert config.llm.provider == "openai"
        assert config.retriever.chunk_size == 1024
        assert config.sentiment.model_name == "ProsusAI/finbert"

    def test_nested_config_override(self) -> None:
        config = AppConfig(
            llm=LLMConfig(model="gpt-4o-mini", temperature=0.5),
            retriever=RetrieverConfig(chunk_size=512),
        )
        assert config.llm.model == "gpt-4o-mini"
        assert config.llm.temperature == 0.5
        assert config.retriever.chunk_size == 512

    def test_from_yaml_missing_file(self) -> None:
        config = AppConfig.from_yaml("/nonexistent/path.yaml")
        assert config.llm.model == "gpt-4o"  # Falls back to defaults
