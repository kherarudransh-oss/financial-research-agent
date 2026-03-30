"""FinBERT sentiment analysis for SEC filing text."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fin_research_agent.config import SentimentConfig

logger = logging.getLogger(__name__)

_model_cache: dict[str, tuple] = {}

LABEL_MAP = {0: "positive", 1: "negative", 2: "neutral"}


@dataclass
class SentimentScore:
    text_preview: str  # first 100 chars
    label: str  # positive, negative, neutral
    positive: float
    negative: float
    neutral: float
    confidence: float  # max probability

    @property
    def polarity(self) -> float:
        return self.positive - self.negative


@dataclass
class SectionSentiment:
    section_name: str
    num_passages: int
    avg_polarity: float
    avg_positive: float
    avg_negative: float
    avg_neutral: float
    label_distribution: dict[str, int]

    def to_context_string(self) -> str:
        dominant = max(self.label_distribution, key=self.label_distribution.get)  # type: ignore[arg-type]
        return (
            f"Section '{self.section_name}': "
            f"avg polarity={self.avg_polarity:+.3f}, "
            f"dominant tone={dominant} "
            f"(pos={self.avg_positive:.2f}, neg={self.avg_negative:.2f}, "
            f"neut={self.avg_neutral:.2f}), "
            f"based on {self.num_passages} passages"
        )


class SentimentAnalyzer:

    def __init__(self, config: SentimentConfig | None = None) -> None:
        self.config = config or SentimentConfig()
        self.tokenizer, self.model = self._load_model()
        self.device = torch.device(self.config.device)
        self.model.to(self.device)
        self.model.eval()
        logger.info("FinBERT loaded on %s", self.config.device)

    def _load_model(self) -> tuple:
        name = self.config.model_name
        if name not in _model_cache:
            tokenizer = AutoTokenizer.from_pretrained(name)
            model = AutoModelForSequenceClassification.from_pretrained(name)
            _model_cache[name] = (tokenizer, model)
        return _model_cache[name]

    def score_text(self, text: str) -> SentimentScore:
        return self.score_batch([text])[0]

    def score_batch(self, texts: list[str]) -> list[SentimentScore]:
        if not texts:
            return []

        all_scores: list[SentimentScore] = []
        batch_size = self.config.batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

            for j, text in enumerate(batch):
                pos, neg, neut = float(probs[j][0]), float(probs[j][1]), float(probs[j][2])
                label_idx = int(np.argmax(probs[j]))
                all_scores.append(
                    SentimentScore(
                        text_preview=text[:100],
                        label=LABEL_MAP[label_idx],
                        positive=pos,
                        negative=neg,
                        neutral=neut,
                        confidence=float(probs[j].max()),
                    )
                )

        return all_scores

    def analyze_sections(
        self, sections: dict[str, str], chunk_size: int = 512
    ) -> list[SectionSentiment]:
        """Analyze sentiment per section, splitting long sections into chunks.

        Args:
            sections: Dict mapping section names to their full text.
            chunk_size: Max characters per passage for scoring.

        Returns:
            List of SectionSentiment with aggregated stats.
        """
        results: list[SectionSentiment] = []

        for name, text in sections.items():
            if len(text) < 20:
                continue

            passages = self._split_into_passages(text, chunk_size)
            scores = self.score_batch(passages)

            if not scores:
                continue

            label_dist: dict[str, int] = {"positive": 0, "negative": 0, "neutral": 0}
            for s in scores:
                label_dist[s.label] += 1

            results.append(
                SectionSentiment(
                    section_name=name,
                    num_passages=len(scores),
                    avg_polarity=float(np.mean([s.polarity for s in scores])),
                    avg_positive=float(np.mean([s.positive for s in scores])),
                    avg_negative=float(np.mean([s.negative for s in scores])),
                    avg_neutral=float(np.mean([s.neutral for s in scores])),
                    label_distribution=label_dist,
                )
            )

        return results

    def format_analysis(self, section_sentiments: list[SectionSentiment]) -> str:
        if not section_sentiments:
            return "No sentiment data available."

        lines = ["=== Sentiment Analysis by Section ==="]
        for ss in section_sentiments:
            lines.append(ss.to_context_string())

        # Overall summary
        avg_polarity = float(
            np.mean([ss.avg_polarity for ss in section_sentiments])
        )
        lines.append(f"\nOverall filing tone: polarity={avg_polarity:+.3f}")

        if avg_polarity > 0.1:
            lines.append("Interpretation: Management tone is notably positive.")
        elif avg_polarity < -0.1:
            lines.append("Interpretation: Management tone is notably cautious/negative.")
        else:
            lines.append("Interpretation: Management tone is balanced/neutral.")

        return "\n".join(lines)

    @staticmethod
    def _split_into_passages(text: str, max_chars: int = 512) -> list[str]:
        import re

        sentences = re.split(r"(?<=[.!?])\s+", text)
        passages: list[str] = []
        current = ""

        for sent in sentences:
            if len(current) + len(sent) + 1 <= max_chars:
                current = current + " " + sent if current else sent
            else:
                if current:
                    passages.append(current.strip())
                current = sent

        if current.strip():
            passages.append(current.strip())

        return passages
