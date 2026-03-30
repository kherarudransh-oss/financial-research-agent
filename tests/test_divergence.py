"""Tests for divergence detection."""

from __future__ import annotations

import pytest

from fin_research_agent.analysis.divergence import (
    DivergenceDetector,
    DivergenceType,
    Severity,
)
from fin_research_agent.analysis.sentiment import SectionSentiment
from fin_research_agent.data.market import MarketSnapshot


@pytest.fixture
def detector() -> DivergenceDetector:
    return DivergenceDetector(
        return_threshold=0.10,
        polarity_threshold=0.15,
        risk_escalation_threshold=0.20,
    )


def _make_market(return_3m: float = 0.0, **kwargs) -> MarketSnapshot:

    defaults = dict(
        ticker="TEST",
        company_name="Test Corp",
        sector="Technology",
        industry="Software",
        market_cap=1e11,
        currency="USD",
        current_price=150.0,
        price_52w_high=180.0,
        price_52w_low=100.0,
        return_1m=return_3m * 0.3,
        return_3m=return_3m,
        return_6m=return_3m * 1.5,
        return_1y=return_3m * 2.0,
        avg_volume_30d=5e6,
        volatility_30d=0.25,
        pe_trailing=25.0,
        pe_forward=22.0,
        pb_ratio=8.0,
        ev_ebitda=18.0,
        debt_to_equity=0.5,
        roe=0.20,
        revenue_growth=0.12,
        profit_margin=0.22,
        dividend_yield=0.006,
    )
    defaults.update(kwargs)
    return MarketSnapshot(**defaults)


def _make_section_sentiment(
    name: str, polarity: float
) -> SectionSentiment:

    pos = max(0, polarity)
    neg = max(0, -polarity)
    neut = 1.0 - pos - neg
    return SectionSentiment(
        section_name=name,
        num_passages=10,
        avg_polarity=polarity,
        avg_positive=pos,
        avg_negative=neg,
        avg_neutral=neut,
        label_distribution={
            "positive": int(pos * 10),
            "negative": int(neg * 10),
            "neutral": int(neut * 10),
        },
    )


class TestBullishDivergence:


    def test_detects_bullish_divergence(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=-0.20)
        sentiment = [_make_section_sentiment("mda", polarity=0.30)]
        signals = detector.detect(market, sentiment)
        types = [s.divergence_type for s in signals]
        assert DivergenceType.BULLISH_DIVERGENCE in types

    def test_no_bullish_when_aligned(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=-0.20)
        sentiment = [_make_section_sentiment("mda", polarity=-0.20)]
        signals = detector.detect(market, sentiment)
        types = [s.divergence_type for s in signals]
        assert DivergenceType.BULLISH_DIVERGENCE not in types

    def test_no_bullish_when_return_small(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=-0.03)
        sentiment = [_make_section_sentiment("mda", polarity=0.30)]
        signals = detector.detect(market, sentiment)
        types = [s.divergence_type for s in signals]
        assert DivergenceType.BULLISH_DIVERGENCE not in types


class TestBearishDivergence:


    def test_detects_bearish_divergence(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=0.25)
        sentiment = [_make_section_sentiment("mda", polarity=-0.25)]
        signals = detector.detect(market, sentiment)
        types = [s.divergence_type for s in signals]
        assert DivergenceType.BEARISH_DIVERGENCE in types

    def test_severity_scales_with_magnitude(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=0.40)
        sentiment = [_make_section_sentiment("mda", polarity=-0.35)]
        signals = detector.detect(market, sentiment)
        bearish = [s for s in signals if s.divergence_type == DivergenceType.BEARISH_DIVERGENCE]
        assert bearish[0].severity == Severity.HIGH


class TestRiskEscalation:


    def test_detects_risk_escalation(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=0.05)
        current = [_make_section_sentiment("risk_factors", polarity=-0.40)]
        prior = [_make_section_sentiment("risk_factors", polarity=-0.10)]
        signals = detector.detect(market, current, prior_sentiment=prior)
        types = [s.divergence_type for s in signals]
        assert DivergenceType.RISK_ESCALATION in types

    def test_no_escalation_when_stable(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=0.05)
        current = [_make_section_sentiment("risk_factors", polarity=-0.15)]
        prior = [_make_section_sentiment("risk_factors", polarity=-0.10)]
        signals = detector.detect(market, current, prior_sentiment=prior)
        types = [s.divergence_type for s in signals]
        assert DivergenceType.RISK_ESCALATION not in types


class TestToneShift:


    def test_detects_tone_shift(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=0.0)
        current = [_make_section_sentiment("mda", polarity=0.30)]
        prior = [_make_section_sentiment("mda", polarity=-0.05)]
        signals = detector.detect(market, current, prior_sentiment=prior)
        types = [s.divergence_type for s in signals]
        assert DivergenceType.TONE_SHIFT in types


class TestNoDivergence:


    def test_no_divergence_when_aligned(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=0.05)
        sentiment = [_make_section_sentiment("mda", polarity=0.05)]
        signals = detector.detect(market, sentiment)
        assert len(signals) == 1
        assert signals[0].divergence_type == DivergenceType.NO_DIVERGENCE


class TestFormatting:


    def test_format_signals_readable(self, detector: DivergenceDetector) -> None:
        market = _make_market(return_3m=-0.20)
        sentiment = [_make_section_sentiment("mda", polarity=0.30)]
        signals = detector.detect(market, sentiment)
        formatted = detector.format_signals(signals)
        assert "BULLISH_DIVERGENCE" in formatted
        assert "severity" in formatted
