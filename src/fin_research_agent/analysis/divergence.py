"""Cross-signal divergence detection between market data and filing sentiment."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from fin_research_agent.analysis.sentiment import SectionSentiment
from fin_research_agent.data.market import MarketSnapshot

logger = logging.getLogger(__name__)

class DivergenceType(str, Enum):
    BULLISH_DIVERGENCE = "bullish_divergence"
    BEARISH_DIVERGENCE = "bearish_divergence"
    RISK_ESCALATION = "risk_escalation"
    TONE_SHIFT = "tone_shift"
    NO_DIVERGENCE = "no_divergence"

class Severity(str, Enum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"

@dataclass
class DivergenceSignal:
    divergence_type: DivergenceType
    severity: Severity
    description: str
    quantitative_evidence: str
    qualitative_evidence: str
    interpretation: str

class DivergenceDetector:

    def __init__(
        self,
        return_threshold: float = 0.10,  # 10% move = significant
        polarity_threshold: float = 0.15,  # sentiment polarity cutoff
        risk_escalation_threshold: float = 0.20,  # polarity shift in risk section
    ) -> None:
        self.return_threshold = return_threshold
        self.polarity_threshold = polarity_threshold
        self.risk_threshold = risk_escalation_threshold

    def detect(
        self,
        market: MarketSnapshot,
        sentiment: list[SectionSentiment],
        prior_sentiment: list[SectionSentiment] | None = None,
    ) -> list[DivergenceSignal]:
        """Run all divergence checks and return detected signals.

        Args:
            market: Current market data snapshot.
            sentiment: Sentiment analysis of the most recent filing.
            prior_sentiment: Sentiment from the previous filing (if available).
        """
        signals: list[DivergenceSignal] = []

        # Build lookup by section name
        sent_by_section = {s.section_name: s for s in sentiment}
        prior_by_section = (
            {s.section_name: s for s in prior_sentiment}
            if prior_sentiment
            else {}
        )

        # Overall sentiment from MDA or full filing
        overall_polarity = self._get_overall_polarity(sentiment)

        # --- Check 1: Bullish divergence (market down, sentiment up) ---
        if market.return_3m < -self.return_threshold and overall_polarity > self.polarity_threshold:
            signals.append(
                DivergenceSignal(
                    divergence_type=DivergenceType.BULLISH_DIVERGENCE,
                    severity=self._severity_from_magnitude(
                        abs(market.return_3m), overall_polarity
                    ),
                    description=(
                        f"Stock has declined {market.return_3m:.1%} over 3 months, "
                        f"but management tone is positive (polarity={overall_polarity:+.3f})."
                    ),
                    quantitative_evidence=(
                        f"3M return: {market.return_3m:+.1%}, "
                        f"6M return: {market.return_6m:+.1%}, "
                        f"30D vol: {market.volatility_30d:.1%}"
                    ),
                    qualitative_evidence=(
                        f"Overall filing polarity: {overall_polarity:+.3f} (positive). "
                        f"MDA tone: {sent_by_section.get('mda', SectionSentiment('mda', 0, 0, 0, 0, 0, {})).avg_polarity:+.3f}"
                    ),
                    interpretation=(
                        "Management may be downplaying challenges, or the market has "
                        "overreacted to short-term headwinds. Review risk factors and "
                        "forward guidance for specificity."
                    ),
                )
            )

        # --- Check 2: Bearish divergence (market up, sentiment cautious) ---
        if market.return_3m > self.return_threshold and overall_polarity < -self.polarity_threshold:
            signals.append(
                DivergenceSignal(
                    divergence_type=DivergenceType.BEARISH_DIVERGENCE,
                    severity=self._severity_from_magnitude(
                        abs(market.return_3m), abs(overall_polarity)
                    ),
                    description=(
                        f"Stock has rallied {market.return_3m:+.1%} over 3 months, "
                        f"but management tone is cautious (polarity={overall_polarity:+.3f})."
                    ),
                    quantitative_evidence=(
                        f"3M return: {market.return_3m:+.1%}, "
                        f"P/E (fwd): {market.pe_forward or 'N/A'}"
                    ),
                    qualitative_evidence=(
                        f"Overall filing polarity: {overall_polarity:+.3f} (negative/cautious). "
                        f"This suggests management sees risks the market may not be pricing."
                    ),
                    interpretation=(
                        "Management's cautious tone despite strong price performance may "
                        "indicate upcoming margin compression, competitive threats, or "
                        "regulatory headwinds. Pay attention to forward-looking statements."
                    ),
                )
            )

        # --- Check 3: Risk escalation (risk section more negative than before) ---
        if "risk_factors" in sent_by_section and "risk_factors" in prior_by_section:
            current_risk = sent_by_section["risk_factors"].avg_polarity
            prior_risk = prior_by_section["risk_factors"].avg_polarity
            delta = current_risk - prior_risk

            if delta < -self.risk_threshold:
                signals.append(
                    DivergenceSignal(
                        divergence_type=DivergenceType.RISK_ESCALATION,
                        severity=Severity.HIGH if delta < -0.3 else Severity.MODERATE,
                        description=(
                            f"Risk factor language has become significantly more negative "
                            f"(polarity shift: {delta:+.3f})."
                        ),
                        quantitative_evidence=f"Risk section polarity: {prior_risk:+.3f} to {current_risk:+.3f}",
                        qualitative_evidence=(
                            f"The risk factors section shifted {delta:+.3f} in polarity, "
                            f"suggesting new or intensified risk disclosures."
                        ),
                        interpretation=(
                            "Companies typically add risk factor language in response to "
                            "material developments. Review the specific new or modified "
                            "risk factors for actionable intelligence."
                        ),
                    )
                )

        # --- Check 4: Tone shift in MDA ---
        if "mda" in sent_by_section and "mda" in prior_by_section:
            current_mda = sent_by_section["mda"].avg_polarity
            prior_mda = prior_by_section["mda"].avg_polarity
            delta = current_mda - prior_mda

            if abs(delta) > self.polarity_threshold:
                direction = "more positive" if delta > 0 else "more negative"
                signals.append(
                    DivergenceSignal(
                        divergence_type=DivergenceType.TONE_SHIFT,
                        severity=Severity.MODERATE,
                        description=(
                            f"MDA tone has shifted {direction} vs. prior filing "
                            f"(polarity delta: {delta:+.3f})."
                        ),
                        quantitative_evidence=f"MDA polarity: {prior_mda:+.3f} to {current_mda:+.3f}",
                        qualitative_evidence=f"Quarter-over-quarter MDA tone change: {delta:+.3f}",
                        interpretation=(
                            f"A {direction} shift in Management Discussion & Analysis "
                            f"may signal changing business conditions or strategic direction."
                        ),
                    )
                )

        if not signals:
            signals.append(
                DivergenceSignal(
                    divergence_type=DivergenceType.NO_DIVERGENCE,
                    severity=Severity.LOW,
                    description="No significant divergences detected between market data and filing sentiment.",
                    quantitative_evidence=f"3M return: {market.return_3m:+.1%}, polarity: {overall_polarity:+.3f}",
                    qualitative_evidence="Market performance and management tone are directionally aligned.",
                    interpretation="Quantitative and qualitative signals are consistent.",
                )
            )

        return signals

    def format_signals(self, signals: list[DivergenceSignal]) -> str:
        lines = ["=== Cross-Signal Divergence Analysis ==="]
        for i, sig in enumerate(signals, 1):
            lines.extend([
                f"\n[Signal {i}] {sig.divergence_type.value.upper()} (severity: {sig.severity.value})",
                f"  {sig.description}",
                f"  Quantitative: {sig.quantitative_evidence}",
                f"  Qualitative: {sig.qualitative_evidence}",
                f"  Interpretation: {sig.interpretation}",
            ])
        return "\n".join(lines)

    @staticmethod
    def _get_overall_polarity(sentiment: list[SectionSentiment]) -> float:
        """Get overall polarity, preferring MDA if available."""
        for s in sentiment:
            if s.section_name == "mda":
                return s.avg_polarity
        if sentiment:
            return sum(s.avg_polarity for s in sentiment) / len(sentiment)
        return 0.0

    @staticmethod
    def _severity_from_magnitude(return_mag: float, polarity_mag: float) -> Severity:
        combined = return_mag + polarity_mag
        if combined > 0.4:
            return Severity.HIGH
        if combined > 0.2:
            return Severity.MODERATE
        return Severity.LOW
