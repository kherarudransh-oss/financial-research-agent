"""Market data retrieval via yfinance."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


@dataclass
class MarketSnapshot:
    ticker: str
    company_name: str
    sector: str
    industry: str
    market_cap: float
    currency: str

    # Price metrics
    current_price: float
    price_52w_high: float
    price_52w_low: float
    return_1m: float
    return_3m: float
    return_6m: float
    return_1y: float
    avg_volume_30d: float
    volatility_30d: float

    # Fundamental ratios
    pe_trailing: float | None
    pe_forward: float | None
    pb_ratio: float | None
    ev_ebitda: float | None
    debt_to_equity: float | None
    roe: float | None
    revenue_growth: float | None
    profit_margin: float | None
    dividend_yield: float | None

    def to_context_string(self) -> str:
        lines = [
            f"=== Market Data: {self.ticker} ({self.company_name}) ===",
            f"Sector: {self.sector} | Industry: {self.industry}",
            f"Market Cap: ${self.market_cap / 1e9:.1f}B ({self.currency})",
            "",
            "--- Price Performance ---",
            f"Current Price: ${self.current_price:.2f}",
            f"52-Week Range: ${self.price_52w_low:.2f} to ${self.price_52w_high:.2f}",
            f"Returns: 1M={self.return_1m:+.1%}, 3M={self.return_3m:+.1%}, "
            f"6M={self.return_6m:+.1%}, 1Y={self.return_1y:+.1%}",
            f"30-Day Volatility (annualised): {self.volatility_30d:.1%}",
            f"Avg Volume (30D): {self.avg_volume_30d:,.0f}",
            "",
            "--- Fundamentals ---",
            f"P/E (TTM): {self._fmt(self.pe_trailing)}",
            f"P/E (Fwd): {self._fmt(self.pe_forward)}",
            f"P/B: {self._fmt(self.pb_ratio)}",
            f"EV/EBITDA: {self._fmt(self.ev_ebitda)}",
            f"Debt/Equity: {self._fmt(self.debt_to_equity)}",
            f"ROE: {self._fmt_pct(self.roe)}",
            f"Revenue Growth (YoY): {self._fmt_pct(self.revenue_growth)}",
            f"Profit Margin: {self._fmt_pct(self.profit_margin)}",
            f"Dividend Yield: {self._fmt_pct(self.dividend_yield)}",
        ]
        return "\n".join(lines)

    @staticmethod
    def _fmt(val: float | None) -> str:
        return f"{val:.2f}" if val is not None else "N/A"

    @staticmethod
    def _fmt_pct(val: float | None) -> str:
        return f"{val:.1%}" if val is not None else "N/A"


class MarketDataClient:

    def get_snapshot(self, ticker: str) -> MarketSnapshot:
        tk = yf.Ticker(ticker)
        info = tk.info or {}

        end = datetime.now()
        start = end - timedelta(days=400)  # ~13 months for 1Y return
        hist = tk.history(start=start, end=end, auto_adjust=True)

        if hist.empty:
            raise ValueError(f"No price history available for {ticker}")

        current_price = float(hist["Close"].iloc[-1])
        returns = self._compute_returns(hist)
        vol_30d = self._compute_volatility(hist, window=30)
        avg_vol = float(hist["Volume"].tail(30).mean()) if "Volume" in hist else 0.0

        return MarketSnapshot(
            ticker=ticker.upper(),
            company_name=info.get("longName", info.get("shortName", ticker)),
            sector=info.get("sector", "Unknown"),
            industry=info.get("industry", "Unknown"),
            market_cap=float(info.get("marketCap", 0)),
            currency=info.get("currency", "USD"),
            current_price=current_price,
            price_52w_high=float(info.get("fiftyTwoWeekHigh", current_price)),
            price_52w_low=float(info.get("fiftyTwoWeekLow", current_price)),
            return_1m=returns.get("1m", 0.0),
            return_3m=returns.get("3m", 0.0),
            return_6m=returns.get("6m", 0.0),
            return_1y=returns.get("1y", 0.0),
            avg_volume_30d=avg_vol,
            volatility_30d=vol_30d,
            pe_trailing=self._safe_float(info, "trailingPE"),
            pe_forward=self._safe_float(info, "forwardPE"),
            pb_ratio=self._safe_float(info, "priceToBook"),
            ev_ebitda=self._safe_float(info, "enterpriseToEbitda"),
            debt_to_equity=self._safe_float(info, "debtToEquity"),
            roe=self._safe_float(info, "returnOnEquity"),
            revenue_growth=self._safe_float(info, "revenueGrowth"),
            profit_margin=self._safe_float(info, "profitMargins"),
            dividend_yield=self._safe_float(info, "dividendYield"),
        )

    @staticmethod
    def _compute_returns(hist: pd.DataFrame) -> dict[str, float]:
        close = hist["Close"]
        current = float(close.iloc[-1])
        results: dict[str, float] = {}
        for label, days in [("1m", 21), ("3m", 63), ("6m", 126), ("1y", 252)]:
            if len(close) > days:
                past = float(close.iloc[-(days + 1)])
                results[label] = (current / past) - 1.0
            else:
                results[label] = 0.0
        return results

    @staticmethod
    def _compute_volatility(hist: pd.DataFrame, window: int = 30) -> float:
        log_ret = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
        if len(log_ret) < window:
            return 0.0
        return float(log_ret.tail(window).std() * np.sqrt(252))

    @staticmethod
    def _safe_float(info: dict, key: str) -> float | None:
        val = info.get(key)
        if val is None or isinstance(val, str):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None
