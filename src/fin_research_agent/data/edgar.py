"""SEC EDGAR filing downloader and parser."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

from fin_research_agent.config import EdgarConfig

logger = logging.getLogger(__name__)


@dataclass
class Filing:
    accession_number: str
    filing_type: str
    filed_date: str
    company_name: str
    cik: str
    document_url: str
    sections: dict[str, str] = field(default_factory=dict)
    raw_text: str = ""


class EdgarClient:
    """Client for retrieving SEC filings via the EDGAR submissions API."""

    ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

    def __init__(self, config: EdgarConfig | None = None) -> None:
        self.config = config or EdgarConfig()
        self._headers = {"User-Agent": self.config.user_agent}
        self._client = httpx.Client(headers=self._headers, timeout=30.0, follow_redirects=True)

    def resolve_cik(self, ticker: str) -> str:
        """Resolve a stock ticker to a zero-padded 10-digit CIK."""
        url = "https://www.sec.gov/cgi-bin/browse-edgar"
        params = {
            "action": "getcompany",
            "company": ticker,
            "type": "",
            "dateb": "",
            "owner": "include",
            "count": 1,
            "search_text": "",
            "output": "atom",
        }
        resp = self._get(url, params=params)
        soup = BeautifulSoup(resp.text, "lxml-xml")
        cik_tag = soup.find("cik")
        if cik_tag is None:
            return self._resolve_cik_from_tickers(ticker)
        return str(cik_tag.text).zfill(10)

    def _resolve_cik_from_tickers(self, ticker: str) -> str:
        url = "https://www.sec.gov/files/company_tickers.json"
        resp = self._get(url)
        data: dict[str, Any] = resp.json()
        ticker_upper = ticker.upper()
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker_upper:
                return str(entry["cik_str"]).zfill(10)
        raise ValueError(f"Could not resolve CIK for ticker: {ticker}")

    def get_recent_filings(
        self,
        ticker: str,
        filing_types: list[str] | None = None,
        max_filings: int | None = None,
    ) -> list[Filing]:
        cik = self.resolve_cik(ticker)
        filing_types = filing_types or self.config.filing_types
        max_filings = max_filings or self.config.max_filings

        url = self.SUBMISSIONS_URL.format(cik=cik)
        resp = self._get(url)
        data = resp.json()

        company_name = data.get("name", ticker)
        recent = data.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])

        filings: list[Filing] = []
        for form, date, accession, doc in zip(forms, dates, accessions, primary_docs):
            if form not in filing_types:
                continue
            accession_clean = accession.replace("-", "")
            doc_url = (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{cik}/{accession_clean}/{doc}"
            )
            filings.append(
                Filing(
                    accession_number=accession,
                    filing_type=form,
                    filed_date=date,
                    company_name=company_name,
                    cik=cik,
                    document_url=doc_url,
                )
            )
            if len(filings) >= max_filings:
                break

        logger.info("Found %d filings for %s (CIK %s)", len(filings), ticker, cik)
        return filings

    def download_filing(self, filing: Filing) -> Filing:
        resp = self._get(filing.document_url)
        content_type = resp.headers.get("content-type", "")

        if "html" in content_type or filing.document_url.endswith(".htm"):
            filing.raw_text = self._parse_html_filing(resp.text)
            filing.sections = self._extract_sections(filing.raw_text, filing.filing_type)
        else:
            filing.raw_text = resp.text
            filing.sections = {"full_text": filing.raw_text}

        logger.info(
            "Downloaded %s (%s), %d chars",
            filing.filing_type, filing.filed_date, len(filing.raw_text),
        )
        return filing

    @staticmethod
    def _parse_html_filing(html: str) -> str:
        """Strip HTML tags and normalize whitespace."""
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "ix:nonfraction", "ix:nonnumeric"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[^\S\n]+", " ", text)
        return text.strip()

    @staticmethod
    def _extract_sections(text: str, filing_type: str) -> dict[str, str]:
        """Split 10-K/10-Q filings at standard Item headers."""
        if filing_type not in ("10-K", "10-Q"):
            return {"full_text": text}

        section_patterns: dict[str, str] = {
            "business": r"(?:ITEM\s*1[\.\s]*[-–—]?\s*BUSINESS)",
            "risk_factors": r"(?:ITEM\s*1A[\.\s]*[-–—]?\s*RISK\s*FACTORS)",
            "mda": r"(?:ITEM\s*(?:2|7)[\.\s]*[-–—]?\s*MANAGEMENT['']?S?\s*DISCUSSION)",
            "financial_statements": r"(?:ITEM\s*(?:3|8)[\.\s]*[-–—]?\s*FINANCIAL\s*STATEMENTS)",
        }

        sections: dict[str, str] = {}
        for name, pattern in section_patterns.items():
            matches = list(re.finditer(pattern, text, re.IGNORECASE))
            if matches:
                start = matches[0].start()
                remaining_patterns = [
                    p for n, p in section_patterns.items() if n != name
                ]
                next_starts = []
                for rp in remaining_patterns:
                    for m in re.finditer(rp, text[start + 100 :], re.IGNORECASE):
                        next_starts.append(start + 100 + m.start())
                end = min(next_starts) if next_starts else start + 50_000
                sections[name] = text[start:end].strip()

        if not sections:
            sections["full_text"] = text

        return sections

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _get(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        time.sleep(self.config.rate_limit_sleep)
        resp = self._client.get(url, params=params)
        resp.raise_for_status()
        return resp

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
