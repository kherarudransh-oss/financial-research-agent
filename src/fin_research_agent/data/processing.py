"""Document chunking for the RAG pipeline."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field

from fin_research_agent.config import RetrieverConfig
from fin_research_agent.data.edgar import Filing

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        return len(self.text) // 4


class DocumentProcessor:

    SECTION_SEPARATORS = ["\n\n", "\n", ". ", " "]

    def __init__(self, config: RetrieverConfig | None = None) -> None:
        self.config = config or RetrieverConfig()
        self.chunk_size = self.config.chunk_size
        self.chunk_overlap = self.config.chunk_overlap

    def process_filing(self, filing: Filing) -> list[Chunk]:
        """Split a filing into chunks, preserving section metadata."""
        chunks: list[Chunk] = []

        if not filing.sections:
            filing.sections = {"full_text": filing.raw_text}

        for section_name, section_text in filing.sections.items():
            cleaned = self._clean_text(section_text)
            if len(cleaned) < 50:
                continue

            section_chunks = self._recursive_split(cleaned)
            for i, text in enumerate(section_chunks):
                chunk_id = self._make_id(filing.accession_number, section_name, i)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        text=text,
                        metadata={
                            "ticker": filing.company_name,
                            "cik": filing.cik,
                            "filing_type": filing.filing_type,
                            "filed_date": filing.filed_date,
                            "section": section_name,
                            "accession": filing.accession_number,
                            "chunk_index": str(i),
                        },
                    )
                )

        logger.info(
            "Processed %s (%s): %d chunks",
            filing.filing_type,
            filing.filed_date,
            len(chunks),
        )
        return chunks

    def process_filings(self, filings: list[Filing]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for filing in filings:
            all_chunks.extend(self.process_filing(filing))
        return all_chunks

    def _recursive_split(self, text: str) -> list[str]:
        return self._split_with_separators(text, self.SECTION_SEPARATORS)

    def _split_with_separators(
        self, text: str, separators: list[str]
    ) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        if not separators:
            return self._hard_split(text)

        sep = separators[0]
        remaining_seps = separators[1:]
        pieces = text.split(sep)

        chunks: list[str] = []
        current = ""

        for piece in pieces:
            candidate = current + sep + piece if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                if len(piece) > self.chunk_size:
                    chunks.extend(
                        self._split_with_separators(piece, remaining_seps)
                    )
                    current = ""
                else:
                    current = piece

        if current.strip():
            chunks.append(current.strip())

        return self._add_overlap(chunks)

    def _hard_split(self, text: str) -> list[str]:
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i : i + self.chunk_size].strip()
            if chunk:
                chunks.append(chunk)
        return chunks

    def _add_overlap(self, chunks: list[str]) -> list[str]:
        if len(chunks) <= 1 or self.chunk_overlap <= 0:
            return chunks

        result = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            overlap_text = prev[-self.chunk_overlap :]
            space_idx = overlap_text.find(" ")
            if space_idx > 0:
                overlap_text = overlap_text[space_idx + 1 :]
            result.append(overlap_text + " " + chunks[i])
        return result

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalize whitespace and strip boilerplate."""
        text = re.sub(r"(?i)table\s+of\s+contents", "", text)
        text = re.sub(r"\n\s*\d+\s*\n", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _make_id(accession: str, section: str, index: int) -> str:
        raw = f"{accession}:{section}:{index}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
