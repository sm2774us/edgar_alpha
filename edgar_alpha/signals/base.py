"""Abstract base class and common types for signal extractors.

All signal extractors in ``edgar_alpha.signals`` implement ``BaseSignalExtractor``
and return ``SignalResult`` objects that feed into the backtesting engine.

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from edgar_alpha.data.edgar_client import FilingMetadata
from edgar_alpha.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SignalResult:
    """Container for a single filing's extracted signal score.

    Attributes:
        ticker: Equity ticker symbol.
        cik: SEC Central Index Key.
        filing_date: Date the filing was accepted by EDGAR.
        period_of_report: Fiscal period covered by the filing.
        form_type: SEC form type (e.g., "10-K", "10-Q").
        score: Continuous sentiment/signal score; positive = bullish.
        confidence: Extractor confidence in [0, 1]; 1.0 = highest.
        signal_name: Human-readable identifier for the extractor.
        raw_output: Unprocessed extractor output for auditability.
        metadata: Additional key-value pairs for downstream analysis.
    """

    ticker: str
    cik: str
    filing_date: str
    period_of_report: str
    form_type: str
    score: float
    confidence: float
    signal_name: str
    raw_output: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a flat dictionary for DataFrame construction.

        Returns:
            Dict with all ``SignalResult`` fields as key-value pairs.
        """
        return {
            "ticker": self.ticker,
            "cik": self.cik,
            "filing_date": pd.Timestamp(self.filing_date),
            "period_of_report": self.period_of_report,
            "form_type": self.form_type,
            "score": self.score,
            "confidence": self.confidence,
            "signal_name": self.signal_name,
            **self.metadata,
        }


class BaseSignalExtractor(ABC):
    """Abstract base for all EDGAR text-based signal extractors.

    Subclasses must implement ``extract_from_text`` and can optionally
    override ``extract`` to add pre/post-processing.

    Attributes:
        name: Human-readable extractor name used in ``SignalResult.signal_name``.
    """

    name: str = "base"

    @abstractmethod
    def extract_from_text(self, text: str, filing: FilingMetadata) -> SignalResult:
        """Extract a signal from raw filing text.

        Args:
            text: Preprocessed plain-text content of the filing section.
            filing: Metadata for the source filing.

        Returns:
            A ``SignalResult`` with a normalised score in [−1, +1].
        """
        ...

    def extract(self, filing: FilingMetadata, text: str) -> SignalResult:
        """Template method: log, delegate to ``extract_from_text``, validate.

        Args:
            filing: Filing metadata.
            text: Filing text to process.

        Returns:
            Validated ``SignalResult``.
        """
        logger.debug(
            "Extracting signal",
            extractor=self.name,
            ticker=filing.ticker,
            filing_date=filing.filing_date,
            text_len=len(text),
        )
        result = self.extract_from_text(text, filing)
        # Clamp score to [-1, +1] and confidence to [0, 1]
        result.score = max(-1.0, min(1.0, result.score))
        result.confidence = max(0.0, min(1.0, result.confidence))
        return result

    def batch_extract(
        self,
        filings_and_texts: list[tuple[FilingMetadata, str]],
    ) -> list[SignalResult]:
        """Process a list of (filing, text) pairs sequentially.

        Subclasses that support batching (e.g., LLM batch APIs) should
        override this method for efficiency.

        Args:
            filings_and_texts: List of (FilingMetadata, text) tuples.

        Returns:
            List of ``SignalResult`` objects in the same order.
        """
        results = []
        for filing, text in filings_and_texts:
            try:
                results.append(self.extract(filing, text))
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Signal extraction failed",
                    extractor=self.name,
                    ticker=filing.ticker,
                    error=str(exc),
                )
                # Return a neutral signal on failure to avoid data gaps
                results.append(
                    SignalResult(
                        ticker=filing.ticker,
                        cik=filing.cik,
                        filing_date=filing.filing_date,
                        period_of_report=filing.period_of_report,
                        form_type=filing.form_type,
                        score=0.0,
                        confidence=0.0,
                        signal_name=self.name,
                        raw_output=f"ERROR: {exc}",
                    )
                )
        return results

    @staticmethod
    def results_to_dataframe(results: list[SignalResult]) -> pd.DataFrame:
        """Convert a list of ``SignalResult`` objects to a tidy DataFrame.

        Args:
            results: Signal results from one or more extractors.

        Returns:
            DataFrame indexed by (ticker, filing_date) with score/confidence columns.
        """
        if not results:
            return pd.DataFrame()
        df = pd.DataFrame([r.to_dict() for r in results])
        df["filing_date"] = pd.to_datetime(df["filing_date"])
        df = df.sort_values(["ticker", "filing_date"]).reset_index(drop=True)
        return df
