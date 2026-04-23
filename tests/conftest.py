"""Shared pytest fixtures for the edgar_alpha test suite.

Provides reusable mock objects, sample data, and helper factories
used across all test modules.

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from edgar_alpha.data.edgar_client import EdgarClient, FilingMetadata
from edgar_alpha.signals.base import SignalResult


# ── Filing fixtures ───────────────────────────────────────────────────────────


@pytest.fixture()
def sample_filing() -> FilingMetadata:
    """Return a realistic ``FilingMetadata`` fixture for AAPL 10-K."""
    return FilingMetadata(
        cik="0000320193",
        ticker="AAPL",
        company_name="Apple Inc.",
        accession_number="0000320193-23-000077",
        form_type="10-K",
        filing_date="2023-11-03",
        period_of_report="2023-09-30",
        primary_document="aapl20230930_10k.htm",
        document_url="https://www.sec.gov/Archives/edgar/full-index/320193/0000320193-23-000077/aapl20230930_10k.htm",
        index_url="https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=320193",
    )


@pytest.fixture()
def sample_filing_msft() -> FilingMetadata:
    """Return a ``FilingMetadata`` fixture for MSFT 10-K."""
    return FilingMetadata(
        cik="0000789019",
        ticker="MSFT",
        company_name="Microsoft Corporation",
        accession_number="0000789019-23-000075",
        form_type="10-K",
        filing_date="2023-07-27",
        period_of_report="2023-06-30",
        primary_document="msft20230630_10k.htm",
        document_url="https://www.sec.gov/Archives/edgar/full-index/789019/0000789019-23-000075/msft20230630_10k.htm",
        index_url="https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=789019",
    )


@pytest.fixture()
def bullish_mda_text() -> str:
    """Return MD&A text with strongly positive / bullish language."""
    return (
        "We achieved record revenue growth of 15% year-over-year, driven by exceptional "
        "performance across all business segments. Our innovative product lineup continues "
        "to outperform the market, and we are confident in our ability to deliver superior "
        "returns to shareholders. Our robust pipeline and strong execution position us well "
        "for continued expansion. We successfully expanded into three new markets, exceeding "
        "our targets. Management is committed to delivering outstanding results. Our momentum "
        "remains strong with improving profitability and sustainable competitive advantages. "
        "We increased our dividend and repurchased shares, reflecting confidence in our "
        "cash generation and strong balance sheet. Capital allocation remains shareholder-friendly."
    )


@pytest.fixture()
def bearish_mda_text() -> str:
    """Return MD&A text with strongly negative / bearish language."""
    return (
        "We face significant challenges in the current macroeconomic environment. Revenue "
        "declined 12% year-over-year due to weak demand and increased competition. Our "
        "margins deteriorated as costs escalated, and we experienced substantial write-downs "
        "on certain assets. Litigation and regulatory investigations present material risks. "
        "We may be unable to refinance our debt facilities, creating uncertainty about "
        "liquidity. The restructuring program resulted in significant layoffs and facility "
        "closures. Management acknowledges the difficult operating environment and the "
        "numerous obstacles we face. Our outlook remains uncertain given these headwinds, "
        "and we cannot guarantee a return to profitability in the near term. Losses widened."
    )


@pytest.fixture()
def neutral_mda_text() -> str:
    """Return MD&A text with neutral, balanced language."""
    return (
        "Revenue for the fiscal year was $10.5 billion, approximately in line with the "
        "prior year. Operating margins remained stable at 18.3%. We continued to invest "
        "in research and development while managing costs prudently. The macroeconomic "
        "environment presented both opportunities and challenges. Our backlog stands at "
        "$8.2 billion, providing visibility into future revenues. We believe our strategy "
        "positions us reasonably well for the coming year, though results will depend on "
        "factors including economic conditions, currency movements, and competitive dynamics."
    )


# ── Signal fixtures ───────────────────────────────────────────────────────────


@pytest.fixture()
def sample_signal_result(sample_filing: FilingMetadata) -> SignalResult:
    """Return a ``SignalResult`` with realistic values."""
    return SignalResult(
        ticker="AAPL",
        cik="0000320193",
        filing_date="2023-11-03",
        period_of_report="2023-09-30",
        form_type="10-K",
        score=0.42,
        confidence=0.78,
        signal_name="test_signal",
        raw_output='{"overall_sentiment": 0.42}',
        metadata={"test_key": "test_value"},
    )


@pytest.fixture()
def sample_signal_df() -> pd.DataFrame:
    """Return a tidy signal DataFrame with 50 realistic observations."""
    rng = np.random.default_rng(42)
    n = 50
    tickers = [f"TICK{i:02d}" for i in range(10)] * 5
    dates = pd.date_range("2018-01-01", periods=10, freq="QE").tolist() * 5
    scores = rng.uniform(-0.8, 0.8, n)
    # Add some signal: positive score should correlate with positive forward return
    forward_returns = scores * 0.05 + rng.normal(0, 0.08, n)

    return pd.DataFrame(
        {
            "ticker": tickers,
            "filing_date": sorted(dates * 1)[:n],
            "score": scores,
            "confidence": rng.uniform(0.3, 1.0, n),
            "signal_name": "test_signal",
            "forward_return": forward_returns,
            "period_of_report": "2018-12-31",
            "form_type": "10-K",
        }
    )


# ── Price fixtures ────────────────────────────────────────────────────────────


@pytest.fixture()
def sample_price_df() -> pd.DataFrame:
    """Return a synthetic daily price DataFrame for 10 mock tickers."""
    rng = np.random.default_rng(123)
    dates = pd.date_range("2015-01-01", "2025-01-01", freq="B")
    tickers = [f"TICK{i:02d}" for i in range(10)]
    prices = {}
    for ticker in tickers:
        log_returns = rng.normal(0.0003, 0.015, len(dates))
        price_series = 100.0 * np.exp(np.cumsum(log_returns))
        prices[ticker] = price_series
    return pd.DataFrame(prices, index=dates)


# ── Mock clients ─────────────────────────────────────────────────────────────


@pytest.fixture()
def mock_edgar_client(sample_filing: FilingMetadata) -> MagicMock:
    """Return a mock ``EdgarClient`` with pre-configured return values."""
    mock = MagicMock(spec=EdgarClient)
    mock.get_filings_for_ticker.return_value = [sample_filing]
    mock.get_mda_section.return_value = (
        "This is a sample MD&A section with positive language about growth and improvement."
    )
    mock.get_filing_text.return_value = "Full filing text sample content."
    mock.resolve_ticker.return_value = "0000320193"
    mock.get_ticker_to_cik_map.return_value = {
        "AAPL": "0000320193",
        "MSFT": "0000789019",
    }
    return mock
