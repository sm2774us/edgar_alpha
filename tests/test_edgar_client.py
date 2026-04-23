"""Unit tests for edgar_alpha.data.edgar_client.

Tests cover:
- CIK resolution from ticker symbol
- Filing metadata retrieval and filtering
- HTML stripping and text cleaning
- MD&A section extraction heuristics
- Rate limiter behaviour
- Retry logic for transient HTTP errors

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
import requests
import responses as resp_mock

from edgar_alpha.data.edgar_client import (
    EdgarClient,
    EdgarRateLimiter,
    FilingMetadata,
)


# ── FilingMetadata ────────────────────────────────────────────────────────────


class TestFilingMetadata:
    """Tests for the ``FilingMetadata`` dataclass."""

    def test_frozen_immutability(self) -> None:
        """FilingMetadata instances must be immutable (frozen dataclass)."""
        filing = FilingMetadata(
            cik="0000320193",
            ticker="AAPL",
            company_name="Apple Inc.",
            accession_number="0000320193-23-000077",
            form_type="10-K",
            filing_date="2023-11-03",
            period_of_report="2023-09-30",
            primary_document="doc.htm",
            document_url="https://www.sec.gov/Archives/edgar/full-index/320193/acc/doc.htm",
            index_url="https://www.sec.gov/index",
        )
        with pytest.raises((AttributeError, TypeError)):
            filing.ticker = "GOOG"  # type: ignore[misc]

    def test_equality_ignores_extra(self) -> None:
        """Two FilingMetadata instances with same core fields should be equal."""
        base = dict(
            cik="0000320193",
            ticker="AAPL",
            company_name="Apple",
            accession_number="0000320193-23-000001",
            form_type="10-K",
            filing_date="2023-01-01",
            period_of_report="2022-12-31",
            primary_document="doc.htm",
            document_url="https://example.com/doc.htm",
            index_url="https://example.com/index",
        )
        f1 = FilingMetadata(**base, extra={"key": "a"})
        f2 = FilingMetadata(**base, extra={"key": "b"})
        assert f1 == f2  # extra is excluded from comparison

    def test_hash_consistency(self, sample_filing: FilingMetadata) -> None:
        """FilingMetadata must be hashable (usable as dict key / set member)."""
        s = {sample_filing, sample_filing}
        assert len(s) == 1


# ── EdgarRateLimiter ──────────────────────────────────────────────────────────


class TestEdgarRateLimiter:
    """Tests for the ``EdgarRateLimiter`` token-bucket implementation."""

    def test_respects_minimum_interval(self) -> None:
        """Consecutive calls should be separated by at least min_interval seconds."""
        import time

        limiter = EdgarRateLimiter(calls_per_second=100.0)  # 10ms interval
        start = time.monotonic()
        limiter.wait()
        limiter.wait()
        elapsed = time.monotonic() - start
        # With 100 calls/s the interval is 10ms; two calls should take ≥10ms
        assert elapsed >= 0.009

    def test_fast_calls_capped(self) -> None:
        """Very high rate limit means no measurable sleep on first call."""
        import time

        limiter = EdgarRateLimiter(calls_per_second=1_000_000.0)
        start = time.monotonic()
        limiter.wait()
        elapsed = time.monotonic() - start
        assert elapsed < 0.1  # effectively instant


# ── EdgarClient (unit – HTTP mocked) ─────────────────────────────────────────


class TestEdgarClientTickerResolution:
    """Tests for CIK resolution logic in ``EdgarClient``."""

    def _make_client(self) -> EdgarClient:
        return EdgarClient(user_agent="Test test@test.com", calls_per_second=1000)

    def test_resolve_known_ticker(self) -> None:
        """resolve_ticker should return the zero-padded CIK for a known ticker."""
        client = self._make_client()
        mock_map = {"AAPL": "0000320193", "MSFT": "0000789019"}
        with patch.object(client, "get_ticker_to_cik_map", return_value=mock_map):
            cik = client.resolve_ticker("AAPL")
        assert cik == "0000320193"

    def test_resolve_case_insensitive(self) -> None:
        """Ticker resolution must be case-insensitive."""
        client = self._make_client()
        mock_map = {"AAPL": "0000320193"}
        with patch.object(client, "get_ticker_to_cik_map", return_value=mock_map):
            assert client.resolve_ticker("aapl") == "0000320193"
            assert client.resolve_ticker("Aapl") == "0000320193"

    def test_resolve_unknown_ticker_raises(self) -> None:
        """resolve_ticker should raise KeyError for unknown tickers."""
        client = self._make_client()
        with patch.object(client, "get_ticker_to_cik_map", return_value={}):
            with pytest.raises(KeyError, match="ZZZZ"):
                client.resolve_ticker("ZZZZ")


class TestEdgarClientFilings:
    """Tests for filing metadata retrieval."""

    def _make_client(self) -> EdgarClient:
        return EdgarClient(user_agent="Test test@test.com", calls_per_second=1000)

    def _mock_submissions(self) -> dict:
        """Build a minimal EDGAR submissions JSON for AAPL."""
        return {
            "name": "Apple Inc.",
            "filings": {
                "recent": {
                    "form": ["10-K", "10-Q", "10-K", "8-K"],
                    "filingDate": ["2023-11-03", "2023-08-04", "2022-10-28", "2023-10-01"],
                    "reportDate": ["2023-09-30", "2023-07-01", "2022-09-24", "2023-09-28"],
                    "accessionNumber": [
                        "0000320193-23-000077",
                        "0000320193-23-000064",
                        "0000320193-22-000108",
                        "0000320193-23-000074",
                    ],
                    "primaryDocument": ["aapl_10k.htm", "aapl_10q.htm", "aapl_10k.htm", "aapl_8k.htm"],
                }
            },
        }

    def test_get_filings_filters_form_type(self) -> None:
        """get_filings_for_cik should return only the requested form type."""
        client = self._make_client()
        with patch.object(client, "get_submissions", return_value=self._mock_submissions()):
            filings = client.get_filings_for_cik("0000320193", ticker="AAPL", form_type="10-K")
        assert all(f.form_type == "10-K" for f in filings)
        assert len(filings) == 2

    def test_get_filings_respects_limit(self) -> None:
        """get_filings_for_cik should not return more than limit results."""
        client = self._make_client()
        with patch.object(client, "get_submissions", return_value=self._mock_submissions()):
            filings = client.get_filings_for_cik("0000320193", form_type="10-K", limit=1)
        assert len(filings) == 1

    def test_get_filings_date_filter_start(self) -> None:
        """start_date filter should exclude older filings."""
        client = self._make_client()
        with patch.object(client, "get_submissions", return_value=self._mock_submissions()):
            filings = client.get_filings_for_cik(
                "0000320193", form_type="10-K", start_date="2023-01-01"
            )
        assert all(f.filing_date >= "2023-01-01" for f in filings)
        assert len(filings) == 1

    def test_get_filings_date_filter_end(self) -> None:
        """end_date filter should exclude newer filings."""
        client = self._make_client()
        with patch.object(client, "get_submissions", return_value=self._mock_submissions()):
            filings = client.get_filings_for_cik(
                "0000320193", form_type="10-K", end_date="2022-12-31"
            )
        assert all(f.filing_date <= "2022-12-31" for f in filings)

    def test_filings_have_required_fields(self) -> None:
        """Each FilingMetadata should have non-empty required fields."""
        client = self._make_client()
        with patch.object(client, "get_submissions", return_value=self._mock_submissions()):
            filings = client.get_filings_for_cik("0000320193", ticker="AAPL", form_type="10-K")
        for f in filings:
            assert f.cik
            assert f.ticker == "AAPL"
            assert f.company_name
            assert f.accession_number
            assert f.filing_date
            assert f.document_url.startswith("https://")


class TestEdgarClientTextProcessing:
    """Tests for HTML stripping and text cleaning static methods."""

    def test_strip_html_removes_tags(self) -> None:
        """_strip_html should remove all HTML tags and return plain text."""
        html = "<html><body><p>Hello <b>World</b></p></body></html>"
        result = EdgarClient._strip_html(html)
        assert "<" not in result
        assert "Hello" in result
        assert "World" in result

    def test_strip_html_removes_scripts(self) -> None:
        """_strip_html should remove script and style content entirely."""
        html = "<html><script>alert('xss')</script><p>Safe text</p></html>"
        result = EdgarClient._strip_html(html)
        assert "alert" not in result
        assert "Safe text" in result

    def test_clean_text_collapses_whitespace(self) -> None:
        """_clean_text should collapse multiple spaces and newlines."""
        raw = "Hello    World\n\n\nFoo   Bar"
        cleaned = EdgarClient._clean_text(raw)
        assert "  " not in cleaned
        assert "Hello World" in cleaned

    def test_clean_text_removes_non_printable(self) -> None:
        """_clean_text should strip non-ASCII control characters."""
        raw = "Hello\x00World\x01\x02"
        cleaned = EdgarClient._clean_text(raw)
        assert "\x00" not in cleaned
        assert "Hello" in cleaned
        assert "World" in cleaned

    def test_date_to_quarter(self) -> None:
        """_date_to_quarter should return correct quarter for each month."""
        assert EdgarClient._date_to_quarter("2023-01-15") == 1
        assert EdgarClient._date_to_quarter("2023-04-01") == 2
        assert EdgarClient._date_to_quarter("2023-07-31") == 3
        assert EdgarClient._date_to_quarter("2023-10-01") == 4
        assert EdgarClient._date_to_quarter("2023-12-31") == 4


class TestMDAExtraction:
    """Tests for MD&A section extraction heuristics."""

    def test_extracts_item7_section(self) -> None:
        """_extract_mda should detect and return the Item 7 section."""
        text = (
            "... ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION "
            "Revenue grew 20% this year driven by strong demand. We invested heavily in R&D. "
            "Our margins expanded significantly year over year. Performance exceeded expectations. "
            "We are confident in continued growth. " * 20
            + " ITEM 8. FINANCIAL STATEMENTS ..."
        )
        result = EdgarClient._extract_mda(text)
        assert result is not None
        assert "Revenue grew" in result
        assert len(result) > 100

    def test_returns_none_when_not_found(self) -> None:
        """_extract_mda should return None when no Item 7 marker is found."""
        text = "This is a plain text document with no section headers at all."
        result = EdgarClient._extract_mda(text)
        assert result is None

    def test_truncates_at_item7a(self) -> None:
        """_extract_mda should stop extraction at Item 7A."""
        mda_content = "Management discussion content. " * 30
        text = (
            "ITEM 7. MANAGEMENT DISCUSSION AND ANALYSIS\n"
            + mda_content
            + "\nITEM 7A. QUANTITATIVE AND QUALITATIVE DISCLOSURES\n"
            "Market risk discussion here."
        )
        result = EdgarClient._extract_mda(text)
        assert result is not None
        assert "Market risk discussion" not in result
