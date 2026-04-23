"""Unit tests for config, utils, universe, and risk modules.

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from edgar_alpha.config import Settings
from edgar_alpha.data.universe import Constituent, SP500Universe
from edgar_alpha.risk.factor_model import FactorAlphaAnalyzer, FamaFrenchLoader
from edgar_alpha.utils.cache import make_cache_key


# ── Config ────────────────────────────────────────────────────────────────────

class TestSettings:
    def test_default_model_is_string(self) -> None:
        s = Settings(anthropic_api_key="test")
        assert isinstance(s.anthropic_model, str)
        assert len(s.anthropic_model) > 0

    def test_temperature_in_range(self) -> None:
        s = Settings()
        assert 0.0 <= s.anthropic_temperature <= 1.0

    def test_long_short_quantile_valid(self) -> None:
        s = Settings()
        assert 0.0 < s.long_short_quantile < 0.5

    def test_env_prefix_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EDGAR_ALPHA_LOG_LEVEL", "DEBUG")
        s = Settings()
        assert s.log_level == "DEBUG"

    def test_anthropic_key_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-fallback")
        monkeypatch.delenv("EDGAR_ALPHA_ANTHROPIC_API_KEY", raising=False)
        s = Settings()
        assert s.anthropic_api_key == "sk-fallback"


# ── Cache ─────────────────────────────────────────────────────────────────────

class TestCacheKey:
    def test_deterministic(self) -> None:
        k1 = make_cache_key("a", 1, key="val")
        k2 = make_cache_key("a", 1, key="val")
        assert k1 == k2

    def test_different_args_different_key(self) -> None:
        k1 = make_cache_key("a", 1)
        k2 = make_cache_key("a", 2)
        assert k1 != k2

    def test_kwarg_order_independent(self) -> None:
        k1 = make_cache_key(x=1, y=2)
        k2 = make_cache_key(y=2, x=1)
        assert k1 == k2

    def test_key_is_hex_string(self) -> None:
        k = make_cache_key("test")
        assert len(k) == 64
        int(k, 16)  # raises if not valid hex


# ── SP500Universe ─────────────────────────────────────────────────────────────

class TestSP500Universe:
    @pytest.fixture()
    def csv_universe(self, tmp_path: Path) -> SP500Universe:
        csv = tmp_path / "sp500.csv"
        csv.write_text(
            "ticker,cik,company_name,gics_sector,date_added,date_removed\n"
            "AAPL,0000320193,Apple Inc.,Information Technology,2000-01-01,\n"
            "MSFT,0000789019,Microsoft,Information Technology,1999-01-01,\n"
            "XOM,0000034088,ExxonMobil,Energy,1957-03-04,2020-08-31\n"
        )
        return SP500Universe(csv_path=csv)

    def test_loads_all_constituents(self, csv_universe: SP500Universe) -> None:
        assert len(csv_universe.constituents) == 3

    def test_get_tickers_returns_sorted_list(self, csv_universe: SP500Universe) -> None:
        tickers = csv_universe.get_tickers()
        assert tickers == sorted(tickers)

    def test_point_in_time_excludes_removed(self, csv_universe: SP500Universe) -> None:
        # XOM removed 2020-08-31, so querying after should exclude it
        members = csv_universe.get_constituents(as_of="2021-01-01")
        tickers = [c.ticker for c in members]
        assert "XOM" not in tickers
        assert "AAPL" in tickers

    def test_point_in_time_includes_before_removal(self, csv_universe: SP500Universe) -> None:
        members = csv_universe.get_constituents(as_of="2019-12-31")
        tickers = [c.ticker for c in members]
        assert "XOM" in tickers

    def test_sector_filter(self, csv_universe: SP500Universe) -> None:
        tech = csv_universe.get_constituents(sector="Information Technology")
        assert all("Information Technology" in c.gics_sector for c in tech)
        assert len(tech) == 2

    def test_to_dataframe_shape(self, csv_universe: SP500Universe) -> None:
        # Default: include_removed=True → returns ALL historical constituents
        df = csv_universe.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert "ticker" in df.columns
        assert len(df) == len(csv_universe.constituents)  # 3 (incl. removed XOM)

    def test_empty_csv_returns_empty_list(self, tmp_path: Path) -> None:
        csv = tmp_path / "empty.csv"
        csv.write_text("ticker,cik,company_name,gics_sector,date_added,date_removed\n")
        u = SP500Universe(csv_path=csv)
        assert u.get_tickers() == []


# ── FamaFrenchLoader ──────────────────────────────────────────────────────────

class TestFamaFrenchLoader:
    @pytest.fixture()
    def mock_ff3_df(self) -> pd.DataFrame:
        idx = pd.date_range("2018-01-01", periods=500, freq="B")
        rng = np.random.default_rng(0)
        return pd.DataFrame({
            "Mkt-RF": rng.normal(0.0003, 0.01, 500),
            "SMB": rng.normal(0.0001, 0.005, 500),
            "HML": rng.normal(0.0001, 0.005, 500),
            "RF": np.full(500, 0.00015),
        }, index=idx)

    def test_factor_alpha_analyzer_empty_returns_nan(self) -> None:
        analyzer = FactorAlphaAnalyzer()
        empty = pd.Series(dtype=float, name="port")
        with patch.object(analyzer.ff_loader, "load_ff4") as mock_load:
            idx = pd.date_range("2018-01-01", periods=100, freq="B")
            rng = np.random.default_rng(0)
            mock_load.return_value = pd.DataFrame({
                "Mkt-RF": rng.normal(0, 0.01, 100),
                "SMB": rng.normal(0, 0.005, 100),
                "HML": rng.normal(0, 0.005, 100),
                "UMD": rng.normal(0, 0.005, 100),
                "RF": np.full(100, 0.00015),
            }, index=idx)
            result = analyzer.analyze(empty, model="FF4", signal_name="empty")
        assert np.isnan(result["alpha_annualised"])

    def test_compare_signals_returns_dataframe(self) -> None:
        analyzer = FactorAlphaAnalyzer()
        rng = np.random.default_rng(42)
        idx = pd.date_range("2018-01-01", periods=60, freq="ME")
        returns_dict = {
            "llm": pd.Series(rng.normal(0.01, 0.04, 60), index=idx),
            "lm": pd.Series(rng.normal(0.005, 0.04, 60), index=idx),
        }
        ff_idx = pd.date_range("2017-06-01", periods=500, freq="B")
        mock_ff = pd.DataFrame({
            "Mkt-RF": rng.normal(0.0003, 0.01, 500),
            "SMB": rng.normal(0, 0.005, 500),
            "HML": rng.normal(0, 0.005, 500),
            "UMD": rng.normal(0, 0.005, 500),
            "RF": np.full(500, 0.00015),
        }, index=ff_idx)

        with patch.object(analyzer.ff_loader, "load_ff4", return_value=mock_ff):
            comparison = analyzer.compare_signals(returns_dict, model="FF4")

        assert isinstance(comparison, pd.DataFrame)
        assert "llm" in comparison.index
        assert "lm" in comparison.index
        assert "alpha_ann" in comparison.columns

    def test_infer_frequency_monthly(self) -> None:
        idx = pd.date_range("2020-01-01", periods=24, freq="ME")
        s = pd.Series(np.zeros(24), index=idx)
        assert FamaFrenchLoader._fetch_ff_zip  # exists
        freq = FactorAlphaAnalyzer._infer_frequency(s)
        assert freq == "M"

    def test_infer_frequency_daily(self) -> None:
        idx = pd.date_range("2020-01-01", periods=100, freq="B")
        s = pd.Series(np.zeros(100), index=idx)
        freq = FactorAlphaAnalyzer._infer_frequency(s)
        assert freq == "D"

    def test_unknown_model_raises(self) -> None:
        analyzer = FactorAlphaAnalyzer()
        s = pd.Series([0.01] * 24, index=pd.date_range("2020-01-01", periods=24, freq="ME"))
        with pytest.raises(ValueError, match="FF99"):
            analyzer.analyze(s, model="FF99")
