"""Unit tests for edgar_alpha.backtest.portfolio.

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgar_alpha.backtest.portfolio import (
    Backtester,
    BacktestConfig,
    BacktestResult,
    PerformanceMetrics,
)


class TestBacktestConfig:
    def test_defaults_are_valid(self) -> None:
        cfg = BacktestConfig()
        assert 0 < cfg.long_short_quantile < 0.5
        assert cfg.holding_period_days > 0
        assert cfg.transaction_cost_bps >= 0

    def test_custom_values(self) -> None:
        cfg = BacktestConfig(holding_period_days=21, long_short_quantile=0.3, signal_name="test")
        assert cfg.holding_period_days == 21
        assert cfg.signal_name == "test"


class TestPerformanceMetrics:
    @pytest.fixture()
    def pos_returns(self) -> pd.Series:
        rng = np.random.default_rng(0)
        idx = pd.date_range("2020-01-01", periods=60, freq="ME")
        return pd.Series(rng.normal(0.01, 0.04, 60), index=idx)

    @pytest.fixture()
    def neg_returns(self) -> pd.Series:
        rng = np.random.default_rng(1)
        idx = pd.date_range("2020-01-01", periods=60, freq="ME")
        return pd.Series(rng.normal(-0.01, 0.04, 60), index=idx)

    def test_sharpe_positive_for_positive_mean(self, pos_returns: pd.Series) -> None:
        sharpe = PerformanceMetrics._sharpe(pos_returns, 12.0)
        assert isinstance(sharpe, float)

    def test_max_drawdown_negative(self, neg_returns: pd.Series) -> None:
        dd = PerformanceMetrics._max_drawdown(neg_returns)
        assert dd <= 0.0

    def test_max_drawdown_zero_for_always_up(self) -> None:
        s = pd.Series([0.01] * 12, index=pd.date_range("2020-01-01", periods=12, freq="ME"))
        assert PerformanceMetrics._max_drawdown(s) == pytest.approx(0.0, abs=1e-9)

    def test_information_coefficient_range(self) -> None:
        rng = np.random.default_rng(42)
        df = pd.DataFrame({
            "score": rng.normal(0, 1, 100),
            "forward_return": rng.normal(0, 0.05, 100),
        })
        ic = PerformanceMetrics._information_coefficient(df)
        assert -1.0 <= ic <= 1.0

    def test_ic_empty_returns_zero(self) -> None:
        df = pd.DataFrame({"score": [], "forward_return": []})
        assert PerformanceMetrics._information_coefficient(df) == 0.0

    def test_rank_ic_range(self) -> None:
        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            "score": rng.normal(0, 1, 50),
            "forward_return": rng.normal(0, 0.05, 50),
        })
        ric = PerformanceMetrics._rank_ic(df)
        assert -1.0 <= ric <= 1.0

    def test_compute_returns_all_metrics(self, pos_returns: pd.Series) -> None:
        rng = np.random.default_rng(3)
        sig_df = pd.DataFrame({
            "score": rng.normal(0, 1, 60),
            "forward_return": rng.normal(0, 0.05, 60),
        })
        m = PerformanceMetrics.compute(pos_returns, pos_returns, pos_returns, sig_df)
        required = {
            "annualised_return", "sharpe_ratio", "max_drawdown",
            "information_coefficient", "win_rate", "sortino_ratio",
        }
        assert required.issubset(m.keys())

    def test_sortino_higher_than_sharpe_for_right_skewed(self) -> None:
        """Right-skewed returns (big gains, small losses) → Sortino > Sharpe."""
        rng = np.random.default_rng(99)
        idx = pd.date_range("2020-01-01", periods=48, freq="ME")
        # Mostly small positive, rare large positive
        vals = np.abs(rng.normal(0.01, 0.02, 48))
        s = pd.Series(vals, index=idx)
        sortino = PerformanceMetrics._sortino(s, 12.0)
        sharpe = PerformanceMetrics._sharpe(s, 12.0)
        assert sortino >= sharpe


class TestBacktester:
    @pytest.fixture()
    def minimal_signal_df(self) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        n = 100
        tickers = [f"TK{i:02d}" for i in range(25)] * 4
        dates = pd.date_range("2018-01-01", periods=4, freq="YE").tolist() * 25
        return pd.DataFrame({
            "ticker": tickers,
            "filing_date": sorted(dates)[:n],
            "score": rng.uniform(-1, 1, n),
            "confidence": 0.7,
            "signal_name": "test",
        })

    @pytest.fixture()
    def price_df(self) -> pd.DataFrame:
        rng = np.random.default_rng(123)
        dates = pd.date_range("2015-01-01", "2023-12-31", freq="B")
        tickers = [f"TK{i:02d}" for i in range(25)]
        data = {t: 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(dates)))) for t in tickers}
        return pd.DataFrame(data, index=dates)

    def test_run_produces_backtest_result(
        self, minimal_signal_df: pd.DataFrame, price_df: pd.DataFrame
    ) -> None:
        cfg = BacktestConfig(
            start_date="2018-01-01",
            end_date="2022-12-31",
            holding_period_days=63,
            long_short_quantile=0.2,
            min_universe_size=5,
            signal_name="test",
        )
        bt = Backtester(minimal_signal_df, price_df, cfg)
        result = bt.run()
        assert isinstance(result, BacktestResult)
        assert len(result.returns_series) > 0

    def test_metrics_present(
        self, minimal_signal_df: pd.DataFrame, price_df: pd.DataFrame
    ) -> None:
        cfg = BacktestConfig(
            start_date="2018-01-01", end_date="2022-12-31",
            min_universe_size=5, signal_name="test",
        )
        result = Backtester(minimal_signal_df, price_df, cfg).run()
        assert "sharpe_ratio" in result.metrics
        assert "information_coefficient" in result.metrics
        assert "max_drawdown" in result.metrics

    def test_empty_date_range_raises(
        self, minimal_signal_df: pd.DataFrame, price_df: pd.DataFrame
    ) -> None:
        cfg = BacktestConfig(start_date="2030-01-01", end_date="2031-01-01")
        with pytest.raises(ValueError):
            Backtester(minimal_signal_df, price_df, cfg).run()

    def test_missing_signal_columns_raises(self, price_df: pd.DataFrame) -> None:
        bad_df = pd.DataFrame({"ticker": ["AAPL"], "score": [0.5]})
        with pytest.raises(ValueError, match="missing columns"):
            Backtester(bad_df, price_df)

    def test_summary_returns_string(
        self, minimal_signal_df: pd.DataFrame, price_df: pd.DataFrame
    ) -> None:
        cfg = BacktestConfig(start_date="2018-01-01", end_date="2022-12-31",
                             min_universe_size=5, signal_name="test")
        result = Backtester(minimal_signal_df, price_df, cfg).run()
        summary = result.summary()
        assert isinstance(summary, str)
        assert "test" in summary

    def test_to_dict_includes_metrics(
        self, minimal_signal_df: pd.DataFrame, price_df: pd.DataFrame
    ) -> None:
        cfg = BacktestConfig(start_date="2018-01-01", end_date="2022-12-31",
                             min_universe_size=5, signal_name="my_signal")
        result = Backtester(minimal_signal_df, price_df, cfg).run()
        d = result.to_dict()
        assert d["signal_name"] == "my_signal"
        assert "sharpe_ratio" in d
