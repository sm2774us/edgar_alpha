"""Portfolio construction and backtesting engine.

Implements a rigorous long-short equity backtest that:

1. Maps filing signals to forward equity returns using a configurable holding period.
2. Constructs equal-weighted long (top quintile) and short (bottom quintile) portfolios.
3. Applies realistic transaction costs and avoids look-ahead bias by using only
   signals available at portfolio rebalance dates.
4. Computes a comprehensive suite of performance and risk metrics.

The engine supports both single-signal and multi-signal comparative analysis,
enabling apples-to-apples comparison of LLM vs. baseline extractors.

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from edgar_alpha.config import settings
from edgar_alpha.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestConfig:
    """Configuration for a single backtest run.

    Attributes:
        start_date: Backtest start date (inclusive).
        end_date: Backtest end date (inclusive).
        holding_period_days: Number of calendar days to hold each position.
        long_short_quantile: Fraction of universe in long and short portfolios.
        transaction_cost_bps: Round-trip transaction cost in basis points.
        min_universe_size: Minimum tickers required to form a portfolio.
        rebalance_frequency: Rebalance frequency (``"M"`` = monthly, ``"Q"`` = quarterly).
        signal_name: Signal identifier string for labelling results.
    """

    start_date: str = field(default_factory=lambda: settings.backtest_start_date)
    end_date: str = field(default_factory=lambda: settings.backtest_end_date)
    holding_period_days: int = field(
        default_factory=lambda: settings.signal_holding_period_days
    )
    long_short_quantile: float = field(
        default_factory=lambda: settings.long_short_quantile
    )
    transaction_cost_bps: float = field(
        default_factory=lambda: settings.transaction_cost_bps
    )
    min_universe_size: int = 20
    rebalance_frequency: str = "M"
    signal_name: str = "unknown"


@dataclass
class BacktestResult:
    """Container for backtest performance results.

    Attributes:
        signal_name: Identifier of the signal that generated these results.
        returns_series: Daily long-short portfolio returns (DatetimeIndex).
        long_returns: Daily long-only leg returns.
        short_returns: Daily short-only leg returns.
        turnover_series: Daily portfolio turnover estimates.
        metrics: Dict of computed performance metrics.
        portfolio_holdings: Snapshot of holdings at each rebalance date.
    """

    signal_name: str
    returns_series: pd.Series
    long_returns: pd.Series
    short_returns: pd.Series
    turnover_series: pd.Series
    metrics: dict[str, float]
    portfolio_holdings: pd.DataFrame

    def summary(self) -> str:
        """Return a formatted summary string of key metrics.

        Returns:
            Multi-line string with performance statistics.
        """
        lines = [
            f"\n{'='*60}",
            f"Backtest Results: {self.signal_name}",
            f"{'='*60}",
        ]
        for k, v in self.metrics.items():
            lines.append(f"  {k:<35} {v:>12.4f}")
        lines.append(f"{'='*60}\n")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialise metrics and summary statistics to a flat dict.

        Returns:
            Dict with signal_name, metrics, and return series statistics.
        """
        return {"signal_name": self.signal_name, **self.metrics}


class Backtester:
    """Long-short equity backtester driven by filing-date signals.

    Maps each signal observation to the equity return earned over the
    subsequent holding period, then constructs long/short portfolios
    sorted by signal score at each rebalance date.

    The key design principle is **strict point-in-time** construction:
    a signal filed on date D is only usable *after* D (typically D+1 to
    allow for filing processing lag), and forward returns are measured
    from D+1 to D+1+holding_period.

    Attributes:
        signal_df: DataFrame of signals with columns
            [ticker, filing_date, score, signal_name, ...].
        price_df: Wide DataFrame of daily adjusted close prices,
            indexed by date with tickers as columns.
        config: ``BacktestConfig`` specifying run parameters.

    Example::

        backtester = Backtester(signal_df, price_df, config)
        result = backtester.run()
        print(result.summary())
    """

    def __init__(
        self,
        signal_df: pd.DataFrame,
        price_df: pd.DataFrame,
        config: BacktestConfig | None = None,
    ) -> None:
        """Initialise the backtester.

        Args:
            signal_df: Tidy signals DataFrame with at minimum columns:
                       [ticker, filing_date, score].
            price_df: Wide daily price DataFrame (date index, ticker columns).
            config: Backtest configuration; uses defaults if not provided.
        """
        self.signal_df = signal_df.copy()
        self.price_df = price_df.copy()
        self.config = config or BacktestConfig()
        self._validate_inputs()

    def _validate_inputs(self) -> None:
        """Validate that input DataFrames have required columns and dtypes.

        Raises:
            ValueError: If required columns are missing or date parsing fails.
        """
        required_signal_cols = {"ticker", "filing_date", "score"}
        missing = required_signal_cols - set(self.signal_df.columns)
        if missing:
            raise ValueError(f"signal_df missing columns: {missing}")

        self.signal_df["filing_date"] = pd.to_datetime(self.signal_df["filing_date"])
        self.price_df.index = pd.to_datetime(self.price_df.index)
        self.price_df = self.price_df.sort_index()

    def _compute_forward_returns(self) -> pd.DataFrame:
        """Compute holding-period forward returns for each signal observation.

        For each (ticker, filing_date) pair, computes the log return from
        filing_date+1 to filing_date+1+holding_period_days.

        Returns:
            signal_df augmented with ``forward_return`` and ``entry_date``
            columns; rows with unavailable price data are dropped.
        """
        hp = self.config.holding_period_days
        df = self.signal_df.copy()

        returns: list[float | None] = []
        entry_dates: list[pd.Timestamp | None] = []

        for _, row in df.iterrows():
            ticker = row["ticker"]
            if ticker not in self.price_df.columns:
                returns.append(None)
                entry_dates.append(None)
                continue

            prices = self.price_df[ticker].dropna()
            filing_date: pd.Timestamp = row["filing_date"]

            # Find entry date: first trading day after filing date
            future_idx = prices.index[prices.index > filing_date]
            if len(future_idx) < 2:
                returns.append(None)
                entry_dates.append(None)
                continue

            entry_date = future_idx[0]
            # Find exit date approximately hp days later
            exit_candidates = prices.index[prices.index >= entry_date + pd.Timedelta(days=hp)]
            if len(exit_candidates) == 0:
                returns.append(None)
                entry_dates.append(None)
                continue

            exit_date = exit_candidates[0]
            entry_price = prices.loc[entry_date]
            exit_price = prices.loc[exit_date]

            if entry_price <= 0 or np.isnan(entry_price) or np.isnan(exit_price):
                returns.append(None)
                entry_dates.append(None)
                continue

            fwd_return = float(np.log(exit_price / entry_price))
            returns.append(fwd_return)
            entry_dates.append(entry_date)

        df["forward_return"] = returns
        df["entry_date"] = entry_dates
        df = df.dropna(subset=["forward_return", "entry_date"])
        logger.info("Forward returns computed", n_valid=len(df), n_dropped=len(self.signal_df) - len(df))
        return df

    def _build_portfolio_returns(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Construct rebalanced long-short portfolio returns.

        At each rebalance date, sorts available signals by score and assigns
        the top-quantile to the long book and bottom-quantile to the short book.

        Args:
            df: signals DataFrame with forward_return and entry_date columns.

        Returns:
            Tuple of (long_short_returns, long_returns, short_returns) as daily
            pandas Series with DatetimeIndex.

        Raises:
            ValueError: If no valid rebalance dates are found.
        """
        q = self.config.long_short_quantile
        tc_cost = self.config.transaction_cost_bps / 10_000  # convert bps to decimal
        rebal_freq = self.config.rebalance_frequency

        # Assign each signal to its rebalance period
        df = df.copy()
        df["period"] = df["entry_date"].dt.to_period(rebal_freq)

        all_long_ret: dict[pd.Timestamp, float] = {}
        all_short_ret: dict[pd.Timestamp, float] = {}
        portfolio_records: list[dict[str, Any]] = []

        for period, group in df.groupby("period"):
            if len(group) < self.config.min_universe_size:
                logger.debug("Skipping period – insufficient universe", period=str(period))
                continue

            n_long = max(1, int(len(group) * q))
            n_short = max(1, int(len(group) * q))

            long_book = group.nlargest(n_long, "score")
            short_book = group.nsmallest(n_short, "score")

            # Equal-weight within each book
            long_ret = float(long_book["forward_return"].mean()) - tc_cost
            short_ret = float(-short_book["forward_return"].mean()) - tc_cost
            ls_ret = (long_ret + short_ret) / 2.0

            # Use the period start date as the return date
            period_date = period.to_timestamp()
            all_long_ret[period_date] = long_ret
            all_short_ret[period_date] = short_ret

            portfolio_records.append(
                {
                    "period": str(period),
                    "date": period_date,
                    "n_long": n_long,
                    "n_short": n_short,
                    "long_return": long_ret,
                    "short_return": short_ret,
                    "ls_return": ls_ret,
                    "long_tickers": ",".join(long_book["ticker"].tolist()),
                    "short_tickers": ",".join(short_book["ticker"].tolist()),
                }
            )

        if not portfolio_records:
            raise ValueError("No valid portfolio periods found. Check date ranges and universe size.")

        long_series = pd.Series(all_long_ret, name="long").sort_index()
        short_series = pd.Series(all_short_ret, name="short").sort_index()
        ls_series = ((long_series + short_series) / 2.0).rename("long_short")

        self._portfolio_df = pd.DataFrame(portfolio_records).set_index("date")
        return ls_series, long_series, short_series

    def run(self) -> BacktestResult:
        """Execute the full backtest pipeline.

        Steps:
            1. Filter signals to backtest date range.
            2. Compute holding-period forward returns.
            3. Build rebalanced long-short portfolio.
            4. Compute performance metrics.

        Returns:
            ``BacktestResult`` with returns series and performance metrics.

        Raises:
            ValueError: If insufficient data remains after filtering.
        """
        # Filter to backtest window
        df = self.signal_df.copy()
        df["filing_date"] = pd.to_datetime(df["filing_date"])
        start = pd.Timestamp(self.config.start_date)
        end = pd.Timestamp(self.config.end_date)
        df = df[(df["filing_date"] >= start) & (df["filing_date"] <= end)]

        if len(df) == 0:
            raise ValueError(f"No signals in backtest window [{start}, {end}]")

        logger.info(
            "Running backtest",
            signal=self.config.signal_name,
            n_signals=len(df),
            start=str(start.date()),
            end=str(end.date()),
        )

        # Temporarily replace self.signal_df for forward return computation
        original = self.signal_df
        self.signal_df = df
        try:
            df_with_fwd = self._compute_forward_returns()
            ls_returns, long_returns, short_returns = self._build_portfolio_returns(df_with_fwd)
        finally:
            self.signal_df = original

        metrics = PerformanceMetrics.compute(
            ls_returns, long_returns, short_returns, df_with_fwd
        )
        metrics["n_signals"] = len(df)
        metrics["n_valid_signals"] = len(df_with_fwd)

        result = BacktestResult(
            signal_name=self.config.signal_name,
            returns_series=ls_returns,
            long_returns=long_returns,
            short_returns=short_returns,
            turnover_series=pd.Series(dtype=float),  # placeholder
            metrics=metrics,
            portfolio_holdings=self._portfolio_df,
        )

        logger.info("Backtest complete", signal=self.config.signal_name, **{k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})
        return result


class PerformanceMetrics:
    """Static utility class for computing portfolio performance metrics.

    Implements the standard quantitative finance metrics used in academic
    literature and practitioner evaluation of factor strategies.
    """

    _TRADING_DAYS_PER_YEAR: int = 252
    _RISK_FREE_RATE: float = 0.04  # Approximate 2015-2024 average short-rate

    @classmethod
    def compute(
        cls,
        ls_returns: pd.Series,
        long_returns: pd.Series,
        short_returns: pd.Series,
        signal_df: pd.DataFrame,
    ) -> dict[str, float]:
        """Compute a comprehensive suite of performance metrics.

        Args:
            ls_returns: Long-short portfolio periodic returns.
            long_returns: Long-only leg periodic returns.
            short_returns: Short-only leg periodic returns.
            signal_df: Augmented signal DataFrame with forward_return column.

        Returns:
            Dictionary of metric name → value pairs.
        """
        periods_per_year = cls._TRADING_DAYS_PER_YEAR / max(
            (ls_returns.index[-1] - ls_returns.index[0]).days / len(ls_returns), 1
        ) if len(ls_returns) > 1 else 12.0

        metrics: dict[str, float] = {}

        # ── Return metrics ────────────────────────────────────────────────────
        metrics["annualised_return"] = cls._annualise_return(ls_returns, periods_per_year)
        metrics["long_annualised_return"] = cls._annualise_return(long_returns, periods_per_year)
        metrics["short_annualised_return"] = cls._annualise_return(short_returns, periods_per_year)
        metrics["cumulative_return"] = float((1 + ls_returns).prod() - 1)

        # ── Risk metrics ──────────────────────────────────────────────────────
        metrics["annualised_volatility"] = cls._annualise_vol(ls_returns, periods_per_year)
        metrics["sharpe_ratio"] = cls._sharpe(ls_returns, periods_per_year)
        metrics["sortino_ratio"] = cls._sortino(ls_returns, periods_per_year)
        metrics["max_drawdown"] = cls._max_drawdown(ls_returns)
        metrics["calmar_ratio"] = (
            metrics["annualised_return"] / abs(metrics["max_drawdown"])
            if metrics["max_drawdown"] != 0
            else 0.0
        )

        # ── Win rate ──────────────────────────────────────────────────────────
        metrics["win_rate"] = float((ls_returns > 0).mean())
        metrics["avg_win"] = float(ls_returns[ls_returns > 0].mean()) if (ls_returns > 0).any() else 0.0
        metrics["avg_loss"] = float(ls_returns[ls_returns < 0].mean()) if (ls_returns < 0).any() else 0.0
        metrics["profit_factor"] = (
            abs(metrics["avg_win"]) / abs(metrics["avg_loss"])
            if metrics["avg_loss"] != 0
            else float("inf")
        )

        # ── Signal quality ────────────────────────────────────────────────────
        metrics["information_coefficient"] = cls._information_coefficient(signal_df)
        metrics["ic_t_statistic"] = cls._ic_t_stat(signal_df)
        metrics["rank_ic"] = cls._rank_ic(signal_df)

        # ── Return dispersion ─────────────────────────────────────────────────
        metrics["long_short_spread_ann"] = (
            metrics["long_annualised_return"] - metrics["short_annualised_return"]
        )
        metrics["skewness"] = float(ls_returns.skew())
        metrics["excess_kurtosis"] = float(ls_returns.kurt())

        return metrics

    @classmethod
    def _annualise_return(cls, returns: pd.Series, periods_per_year: float) -> float:
        """Compound periodic returns to an annualised figure.

        Args:
            returns: Periodic return series.
            periods_per_year: Number of periods in one year.

        Returns:
            Annualised arithmetic return approximation.
        """
        if len(returns) == 0:
            return 0.0
        total = float((1 + returns).prod())
        n_years = len(returns) / periods_per_year
        if n_years <= 0:
            return 0.0
        return float(total ** (1.0 / n_years) - 1)

    @classmethod
    def _annualise_vol(cls, returns: pd.Series, periods_per_year: float) -> float:
        """Compute annualised return volatility.

        Args:
            returns: Periodic return series.
            periods_per_year: Number of periods in one year.

        Returns:
            Annualised standard deviation.
        """
        return float(returns.std() * np.sqrt(periods_per_year))

    @classmethod
    def _sharpe(cls, returns: pd.Series, periods_per_year: float) -> float:
        """Compute the annualised Sharpe ratio.

        Args:
            returns: Periodic return series.
            periods_per_year: Number of periods per year.

        Returns:
            Sharpe ratio (excess return / volatility).
        """
        rf_per_period = cls._RISK_FREE_RATE / periods_per_year
        excess = returns - rf_per_period
        std = excess.std()
        if std == 0:
            return 0.0
        return float(excess.mean() / std * np.sqrt(periods_per_year))

    @classmethod
    def _sortino(cls, returns: pd.Series, periods_per_year: float) -> float:
        """Compute the annualised Sortino ratio (downside deviation normalised).

        Args:
            returns: Periodic return series.
            periods_per_year: Number of periods per year.

        Returns:
            Sortino ratio.
        """
        rf_per_period = cls._RISK_FREE_RATE / periods_per_year
        excess = returns - rf_per_period
        downside = excess[excess < 0]
        downside_std = float(np.sqrt((downside**2).mean())) if len(downside) > 0 else 1e-9
        return float(excess.mean() / downside_std * np.sqrt(periods_per_year))

    @staticmethod
    def _max_drawdown(returns: pd.Series) -> float:
        """Compute the maximum peak-to-trough drawdown.

        Args:
            returns: Periodic return series.

        Returns:
            Maximum drawdown as a negative fraction (e.g., −0.25 = −25%).
        """
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.cummax()
        drawdown = (cumulative - rolling_max) / rolling_max
        return float(drawdown.min())

    @staticmethod
    def _information_coefficient(signal_df: pd.DataFrame) -> float:
        """Compute the Pearson IC between signal score and forward return.

        Args:
            signal_df: DataFrame with ``score`` and ``forward_return`` columns.

        Returns:
            Pearson correlation coefficient (IC).
        """
        valid = signal_df[["score", "forward_return"]].dropna()
        if len(valid) < 10:
            return 0.0
        return float(valid["score"].corr(valid["forward_return"]))

    @staticmethod
    def _ic_t_stat(signal_df: pd.DataFrame) -> float:
        """Compute the t-statistic for the IC to assess statistical significance.

        Args:
            signal_df: DataFrame with ``score`` and ``forward_return`` columns.

        Returns:
            t-statistic; |t| > 2 suggests significance at ~5% level.
        """
        from scipy import stats as scipy_stats

        valid = signal_df[["score", "forward_return"]].dropna()
        if len(valid) < 10:
            return 0.0
        ic, pval = scipy_stats.pearsonr(valid["score"], valid["forward_return"])
        n = len(valid)
        t_stat = ic * np.sqrt(n - 2) / np.sqrt(max(1 - ic**2, 1e-9))
        return float(t_stat)

    @staticmethod
    def _rank_ic(signal_df: pd.DataFrame) -> float:
        """Compute the Spearman Rank IC (more robust to outliers than Pearson IC).

        Args:
            signal_df: DataFrame with ``score`` and ``forward_return`` columns.

        Returns:
            Spearman rank correlation coefficient.
        """
        valid = signal_df[["score", "forward_return"]].dropna()
        if len(valid) < 10:
            return 0.0
        return float(valid["score"].corr(valid["forward_return"], method="spearman"))
