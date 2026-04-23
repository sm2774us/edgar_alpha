"""Fama-French factor model and risk attribution for signal evaluation.

Implements Fama-French 3-factor (FF3) and 5-factor (FF5) alpha estimation
to determine whether LLM-extracted signals provide returns *beyond* known
risk premia (market, size, value, profitability, investment).

This is a critical component for the research submission: a signal that merely
captures existing factors (e.g., value tilt) is not additive alpha.

Factor data is downloaded from Kenneth French's data library and cached locally.

References:
    Fama, E. F., & French, K. R. (1993). Common risk factors in the returns
    on stocks and bonds. *Journal of Financial Economics*, 33(1), 3-56.

    Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model.
    *Journal of Financial Economics*, 116(1), 1-22.

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm

from edgar_alpha.config import settings
from edgar_alpha.utils.cache import cached
from edgar_alpha.utils.logging import get_logger

logger = get_logger(__name__)

_FF3_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)
_FF5_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
)
_MOM_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Momentum_Factor_daily_CSV.zip"
)


class FamaFrenchLoader:
    """Downloads and parses Fama-French factor returns from Ken French's library.

    Supports FF3 (Mkt-RF, SMB, HML), FF5 (+ RMW, CMA), and momentum (UMD)
    factor daily returns.

    Example::

        loader = FamaFrenchLoader()
        ff3 = loader.load_ff3()         # DataFrame with Mkt-RF, SMB, HML, RF
        ff5 = loader.load_ff5()         # DataFrame with additional RMW, CMA
        mom = loader.load_momentum()    # DataFrame with UMD (momentum)
    """

    @staticmethod
    @cached(ttl=86_400 * 30)
    def _fetch_ff_zip(url: str) -> pd.DataFrame:
        """Download and parse a Ken French ZIP file into a daily returns DataFrame.

        Args:
            url: Direct URL to the CSV.zip file on French's data library.

        Returns:
            DataFrame with date index and factor columns as percentages (/100).

        Raises:
            requests.HTTPError: If the download fails.
            ValueError: If the CSV cannot be parsed.
        """
        logger.info("Downloading FF factors", url=url)
        resp = requests.get(url, timeout=60, headers={"User-Agent": settings.edgar_user_agent})
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_name = next(n for n in zf.namelist() if n.endswith(".CSV") or n.endswith(".csv"))
            with zf.open(csv_name) as f:
                raw = f.read().decode("latin-1")

        # French CSVs have a header block before the data; find the data start
        lines = raw.split("\n")
        data_start = next(
            i for i, line in enumerate(lines) if line.strip() and line.strip()[0].isdigit()
        )
        csv_content = "\n".join(lines[data_start:])

        df = pd.read_csv(io.StringIO(csv_content), header=None)
        # Drop rows where first column is not a valid date (e.g. annual summaries)
        df = df[df.iloc[:, 0].astype(str).str.match(r"^\d{8}$")]
        df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0].astype(str), format="%Y%m%d")
        df = df.set_index(df.columns[0])
        df.index.name = "date"
        # Convert from percentage to decimal
        df = df.apply(pd.to_numeric, errors="coerce") / 100.0
        df = df.dropna(how="all")
        return df

    def load_ff3(self) -> pd.DataFrame:
        """Load daily Fama-French 3-factor returns.

        Returns:
            DataFrame with columns: ``Mkt-RF``, ``SMB``, ``HML``, ``RF``.
        """
        df = self._fetch_ff_zip(_FF3_URL)
        df.columns = ["Mkt-RF", "SMB", "HML", "RF"]
        return df

    def load_ff5(self) -> pd.DataFrame:
        """Load daily Fama-French 5-factor returns.

        Returns:
            DataFrame with columns: ``Mkt-RF``, ``SMB``, ``HML``, ``RMW``, ``CMA``, ``RF``.
        """
        df = self._fetch_ff_zip(_FF5_URL)
        df.columns = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
        return df

    def load_momentum(self) -> pd.DataFrame:
        """Load daily momentum (UMD) factor returns.

        Returns:
            DataFrame with column ``UMD``.
        """
        df = self._fetch_ff_zip(_MOM_URL)
        df.columns = ["UMD"]
        return df

    def load_ff4(self) -> pd.DataFrame:
        """Load FF3 + Momentum (Carhart 4-factor) returns.

        Returns:
            DataFrame with columns: ``Mkt-RF``, ``SMB``, ``HML``, ``UMD``, ``RF``.
        """
        ff3 = self.load_ff3()
        mom = self.load_momentum()
        return ff3.join(mom, how="inner")


class FactorAlphaAnalyzer:
    """Regresses portfolio returns on Fama-French factors to estimate alpha.

    Uses OLS with Newey-West heteroskedasticity-and-autocorrelation consistent
    (HAC) standard errors to properly account for autocorrelation in
    monthly return series.

    Attributes:
        ff_loader: ``FamaFrenchLoader`` instance for factor data.

    Example::

        analyzer = FactorAlphaAnalyzer()
        result = analyzer.analyze(
            portfolio_returns=ls_returns,
            model="FF4",
            signal_name="llm_claude",
        )
        print(result["alpha_annualised"], result["alpha_t_stat"])
    """

    def __init__(self, ff_loader: FamaFrenchLoader | None = None) -> None:
        """Initialise with a Fama-French data loader.

        Args:
            ff_loader: Optional ``FamaFrenchLoader`` instance; creates one if None.
        """
        self.ff_loader = ff_loader or FamaFrenchLoader()

    def analyze(
        self,
        portfolio_returns: pd.Series,
        model: str = "FF4",
        signal_name: str = "portfolio",
        newey_west_lags: int = 6,
    ) -> dict[str, Any]:
        """Run factor regression and return alpha and factor exposures.

        Args:
            portfolio_returns: Periodic (monthly or daily) return series.
            model: Factor model to use: ``"FF3"``, ``"FF4"``, or ``"FF5"``.
            signal_name: Label for logging and output.
            newey_west_lags: Number of lags for Newey-West HAC correction.

        Returns:
            Dict containing:
            - ``alpha_annualised``: Annualised intercept (alpha)
            - ``alpha_t_stat``: t-statistic for the intercept
            - ``alpha_p_value``: p-value for the intercept
            - ``r_squared``: Model R²
            - ``factor_betas``: Dict of factor name → beta coefficient
            - ``factor_t_stats``: Dict of factor name → t-statistic
            - ``n_observations``: Number of data points used

        Raises:
            ValueError: If the model name is not recognised.
        """
        # Load factor data based on model selection
        if model == "FF3":
            factors = self.ff_loader.load_ff3()
            factor_cols = ["Mkt-RF", "SMB", "HML"]
        elif model == "FF4":
            factors = self.ff_loader.load_ff4()
            factor_cols = ["Mkt-RF", "SMB", "HML", "UMD"]
        elif model == "FF5":
            factors = self.ff_loader.load_ff5()
            factor_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
        else:
            raise ValueError(f"Unknown factor model: {model}. Choose from FF3, FF4, FF5.")

        # Align on common dates
        portfolio_returns = portfolio_returns.copy()
        portfolio_returns.index = pd.to_datetime(portfolio_returns.index)
        factors.index = pd.to_datetime(factors.index)

        # Resample factors to match portfolio frequency (approximate)
        # For monthly portfolios, sum daily factor returns within each month
        if self._infer_frequency(portfolio_returns) == "M":
            factors_aligned = factors.resample("ME").sum()
        else:
            factors_aligned = factors

        aligned = portfolio_returns.to_frame("port_ret").join(
            factors_aligned[factor_cols + ["RF"]], how="inner"
        )
        aligned = aligned.dropna()

        if len(aligned) < 12:
            logger.warning(
                "Insufficient data for factor regression",
                signal=signal_name,
                n=len(aligned),
            )
            return self._empty_result(signal_name, factor_cols)

        excess_returns = aligned["port_ret"] - aligned["RF"]
        X = sm.add_constant(aligned[factor_cols])

        model_fit = sm.OLS(excess_returns, X).fit(
            cov_type="HAC", cov_kwds={"maxlags": newey_west_lags}
        )

        # Determine periods per year for annualisation
        periods_per_year = self._infer_periods_per_year(aligned)
        alpha_per_period = float(model_fit.params["const"])
        alpha_annualised = (1 + alpha_per_period) ** periods_per_year - 1

        factor_betas = {f: float(model_fit.params[f]) for f in factor_cols}
        factor_t_stats = {f: float(model_fit.tvalues[f]) for f in factor_cols}

        result = {
            "signal_name": signal_name,
            "model": model,
            "alpha_per_period": alpha_per_period,
            "alpha_annualised": alpha_annualised,
            "alpha_t_stat": float(model_fit.tvalues["const"]),
            "alpha_p_value": float(model_fit.pvalues["const"]),
            "r_squared": float(model_fit.rsquared),
            "adj_r_squared": float(model_fit.rsquared_adj),
            "factor_betas": factor_betas,
            "factor_t_stats": factor_t_stats,
            "n_observations": len(aligned),
        }

        logger.info(
            "Factor analysis complete",
            signal=signal_name,
            model=model,
            alpha_ann=round(alpha_annualised, 4),
            alpha_t=round(result["alpha_t_stat"], 2),
        )
        return result

    def compare_signals(
        self,
        results_dict: dict[str, pd.Series],
        model: str = "FF4",
    ) -> pd.DataFrame:
        """Run factor analysis for multiple signals and return a comparison table.

        Args:
            results_dict: Dict mapping signal_name → periodic returns Series.
            model: Factor model identifier.

        Returns:
            DataFrame with one row per signal and columns for key risk metrics.
        """
        rows = []
        for name, returns in results_dict.items():
            analysis = self.analyze(returns, model=model, signal_name=name)
            rows.append(
                {
                    "signal": name,
                    "alpha_ann": analysis["alpha_annualised"],
                    "alpha_t_stat": analysis["alpha_t_stat"],
                    "alpha_p_value": analysis["alpha_p_value"],
                    "r_squared": analysis["r_squared"],
                    "mkt_beta": analysis["factor_betas"].get("Mkt-RF", np.nan),
                    "smb_beta": analysis["factor_betas"].get("SMB", np.nan),
                    "hml_beta": analysis["factor_betas"].get("HML", np.nan),
                    "mom_beta": analysis["factor_betas"].get("UMD", np.nan),
                    "n_obs": analysis["n_observations"],
                }
            )
        return pd.DataFrame(rows).set_index("signal").round(4)

    @staticmethod
    def _infer_frequency(series: pd.Series) -> str:
        """Infer whether a return series is daily or monthly.

        Args:
            series: Return series with DatetimeIndex.

        Returns:
            ``"D"`` for daily, ``"M"`` for monthly/lower frequency.
        """
        if len(series) < 2:
            return "M"
        avg_gap = (series.index[-1] - series.index[0]).days / len(series)
        return "D" if avg_gap < 5 else "M"

    @staticmethod
    def _infer_periods_per_year(df: pd.DataFrame) -> float:
        """Estimate periods per year from observation spacing.

        Args:
            df: Aligned DataFrame with DatetimeIndex.

        Returns:
            Approximate number of periods in one calendar year.
        """
        if len(df) < 2:
            return 12.0
        avg_days = (df.index[-1] - df.index[0]).days / len(df)
        return 365.25 / avg_days

    @staticmethod
    def _empty_result(signal_name: str, factor_cols: list[str]) -> dict[str, Any]:
        """Return a zero-filled result dict when regression cannot be run.

        Args:
            signal_name: Signal identifier.
            factor_cols: List of factor column names.

        Returns:
            Dict with all metrics set to NaN/0.
        """
        return {
            "signal_name": signal_name,
            "model": "N/A",
            "alpha_per_period": float("nan"),
            "alpha_annualised": float("nan"),
            "alpha_t_stat": float("nan"),
            "alpha_p_value": float("nan"),
            "r_squared": float("nan"),
            "adj_r_squared": float("nan"),
            "factor_betas": {f: float("nan") for f in factor_cols},
            "factor_t_stats": {f: float("nan") for f in factor_cols},
            "n_observations": 0,
        }
