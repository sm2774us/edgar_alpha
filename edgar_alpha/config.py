"""Configuration management for edgar_alpha.

This module provides centralized, type-safe configuration using Pydantic Settings,
supporting environment variables, .env files, and programmatic overrides.

Typical usage::

    from edgar_alpha.config import settings
    print(settings.anthropic_api_key)
    print(settings.edgar_user_agent)

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global application settings loaded from environment / .env file.

    All fields can be overridden via environment variables with the
    ``EDGAR_ALPHA_`` prefix (e.g., ``EDGAR_ALPHA_LOG_LEVEL=DEBUG``).

    Attributes:
        anthropic_api_key: Anthropic API key for Claude access.
        anthropic_model: Claude model identifier to use for signal extraction.
        anthropic_max_tokens: Maximum tokens per LLM completion request.
        anthropic_temperature: Sampling temperature for LLM completions.
        edgar_user_agent: SEC EDGAR required User-Agent header value.
        edgar_base_url: Base URL for SEC EDGAR full-text search API.
        edgar_rate_limit_calls: Maximum EDGAR API calls per period.
        edgar_rate_limit_period: Rate limit period in seconds.
        cache_dir: Directory for disk-based request caching.
        cache_ttl_seconds: Time-to-live for cached responses in seconds.
        log_level: Logging verbosity level.
        data_dir: Root directory for persisted datasets.
        results_dir: Directory for backtest results and reports.
        sp500_universe_file: Path to S&P 500 constituent CIK mapping CSV.
        ff_factors_url: URL for Fama-French 3-factor monthly data.
        backtest_start_date: Backtest window start (YYYY-MM-DD).
        backtest_end_date: Backtest window end (YYYY-MM-DD).
        signal_holding_period_days: Days to hold each signal position.
        long_short_quantile: Top/bottom quantile for L/S portfolio.
        max_workers: Thread-pool workers for parallel filing processing.
    """

    model_config = SettingsConfigDict(
        env_prefix="EDGAR_ALPHA_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Anthropic / LLM ──────────────────────────────────────────────────────
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key (set via ANTHROPIC_API_KEY or EDGAR_ALPHA_ANTHROPIC_API_KEY)",
    )
    anthropic_model: str = Field(
        default="claude-opus-4-5",
        description="Claude model for signal extraction",
    )
    anthropic_max_tokens: int = Field(default=1024, ge=1, le=8192)
    anthropic_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    anthropic_requests_per_minute: int = Field(default=50, ge=1)

    # ── SEC EDGAR ─────────────────────────────────────────────────────────────
    edgar_user_agent: str = Field(
        default="EdgarAlphaResearch research@edgar-alpha.ai",
        description="Required by SEC: 'Name Email' format",
    )
    edgar_base_url: str = Field(default="https://data.sec.gov")
    edgar_submissions_url: str = Field(
        default="https://data.sec.gov/submissions/CIK{cik:010d}.json"
    )
    edgar_rate_limit_calls: int = Field(default=10, ge=1)
    edgar_rate_limit_period: float = Field(default=1.0, ge=0.1)

    # ── Caching ───────────────────────────────────────────────────────────────
    cache_dir: Path = Field(default=Path(".edgar_cache"))
    cache_ttl_seconds: int = Field(default=86_400 * 7)  # 7 days

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )

    # ── Paths ─────────────────────────────────────────────────────────────────
    data_dir: Path = Field(default=Path("data"))
    results_dir: Path = Field(default=Path("results"))
    sp500_universe_file: Path = Field(default=Path("configs/sp500_ciks.csv"))
    ff_factors_url: str = Field(
        default=(
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
            "ftp/F-F_Research_Data_Factors_daily_CSV.zip"
        )
    )

    # ── Backtest ──────────────────────────────────────────────────────────────
    backtest_start_date: str = Field(default="2015-01-01")
    backtest_end_date: str = Field(default="2024-12-31")
    signal_holding_period_days: int = Field(default=63, ge=1)  # ~1 quarter
    long_short_quantile: float = Field(default=0.2, gt=0.0, lt=0.5)
    transaction_cost_bps: float = Field(default=10.0, ge=0.0)  # basis points

    # ── Parallel Processing ───────────────────────────────────────────────────
    max_workers: int = Field(default=4, ge=1, le=32)
    batch_size: int = Field(default=10, ge=1)

    @field_validator("anthropic_api_key", mode="before")
    @classmethod
    def _load_anthropic_key(cls, v: str) -> str:
        """Fall back to ANTHROPIC_API_KEY if prefixed version is not set."""
        import os

        return v or os.getenv("ANTHROPIC_API_KEY", "")

    @field_validator("cache_dir", "data_dir", "results_dir", mode="after")
    @classmethod
    def _ensure_dir_exists(cls, v: Path) -> Path:
        """Create directories on first access."""
        v.mkdir(parents=True, exist_ok=True)
        return v


# Module-level singleton – import and use directly.
settings = Settings()
