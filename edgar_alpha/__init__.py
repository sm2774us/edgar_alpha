"""edgar_alpha: LLM-powered alpha signal extraction from SEC EDGAR filings.

This package implements a rigorous, end-to-end pipeline for extracting
investment signals from SEC EDGAR filings using Large Language Models (LLMs),
with methodological comparisons against classical NLP baselines.

Architecture:
    edgar_alpha/
    ├── data/          - EDGAR API client, filing parsers, universe management
    ├── signals/       - LLM, FinBERT, TF-IDF, Loughran-McDonald signal extractors
    ├── backtest/      - Portfolio construction, performance metrics, factor models
    ├── risk/          - Fama-French factor loading, risk decomposition
    └── utils/         - Logging, caching, rate limiting, config management

Example:
    >>> from edgar_alpha.data import EdgarClient
    >>> from edgar_alpha.signals import LLMSignalExtractor
    >>> from edgar_alpha.backtest import Backtester
    >>>
    >>> client = EdgarClient()
    >>> filings = client.get_filings("AAPL", form_type="10-K", years=5)
    >>> extractor = LLMSignalExtractor()
    >>> signals = extractor.extract(filings)
    >>> backtester = Backtester(signals)
    >>> results = backtester.run()
    >>> results.summary()

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("edgar-alpha")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.0-dev"

__author__ = "Edgar Alpha Research Team"
__email__ = "research@edgar-alpha.ai"
__license__ = "MIT"

__all__ = [
    "__version__",
    "__author__",
    "__email__",
    "__license__",
]
