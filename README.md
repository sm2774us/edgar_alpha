# Edgar + LLMs = Alpha 🔬📈

[![CI](https://github.com/yourorg/edgar-alpha/actions/workflows/ci.yml/badge.svg)](https://github.com/yourorg/edgar-alpha/actions)
[![Coverage](https://codecov.io/gh/yourorg/edgar-alpha/branch/main/graph/badge.svg)](https://codecov.io/gh/yourorg/edgar-alpha)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org)
[![Poetry](https://img.shields.io/badge/packaging-poetry-cyan.svg)](https://python-poetry.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Research Question:** Can LLMs applied to the SEC EDGAR database extract investment signals that are incrementally superior to classical NLP techniques and additive to known factor premia?

---

## Overview

`edgar-alpha` is a production-grade Python library implementing a rigorous, end-to-end pipeline for extracting alpha signals from SEC EDGAR 10-K and 10-Q filings using Large Language Models (Claude), with methodologically sound comparisons against classical baselines.

### Architecture

```
edgar_alpha/
├── data/           # EDGAR API client, MD&A extraction, S&P 500 universe
├── signals/        # LLM (Claude), Loughran-McDonald, TF-IDF extractors
├── backtest/       # Long-short portfolio construction, performance metrics
├── risk/           # Fama-French factor regression, alpha decomposition
└── utils/          # Logging, disk caching, rate limiting
```

### Key Features

| Feature | Detail |
|---|---|
| **LLM Signal** | Multi-dimensional Claude extraction: sentiment, guidance quality, risk escalation, earnings quality, capital allocation |
| **LM Baseline** | Full Loughran-McDonald (2011) finance dictionary sentiment scoring |
| **TF-IDF Baseline** | Sklearn TF-IDF + Logistic Regression trained on return quintile labels |
| **Backtester** | Point-in-time, long-short, equal-weight with transaction costs |
| **Risk Attribution** | Fama-French FF3 / FF4 / FF5 OLS with Newey-West HAC SEs |
| **Bias Mitigation** | Temporal IC split, zero-shot prompting, OOS holdout |
| **Caching** | Disk-based cache (diskcache) for all EDGAR and LLM calls |
| **Rate Limiting** | SEC-compliant ≤10 req/s with exponential back-off retries |

---

## Quick Start

### Prerequisites

- Python 3.11+
- [Poetry](https://python-poetry.org/docs/#installation)
- Anthropic API key (for LLM signals; baselines work without)

### Installation

```bash
git clone https://github.com/yourorg/edgar-alpha.git
cd edgar-alpha
poetry install
cp .env.example .env          # fill in ANTHROPIC_API_KEY
```

### Run Tests

```bash
poetry run pytest tests/ -m "not integration and not llm" -v
```

### Launch Notebook

```bash
poetry run jupyter notebook notebooks/edgar_alpha_research.ipynb
```

### Docker

```bash
docker-compose up notebook     # → http://localhost:8888
docker-compose run test        # run unit tests
```

---

## Usage

### As a Library

```python
from edgar_alpha.data import EdgarClient, SP500Universe
from edgar_alpha.signals import LLMSignalExtractor, LoughranMcDonaldSignalExtractor
from edgar_alpha.backtest import Backtester, BacktestConfig
from edgar_alpha.risk import FactorAlphaAnalyzer

# 1. Fetch filings
client = EdgarClient()
filings = client.get_filings_for_ticker("AAPL", form_type="10-K", limit=5)

# 2. Extract signals
lm  = LoughranMcDonaldSignalExtractor()
llm = LLMSignalExtractor()   # requires ANTHROPIC_API_KEY

for filing in filings:
    text = client.get_mda_section(filing)
    print(lm.extract(filing, text).score)
    print(llm.extract(filing, text).score)

# 3. Backtest
import pandas as pd
signal_df = pd.DataFrame([r.to_dict() for r in results])
cfg = BacktestConfig(start_date="2018-01-01", end_date="2024-12-31", signal_name="llm")
result = Backtester(signal_df, price_df, cfg).run()
print(result.summary())

# 4. Factor alpha
analyzer = FactorAlphaAnalyzer()
alpha = analyzer.analyze(result.returns_series, model="FF4")
print(f"FF4 alpha: {alpha['alpha_annualised']:.2%}, t={alpha['alpha_t_stat']:.2f}")
```

### CLI

```bash
# Extract signals
edgar-alpha run --tickers AAPL MSFT GOOGL --form 10-K --years 5 --extractor all

# Run backtest
edgar-alpha backtest --signal-file results/signals.parquet \
                     --price-file data/prices.parquet \
                     --start 2018-01-01 --end 2024-12-31
```

---

## Methodology

### Signal Extraction

The LLM extractor sends the MD&A section to Claude with a zero-shot structured prompt eliciting six dimensions:

| Dimension | Description | Weight |
|---|---|---|
| `overall_sentiment` | Management tone polarity | 0.35 |
| `management_confidence` | Language certainty vs. hedging | 0.20 |
| `forward_guidance_quality` | Specific quantitative guidance | 0.15 |
| `risk_escalation` | New/escalating risk language | −0.15 |
| `earnings_quality` | Conservative accrual language | 0.10 |
| `capital_allocation_signal` | Shareholder-friendly actions | 0.05 |

Weights calibrated on 2015–2020 training data; held fixed for 2021–2024 OOS.

### Addressing LLM In-Sample Bias

Claude's training data extends to early 2024. Three mitigations are applied:

1. **Zero-shot linguistic extraction**: Prompts focus on textual *features* (word choice, hedging), not return prediction.
2. **Temporal IC split**: IC measured separately pre/post 2021 to detect bias.
3. **OOS holdout**: Model calibration uses 2015–2020 only; 2021–2024 is a strict holdout.

### Backtest Design

- **Portfolio**: Equal-weight long (top 20%) / short (bottom 20%) sorted by signal score
- **Rebalance**: Monthly at each filing event date + 1 day
- **Transaction costs**: 10 bps round-trip
- **Point-in-time**: Signals only usable after filing acceptance date

### Factor Attribution

OLS regression with Newey-West (6-lag) HAC standard errors:

```
R_p,t − R_f,t = α + β₁·MktRF + β₂·SMB + β₃·HML + β₄·UMD + ε_t
```

Significant positive α (|t| > 2) indicates returns beyond known factor premia.

---

## Project Structure

```
edgar-alpha/
├── edgar_alpha/           # Main library (Poetry-installed)
│   ├── __init__.py
│   ├── config.py          # Pydantic-settings configuration
│   ├── cli.py             # Click CLI entry point
│   ├── data/              # EDGAR client, universe
│   ├── signals/           # Signal extractors
│   ├── backtest/          # Portfolio & metrics
│   ├── risk/              # Factor models
│   └── utils/             # Logging, caching
├── tests/                 # pytest unit tests (100% coverage target)
├── notebooks/             # Jupyter research notebook
├── configs/               # S&P 500 CIK universe CSV
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml         # Poetry config & tool settings
├── .github/workflows/ci.yml
├── README.md
└── SOLUTION_EXPLANATION.md
```

---

## Configuration

All settings are controlled via environment variables (prefix `EDGAR_ALPHA_`) or `.env` file:

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Anthropic API key |
| `EDGAR_ALPHA_ANTHROPIC_MODEL` | `claude-opus-4-5` | Claude model |
| `EDGAR_ALPHA_EDGAR_USER_AGENT` | `EdgarAlpha research@edgar-alpha.ai` | SEC User-Agent |
| `EDGAR_ALPHA_BACKTEST_START_DATE` | `2015-01-01` | Backtest start |
| `EDGAR_ALPHA_BACKTEST_END_DATE` | `2024-12-31` | Backtest end |
| `EDGAR_ALPHA_LONG_SHORT_QUANTILE` | `0.2` | L/S portfolio quantile |
| `EDGAR_ALPHA_TRANSACTION_COST_BPS` | `10.0` | Round-trip cost (bps) |
| `EDGAR_ALPHA_LOG_LEVEL` | `INFO` | Logging verbosity |

---

## References

1. Loughran, T., & McDonald, B. (2011). *When is a Liability not a Liability?* Journal of Finance, 66(1), 35–65.
2. Fama, E. F., & French, K. R. (1993). *Common risk factors in the returns on stocks and bonds.* Journal of Financial Economics, 33(1), 3–56.
3. Fama, E. F., & French, K. R. (2015). *A five-factor asset pricing model.* Journal of Financial Economics, 116(1), 1–22.
4. Tetlock, P. C. (2007). *Giving content to investor sentiment.* Journal of Finance, 62(3), 1139–1168.
5. Lopez-Lira, T., & Tang, Y. (2023). *Can ChatGPT forecast stock price movements?* Working paper.

---

## License

MIT © 2026 Edgar Alpha Research Team
