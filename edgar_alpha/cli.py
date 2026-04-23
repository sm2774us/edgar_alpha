"""Command-line interface for the edgar_alpha pipeline.

Provides sub-commands for running the full signal extraction and backtest pipeline.

Usage::

    edgar-alpha run --tickers AAPL MSFT --form 10-K --years 5
    edgar-alpha backtest --signal-file signals.parquet

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    """Entry point for the ``edgar-alpha`` CLI command."""
    parser = argparse.ArgumentParser(
        prog="edgar-alpha",
        description="LLM-powered alpha signal extraction from SEC EDGAR filings.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- run sub-command ------------------------------------------------------
    run_p = sub.add_parser("run", help="Extract signals for a list of tickers")
    run_p.add_argument("--tickers", nargs="+", required=True, help="Ticker symbols")
    run_p.add_argument("--form", default="10-K", help="SEC form type (default: 10-K)")
    run_p.add_argument("--years", type=int, default=5, help="Years of history (default: 5)")
    run_p.add_argument("--extractor", choices=["llm", "lm", "tfidf", "all"], default="all")
    run_p.add_argument("--out", default="results/signals.parquet", help="Output path")

    # -- backtest sub-command --------------------------------------------------
    bt_p = sub.add_parser("backtest", help="Run backtest on pre-computed signals")
    bt_p.add_argument("--signal-file", required=True, help="Path to signals parquet file")
    bt_p.add_argument("--price-file", required=True, help="Path to price parquet file")
    bt_p.add_argument("--start", default="2015-01-01")
    bt_p.add_argument("--end", default="2024-12-31")
    bt_p.add_argument("--holding-days", type=int, default=63)

    args = parser.parse_args()

    if args.command == "run":
        _run_extraction(args)
    elif args.command == "backtest":
        _run_backtest(args)


def _run_extraction(args: argparse.Namespace) -> None:
    """Execute the signal extraction pipeline."""
    from pathlib import Path
    import pandas as pd
    from edgar_alpha.data import EdgarClient
    from edgar_alpha.signals import LLMSignalExtractor, LoughranMcDonaldSignalExtractor
    from edgar_alpha.utils.logging import get_logger

    logger = get_logger(__name__)
    client = EdgarClient()
    extractors = []

    if args.extractor in ("llm", "all"):
        extractors.append(LLMSignalExtractor())
    if args.extractor in ("lm", "all"):
        extractors.append(LoughranMcDonaldSignalExtractor())

    all_results = []
    start_date = f"{2025 - args.years}-01-01"

    for ticker in args.tickers:
        try:
            filings = client.get_filings_for_ticker(ticker, form_type=args.form,
                                                     limit=args.years * 2, start_date=start_date)
            logger.info("Processing ticker", ticker=ticker, n_filings=len(filings))
            for filing in filings:
                text = client.get_mda_section(filing)
                for extractor in extractors:
                    result = extractor.extract(filing, text)
                    all_results.append(result.to_dict())
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed", ticker=ticker, error=str(exc))

    if all_results:
        df = pd.DataFrame(all_results)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        print(f"Saved {len(df)} signal rows → {out}")
    else:
        print("No signals extracted.", file=sys.stderr)
        sys.exit(1)


def _run_backtest(args: argparse.Namespace) -> None:
    """Execute the backtest pipeline."""
    import pandas as pd
    from edgar_alpha.backtest import Backtester, BacktestConfig

    signals = pd.read_parquet(args.signal_file)
    prices = pd.read_parquet(args.price_file)

    for signal_name in signals["signal_name"].unique():
        sub = signals[signals["signal_name"] == signal_name]
        cfg = BacktestConfig(
            start_date=args.start, end_date=args.end,
            holding_period_days=args.holding_days, signal_name=signal_name,
        )
        result = Backtester(sub, prices, cfg).run()
        print(result.summary())


if __name__ == "__main__":
    main()
