"""Structured logging configuration for edgar_alpha.

Provides a pre-configured loguru Logger with JSON-compatible structured output
suitable for both development (human-readable) and production (JSON) modes.

Typical usage::

    from edgar_alpha.utils.logging import get_logger
    logger = get_logger(__name__)
    logger.info("Processing filing", ticker="AAPL", form="10-K")

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from typing import Any

from loguru import logger as _root_logger

from edgar_alpha.config import settings

_CONFIGURED = False


def _configure_logger() -> None:
    """Apply global loguru configuration (idempotent)."""
    global _CONFIGURED  # noqa: PLW0603
    if _CONFIGURED:
        return

    _root_logger.remove()
    _root_logger.add(
        sys.stderr,
        level=settings.log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
        backtrace=True,
        diagnose=True,
    )
    _root_logger.add(
        settings.results_dir / "edgar_alpha.log",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}",
        rotation="50 MB",
        retention="30 days",
        compression="gz",
        enqueue=True,
    )
    _CONFIGURED = True


@lru_cache(maxsize=256)
def get_logger(name: str) -> Any:
    """Return a named loguru logger bound with module context.

    Args:
        name: Module ``__name__`` used to bind the logger.

    Returns:
        A loguru logger instance bound with the given name.

    Example::

        logger = get_logger(__name__)
        logger.info("Starting pipeline")
    """
    _configure_logger()
    return _root_logger.bind(module=name)
