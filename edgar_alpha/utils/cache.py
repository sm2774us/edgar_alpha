"""Disk-based caching utilities for EDGAR API responses.

Uses ``diskcache`` for thread-safe, persistent caching to avoid redundant
network requests during iterative research workflows.

Typical usage::

    from edgar_alpha.utils.cache import get_cache, cached
    cache = get_cache()
    cache.set("my_key", {"data": 123}, expire=3600)
    value = cache.get("my_key")

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Callable
from typing import Any, TypeVar

import diskcache

from edgar_alpha.config import settings
from edgar_alpha.utils.logging import get_logger

logger = get_logger(__name__)
F = TypeVar("F", bound=Callable[..., Any])

_cache_instance: diskcache.Cache | None = None


def get_cache() -> diskcache.Cache:
    """Return (or create) the module-level disk cache singleton.

    Returns:
        A ``diskcache.Cache`` instance pointing at ``settings.cache_dir``.
    """
    global _cache_instance  # noqa: PLW0603
    if _cache_instance is None:
        _cache_instance = diskcache.Cache(
            directory=str(settings.cache_dir),
            size_limit=int(2e9),  # 2 GB
            disk_min_file_size=2**16,
        )
        logger.debug("Cache initialised", directory=str(settings.cache_dir))
    return _cache_instance


def make_cache_key(*args: Any, **kwargs: Any) -> str:
    """Deterministically hash positional and keyword arguments into a cache key.

    Args:
        *args: Positional arguments to include in the key.
        **kwargs: Keyword arguments to include in the key.

    Returns:
        A 64-character hex SHA-256 digest string.
    """
    payload = json.dumps({"args": list(args), "kwargs": kwargs}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def cached(ttl: int | None = None) -> Callable[[F], F]:
    """Decorator that caches the return value of a function to disk.

    Args:
        ttl: Cache time-to-live in seconds. Defaults to ``settings.cache_ttl_seconds``.

    Returns:
        A decorator that wraps the target function with caching.

    Example::

        @cached(ttl=3600)
        def fetch_filing(cik: str, accession: str) -> dict:
            ...
    """
    _ttl = ttl if ttl is not None else settings.cache_ttl_seconds

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            cache = get_cache()
            key = f"{func.__module__}.{func.__qualname__}:{make_cache_key(*args, **kwargs)}"
            result = cache.get(key)
            if result is not diskcache.ENOVAL and result is not None:
                logger.debug("Cache hit", func=func.__qualname__)
                return result
            result = func(*args, **kwargs)
            cache.set(key, result, expire=_ttl)
            logger.debug("Cache miss – stored", func=func.__qualname__)
            return result

        return wrapper  # type: ignore[return-value]

    return decorator
