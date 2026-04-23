"""Signal extraction sub-package.

Exports all signal extractors for convenient top-level imports.

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from edgar_alpha.signals.base import BaseSignalExtractor, SignalResult
from edgar_alpha.signals.baseline_signal import (
    LoughranMcDonaldSignalExtractor,
    TFIDFSignalExtractor,
)
from edgar_alpha.signals.llm_signal import LLMSignalExtractor

__all__ = [
    "BaseSignalExtractor",
    "SignalResult",
    "LLMSignalExtractor",
    "LoughranMcDonaldSignalExtractor",
    "TFIDFSignalExtractor",
]
