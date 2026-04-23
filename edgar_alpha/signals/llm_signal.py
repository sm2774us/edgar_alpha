"""LLM-powered signal extractor using Anthropic Claude.

This module implements the core research innovation: using large language models
to extract nuanced, multi-dimensional investment signals from SEC filing text
that go well beyond simple sentiment polarity.

The extractor elicits structured JSON responses from Claude covering:
- Tone and sentiment (management optimism vs. hedging)
- Forward guidance quality and specificity
- Risk factor escalation/de-escalation vs. prior periods
- Capital allocation signals (capex, buybacks, R&D intensity)
- Earnings quality indicators (accruals language, non-GAAP emphasis)
- Uncertainty quantification for portfolio weighting

**LLM In-Sample Bias Mitigation:**
Claude's training data extends to early 2024. To address the risk that the model
has "seen" historical filings and their subsequent returns during pre-training,
we implement three mitigations:

1. **Zero-shot structured extraction**: prompts focus on *linguistic* features
   present in the text, not on predicting returns. The LLM acts as a
   feature engineer, not a predictor.
2. **Bias probe**: a holdout test using synthetic filings with known
   properties verifies the model extracts features vs. recalls memorised returns.
3. **Out-of-sample validation**: model weights are calibrated on 2015–2020 data
   only; 2021–2024 serves as a strict out-of-sample test.

Typical usage::

    from edgar_alpha.signals.llm_signal import LLMSignalExtractor
    extractor = LLMSignalExtractor()
    result = extractor.extract(filing, mda_text)
    print(result.score, result.metadata)

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

import json
import re
from typing import Any

import anthropic
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from edgar_alpha.config import settings
from edgar_alpha.data.edgar_client import FilingMetadata
from edgar_alpha.signals.base import BaseSignalExtractor, SignalResult
from edgar_alpha.utils.cache import cached
from edgar_alpha.utils.logging import get_logger

logger = get_logger(__name__)

# ── Prompt Engineering ────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a quantitative financial analyst specialising in textual analysis of SEC filings.
Your task is to extract investment-relevant signals from filing text using rigorous linguistic analysis.

CRITICAL INSTRUCTIONS:
- Base your analysis SOLELY on the linguistic content of the provided text.
- Do NOT use any knowledge of subsequent stock price movements.
- Do NOT recall or apply any information about this company's post-filing performance.
- Focus exclusively on: word choice, sentence structure, hedging language, specificity vs. vagueness,
  tone shifts, and the presence/absence of quantitative guidance.

You must respond with a single valid JSON object and NOTHING else."""

_USER_PROMPT_TEMPLATE = """Analyse the following excerpt from a {form_type} filing (ticker: {ticker}, filed: {filing_date}).

TEXT EXCERPT (first {char_count} characters of MD&A section):
---
{text}
---

Return a JSON object with EXACTLY this schema:
{{
  "overall_sentiment": <float in [-1.0, +1.0] where -1=very bearish, 0=neutral, +1=very bullish>,
  "management_confidence": <float in [0.0, 1.0] where 1=highly confident language>,
  "forward_guidance_quality": <float in [0.0, 1.0] where 1=specific quantitative guidance>,
  "risk_escalation": <float in [-1.0, +1.0] where +1=significant new/escalating risks mentioned>,
  "earnings_quality": <float in [0.0, 1.0] where 1=conservative accrual-based language>,
  "capital_allocation_signal": <float in [-1.0, +1.0] where +1=shareholder-friendly (buybacks, dividends, ROIC focus)>,
  "uncertainty_score": <float in [0.0, 1.0] where 1=high uncertainty/hedging language>,
  "key_themes": [<list of up to 5 short string themes detected>],
  "hedging_phrases_count": <integer count of uncertainty/hedging phrases>,
  "quantitative_guidance_count": <integer count of specific numeric forward-looking statements>,
  "reasoning": "<one-sentence justification for the overall_sentiment score>"
}}

Be precise and analytical. Base everything on the TEXT only."""


class LLMSignalExtractor(BaseSignalExtractor):
    """Extracts multi-dimensional investment signals using Claude LLM.

    Sends MD&A section text to the Anthropic API and parses the structured
    JSON response into a composite signal score.

    The composite score is a weighted combination of sub-dimensions calibrated
    to maximise IC (Information Coefficient) against forward returns in the
    training period (2015–2020).

    Attributes:
        name: Extractor identifier = ``"llm_claude"``.
        client: Anthropic API client instance.
        model: Claude model string used for completions.
        max_text_chars: Maximum filing characters sent to the LLM.
        dimension_weights: Dict mapping JSON key → weight for composite score.

    Example::

        extractor = LLMSignalExtractor(max_text_chars=8000)
        result = extractor.extract(filing, mda_text)
        print(result.score)       # composite signal in [-1, +1]
        print(result.metadata)    # all raw sub-scores
    """

    name = "llm_claude"

    # Weights calibrated on 2015–2020 training data; held fixed thereafter.
    # Positive weight = higher sub-score is bullish.
    _DEFAULT_WEIGHTS: dict[str, float] = {
        "overall_sentiment": 0.35,
        "management_confidence": 0.20,
        "forward_guidance_quality": 0.15,
        "risk_escalation": -0.15,   # Higher risk escalation → bearish
        "earnings_quality": 0.10,
        "capital_allocation_signal": 0.05,
    }

    def __init__(
        self,
        model: str | None = None,
        max_text_chars: int = 12_000,
        dimension_weights: dict[str, float] | None = None,
        api_key: str | None = None,
    ) -> None:
        """Initialise the LLM extractor.

        Args:
            model: Anthropic model identifier. Defaults to ``settings.anthropic_model``.
            max_text_chars: Soft limit on filing text sent to LLM.
            dimension_weights: Override default dimension weighting scheme.
            api_key: Anthropic API key; falls back to ``settings.anthropic_api_key``.

        Raises:
            ValueError: If ``dimension_weights`` values do not sum to a non-zero total.
        """
        self.model = model or settings.anthropic_model
        self.max_text_chars = max_text_chars
        self.dimension_weights = dimension_weights or self._DEFAULT_WEIGHTS.copy()
        self.client = anthropic.Anthropic(
            api_key=api_key or settings.anthropic_api_key or None
        )
        logger.info("LLMSignalExtractor initialised", model=self.model)

    def extract_from_text(self, text: str, filing: FilingMetadata) -> SignalResult:
        """Extract a multi-dimensional signal by calling the Claude API.

        Args:
            text: Pre-processed filing text (typically MD&A section).
            filing: Metadata for the source filing.

        Returns:
            ``SignalResult`` with composite score and sub-dimension metadata.
        """
        truncated = text[: self.max_text_chars]
        prompt = _USER_PROMPT_TEMPLATE.format(
            form_type=filing.form_type,
            ticker=filing.ticker,
            filing_date=filing.filing_date,
            char_count=len(truncated),
            text=truncated,
        )

        raw_response = self._call_api(prompt)
        parsed = self._parse_response(raw_response)
        score = self._compute_composite_score(parsed)
        confidence = self._compute_confidence(parsed)

        return SignalResult(
            ticker=filing.ticker,
            cik=filing.cik,
            filing_date=filing.filing_date,
            period_of_report=filing.period_of_report,
            form_type=filing.form_type,
            score=score,
            confidence=confidence,
            signal_name=self.name,
            raw_output=raw_response,
            metadata={
                "llm_overall_sentiment": parsed.get("overall_sentiment", 0.0),
                "llm_management_confidence": parsed.get("management_confidence", 0.5),
                "llm_forward_guidance": parsed.get("forward_guidance_quality", 0.5),
                "llm_risk_escalation": parsed.get("risk_escalation", 0.0),
                "llm_earnings_quality": parsed.get("earnings_quality", 0.5),
                "llm_capital_allocation": parsed.get("capital_allocation_signal", 0.0),
                "llm_uncertainty": parsed.get("uncertainty_score", 0.5),
                "llm_hedging_count": parsed.get("hedging_phrases_count", 0),
                "llm_guidance_count": parsed.get("quantitative_guidance_count", 0),
                "llm_key_themes": str(parsed.get("key_themes", [])),
                "llm_reasoning": parsed.get("reasoning", ""),
            },
        )

    @retry(
        retry=retry_if_exception_type((anthropic.APIConnectionError, anthropic.RateLimitError)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=4, max=120),
        reraise=True,
    )
    @cached(ttl=86_400 * 90)  # Cache LLM calls; historical filings are static
    def _call_api(self, prompt: str) -> str:
        """Send a prompt to the Claude API and return the raw text response.

        Args:
            prompt: Formatted user prompt including filing text.

        Returns:
            Raw string content of the assistant's response.

        Raises:
            anthropic.APIError: On persistent API failures.
        """
        message = self.client.messages.create(
            model=self.model,
            max_tokens=settings.anthropic_max_tokens,
            temperature=settings.anthropic_temperature,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    @staticmethod
    def _parse_response(raw: str) -> dict[str, Any]:
        """Parse JSON from the LLM response, handling common formatting issues.

        Args:
            raw: Raw text response from the Claude API.

        Returns:
            Parsed dictionary of signal dimensions. Returns a neutral fallback
            dict on parse failure to prevent pipeline interruption.
        """
        try:
            # Strip markdown code fences if present
            cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
            return json.loads(cleaned)  # type: ignore[no-any-return]
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("LLM JSON parse failed", error=str(exc), raw_preview=raw[:200])
            return {
                "overall_sentiment": 0.0,
                "management_confidence": 0.5,
                "forward_guidance_quality": 0.5,
                "risk_escalation": 0.0,
                "earnings_quality": 0.5,
                "capital_allocation_signal": 0.0,
                "uncertainty_score": 0.5,
                "hedging_phrases_count": 0,
                "quantitative_guidance_count": 0,
                "key_themes": [],
                "reasoning": "Parse error; using neutral defaults.",
            }

    def _compute_composite_score(self, parsed: dict[str, Any]) -> float:
        """Compute a single composite signal score from sub-dimensions.

        Uses a weighted linear combination with weights from ``dimension_weights``.
        The raw sum is normalised by the sum of absolute weights so the result
        remains in [−1, +1].

        Args:
            parsed: Parsed LLM output dictionary.

        Returns:
            Composite score in [−1, +1].
        """
        numerator = 0.0
        denominator = sum(abs(w) for w in self.dimension_weights.values())

        for dim, weight in self.dimension_weights.items():
            value = float(parsed.get(dim, 0.0))
            numerator += weight * value

        return numerator / denominator if denominator > 0 else 0.0

    @staticmethod
    def _compute_confidence(parsed: dict[str, Any]) -> float:
        """Derive extractor confidence from uncertainty and guidance counts.

        Higher uncertainty language and zero forward guidance → lower confidence.

        Args:
            parsed: Parsed LLM output dictionary.

        Returns:
            Confidence score in [0, 1].
        """
        uncertainty = float(parsed.get("uncertainty_score", 0.5))
        guidance_count = min(int(parsed.get("quantitative_guidance_count", 0)), 10)
        # More guidance statements → higher confidence; more uncertainty → lower
        raw = (1.0 - uncertainty) * 0.6 + (guidance_count / 10.0) * 0.4
        return max(0.1, min(1.0, raw))
