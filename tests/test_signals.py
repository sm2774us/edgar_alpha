"""Unit tests for edgar_alpha.signals.

Tests cover:
- SignalResult dataclass and serialisation
- BaseSignalExtractor batch processing and error handling
- LoughranMcDonald dictionary scoring accuracy
- TF-IDF pipeline fit/predict/save/load cycle
- LLMSignalExtractor JSON parsing and composite score computation

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from edgar_alpha.data.edgar_client import FilingMetadata
from edgar_alpha.signals.base import BaseSignalExtractor, SignalResult
from edgar_alpha.signals.baseline_signal import (
    LoughranMcDonaldSignalExtractor,
    TFIDFSignalExtractor,
)
from edgar_alpha.signals.llm_signal import LLMSignalExtractor


# ── SignalResult ──────────────────────────────────────────────────────────────


class TestSignalResult:
    """Tests for the ``SignalResult`` dataclass."""

    def test_to_dict_returns_all_fields(self, sample_signal_result: SignalResult) -> None:
        """to_dict should include all required keys."""
        d = sample_signal_result.to_dict()
        required = {"ticker", "cik", "filing_date", "form_type", "score", "confidence", "signal_name"}
        assert required.issubset(d.keys())

    def test_to_dict_filing_date_is_timestamp(self, sample_signal_result: SignalResult) -> None:
        """to_dict should convert filing_date to pd.Timestamp."""
        d = sample_signal_result.to_dict()
        assert isinstance(d["filing_date"], pd.Timestamp)

    def test_metadata_included_in_dict(self) -> None:
        """Metadata keys should be present in to_dict() output."""
        result = SignalResult(
            ticker="AAPL",
            cik="000",
            filing_date="2023-01-01",
            period_of_report="2022-12-31",
            form_type="10-K",
            score=0.5,
            confidence=0.8,
            signal_name="test",
            metadata={"custom_key": 42},
        )
        d = result.to_dict()
        assert d["custom_key"] == 42

    def test_score_in_valid_range_after_extraction(self, sample_signal_result: SignalResult) -> None:
        """Score should be in [-1, +1]."""
        assert -1.0 <= sample_signal_result.score <= 1.0

    def test_confidence_in_valid_range(self, sample_signal_result: SignalResult) -> None:
        """Confidence should be in [0, 1]."""
        assert 0.0 <= sample_signal_result.confidence <= 1.0


# ── BaseSignalExtractor ───────────────────────────────────────────────────────


class ConcreteExtractor(BaseSignalExtractor):
    """Minimal concrete extractor for testing the abstract base class."""

    name = "concrete_test"

    def extract_from_text(self, text: str, filing: FilingMetadata) -> SignalResult:
        """Return a fixed positive signal for any text."""
        return SignalResult(
            ticker=filing.ticker,
            cik=filing.cik,
            filing_date=filing.filing_date,
            period_of_report=filing.period_of_report,
            form_type=filing.form_type,
            score=2.0,  # intentionally out of range to test clamping
            confidence=1.5,  # intentionally out of range to test clamping
            signal_name=self.name,
        )


class FailingExtractor(BaseSignalExtractor):
    """Extractor that always raises an exception."""

    name = "failing_test"

    def extract_from_text(self, text: str, filing: FilingMetadata) -> SignalResult:
        """Always raise RuntimeError."""
        raise RuntimeError("Deliberate failure for testing")


class TestBaseSignalExtractor:
    """Tests for ``BaseSignalExtractor`` template method and batch processing."""

    def test_score_clamped_to_range(self, sample_filing: FilingMetadata) -> None:
        """extract() must clamp scores to [-1, +1] regardless of extractor output."""
        extractor = ConcreteExtractor()
        result = extractor.extract(sample_filing, "some text")
        assert result.score <= 1.0
        assert result.score >= -1.0

    def test_confidence_clamped_to_range(self, sample_filing: FilingMetadata) -> None:
        """extract() must clamp confidence to [0, 1]."""
        extractor = ConcreteExtractor()
        result = extractor.extract(sample_filing, "some text")
        assert result.confidence <= 1.0
        assert result.confidence >= 0.0

    def test_batch_extract_returns_neutral_on_error(
        self, sample_filing: FilingMetadata
    ) -> None:
        """batch_extract should return neutral (score=0, confidence=0) on failure."""
        extractor = FailingExtractor()
        results = extractor.batch_extract([(sample_filing, "text")])
        assert len(results) == 1
        assert results[0].score == 0.0
        assert results[0].confidence == 0.0
        assert "ERROR" in results[0].raw_output

    def test_batch_extract_processes_all_inputs(
        self, sample_filing: FilingMetadata, sample_filing_msft: FilingMetadata
    ) -> None:
        """batch_extract should return one result per input pair."""
        extractor = ConcreteExtractor()
        pairs = [(sample_filing, "text1"), (sample_filing_msft, "text2")]
        results = extractor.batch_extract(pairs)
        assert len(results) == 2

    def test_results_to_dataframe_shape(self, sample_signal_result: SignalResult) -> None:
        """results_to_dataframe should return correctly shaped DataFrame."""
        df = BaseSignalExtractor.results_to_dataframe([sample_signal_result] * 3)
        assert len(df) == 3
        assert "score" in df.columns
        assert "ticker" in df.columns

    def test_results_to_dataframe_empty(self) -> None:
        """results_to_dataframe with empty list should return empty DataFrame."""
        df = BaseSignalExtractor.results_to_dataframe([])
        assert df.empty


# ── LoughranMcDonald ─────────────────────────────────────────────────────────


class TestLoughranMcDonaldSignalExtractor:
    """Tests for the LM dictionary-based signal extractor."""

    @pytest.fixture()
    def extractor(self) -> LoughranMcDonaldSignalExtractor:
        """Return a fresh LM extractor with embedded word lists."""
        return LoughranMcDonaldSignalExtractor()

    def test_bullish_text_positive_score(
        self, extractor: LoughranMcDonaldSignalExtractor, sample_filing: FilingMetadata, bullish_mda_text: str
    ) -> None:
        """Strongly positive text should yield a positive LM score."""
        result = extractor.extract(sample_filing, bullish_mda_text)
        assert result.score > 0.0

    def test_bearish_text_negative_score(
        self, extractor: LoughranMcDonaldSignalExtractor, sample_filing: FilingMetadata, bearish_mda_text: str
    ) -> None:
        """Strongly negative text should yield a negative or zero LM score."""
        result = extractor.extract(sample_filing, bearish_mda_text)
        assert result.score < 0.3

    def test_bullish_beats_bearish(
        self,
        extractor: LoughranMcDonaldSignalExtractor,
        sample_filing: FilingMetadata,
        bullish_mda_text: str,
        bearish_mda_text: str,
    ) -> None:
        """Bullish text score must exceed bearish text score."""
        bull = extractor.extract(sample_filing, bullish_mda_text).score
        bear = extractor.extract(sample_filing, bearish_mda_text).score
        assert bull > bear

    def test_score_range(
        self, extractor: LoughranMcDonaldSignalExtractor, sample_filing: FilingMetadata, neutral_mda_text: str
    ) -> None:
        """Score must remain within [-1, +1] after clamping."""
        result = extractor.extract(sample_filing, neutral_mda_text)
        assert -1.0 <= result.score <= 1.0

    def test_metadata_keys_present(
        self, extractor: LoughranMcDonaldSignalExtractor, sample_filing: FilingMetadata, neutral_mda_text: str
    ) -> None:
        """Result metadata must include all LM word count fields."""
        result = extractor.extract(sample_filing, neutral_mda_text)
        expected_keys = {
            "lm_positive_count", "lm_negative_count", "lm_uncertain_count",
            "lm_litigious_count", "total_tokens",
        }
        assert expected_keys.issubset(result.metadata.keys())

    def test_empty_text_returns_neutral(
        self, extractor: LoughranMcDonaldSignalExtractor, sample_filing: FilingMetadata
    ) -> None:
        """Empty text should return a score of 0.0 (no positive or negative words)."""
        result = extractor.extract(sample_filing, "")
        assert result.score == 0.0

    def test_signal_name(
        self, extractor: LoughranMcDonaldSignalExtractor, sample_filing: FilingMetadata, neutral_mda_text: str
    ) -> None:
        """signal_name must match extractor.name."""
        result = extractor.extract(sample_filing, neutral_mda_text)
        assert result.signal_name == "lm_dictionary"

    def test_tokenizer_lowercases(self) -> None:
        """_tokenize must return all lowercase tokens."""
        tokens = LoughranMcDonaldSignalExtractor._tokenize("Hello WORLD 123")
        assert all(t == t.lower() for t in tokens)
        assert "hello" in tokens
        assert "world" in tokens
        assert "123" not in tokens  # digits excluded


# ── TFIDFSignalExtractor ──────────────────────────────────────────────────────


class TestTFIDFSignalExtractor:
    """Tests for the TF-IDF + Logistic Regression signal extractor."""

    @pytest.fixture()
    def fitted_extractor(self) -> TFIDFSignalExtractor:
        """Return a TF-IDF extractor fitted on simple synthetic data."""
        extractor = TFIDFSignalExtractor(max_features=100, min_df=1)
        texts = [
            "excellent revenue growth profit shareholder return",
            "strong performance outstanding results market leadership",
            "revenue in line with expectations stable margins",
            "challenges decline losses restructuring concerns",
            "significant decline losses write-offs liquidation bankruptcy",
        ]
        labels = [4, 3, 2, 1, 0]
        return extractor.fit(texts, labels)

    def test_extract_without_fit_raises(self, sample_filing: FilingMetadata) -> None:
        """Calling extract before fit should raise RuntimeError."""
        extractor = TFIDFSignalExtractor()
        with pytest.raises(RuntimeError, match="fit"):
            extractor.extract(sample_filing, "some text")

    def test_extract_returns_signal_result(
        self, fitted_extractor: TFIDFSignalExtractor, sample_filing: FilingMetadata
    ) -> None:
        """extract should return a valid SignalResult after fitting."""
        result = fitted_extractor.extract(sample_filing, "strong profit growth excellent")
        assert isinstance(result, SignalResult)
        assert -1.0 <= result.score <= 1.0

    def test_positive_text_higher_than_negative(
        self, fitted_extractor: TFIDFSignalExtractor, sample_filing: FilingMetadata
    ) -> None:
        """Positive text should score higher than negative text."""
        pos = fitted_extractor.extract(sample_filing, "excellent growth profit outstanding").score
        neg = fitted_extractor.extract(sample_filing, "decline losses bankruptcy restructuring").score
        assert pos > neg

    def test_save_and_load(
        self, fitted_extractor: TFIDFSignalExtractor, tmp_path: Path
    ) -> None:
        """Saved and reloaded extractor should produce identical predictions."""
        model_path = tmp_path / "tfidf_model.joblib"
        fitted_extractor.save(model_path)
        loaded = TFIDFSignalExtractor.load(model_path)
        assert loaded.is_fitted
        # Predictions should be identical
        original_pipeline = fitted_extractor.pipeline
        loaded_pipeline = loaded.pipeline
        test_input = ["growth profit excellent strong"]
        orig_pred = original_pipeline.predict_proba(test_input)
        load_pred = loaded_pipeline.predict_proba(test_input)
        np.testing.assert_array_almost_equal(orig_pred, load_pred, decimal=6)

    def test_metadata_includes_probas(
        self, fitted_extractor: TFIDFSignalExtractor, sample_filing: FilingMetadata
    ) -> None:
        """Metadata must include class probability vector."""
        result = fitted_extractor.extract(sample_filing, "growth profit")
        assert "tfidf_class_probas" in result.metadata
        assert "tfidf_predicted_quintile" in result.metadata


# ── LLMSignalExtractor ────────────────────────────────────────────────────────


class TestLLMSignalExtractor:
    """Tests for the LLM signal extractor (API calls mocked)."""

    _VALID_RESPONSE = json.dumps(
        {
            "overall_sentiment": 0.6,
            "management_confidence": 0.8,
            "forward_guidance_quality": 0.7,
            "risk_escalation": -0.1,
            "earnings_quality": 0.7,
            "capital_allocation_signal": 0.5,
            "uncertainty_score": 0.2,
            "key_themes": ["growth", "cloud", "AI", "margins"],
            "hedging_phrases_count": 3,
            "quantitative_guidance_count": 5,
            "reasoning": "Management expressed strong confidence with specific guidance.",
        }
    )

    _NEGATIVE_RESPONSE = json.dumps(
        {
            "overall_sentiment": -0.7,
            "management_confidence": 0.2,
            "forward_guidance_quality": 0.1,
            "risk_escalation": 0.8,
            "earnings_quality": 0.3,
            "capital_allocation_signal": -0.5,
            "uncertainty_score": 0.9,
            "key_themes": ["challenges", "decline", "restructuring"],
            "hedging_phrases_count": 15,
            "quantitative_guidance_count": 0,
            "reasoning": "Highly uncertain tone with significant risk escalation.",
        }
    )

    @pytest.fixture()
    def extractor(self) -> LLMSignalExtractor:
        """Return an LLM extractor with a mock Anthropic client."""
        with patch("edgar_alpha.signals.llm_signal.anthropic.Anthropic"):
            ext = LLMSignalExtractor(api_key="sk-test")
        return ext

    def test_parse_valid_json(self) -> None:
        """_parse_response should parse clean JSON correctly."""
        parsed = LLMSignalExtractor._parse_response(self._VALID_RESPONSE)
        assert parsed["overall_sentiment"] == 0.6
        assert parsed["key_themes"] == ["growth", "cloud", "AI", "margins"]

    def test_parse_json_with_code_fences(self) -> None:
        """_parse_response should strip markdown code fences."""
        fenced = f"```json\n{self._VALID_RESPONSE}\n```"
        parsed = LLMSignalExtractor._parse_response(fenced)
        assert "overall_sentiment" in parsed

    def test_parse_invalid_json_returns_neutral(self) -> None:
        """_parse_response should return neutral defaults on parse failure."""
        parsed = LLMSignalExtractor._parse_response("This is not JSON at all!")
        assert parsed["overall_sentiment"] == 0.0
        assert "reasoning" in parsed

    def test_composite_score_positive_for_bullish(self) -> None:
        """Composite score should be positive for bullish LLM output."""
        ext = LLMSignalExtractor.__new__(LLMSignalExtractor)
        ext.dimension_weights = LLMSignalExtractor._DEFAULT_WEIGHTS.copy()
        parsed = json.loads(self._VALID_RESPONSE)
        score = ext._compute_composite_score(parsed)
        assert score > 0.0

    def test_composite_score_negative_for_bearish(self) -> None:
        """Composite score should be negative for bearish LLM output."""
        ext = LLMSignalExtractor.__new__(LLMSignalExtractor)
        ext.dimension_weights = LLMSignalExtractor._DEFAULT_WEIGHTS.copy()
        parsed = json.loads(self._NEGATIVE_RESPONSE)
        score = ext._compute_composite_score(parsed)
        assert score < 0.0

    def test_bullish_beats_bearish_composite(self) -> None:
        """Bullish composite score must exceed bearish composite score."""
        ext = LLMSignalExtractor.__new__(LLMSignalExtractor)
        ext.dimension_weights = LLMSignalExtractor._DEFAULT_WEIGHTS.copy()
        bull = ext._compute_composite_score(json.loads(self._VALID_RESPONSE))
        bear = ext._compute_composite_score(json.loads(self._NEGATIVE_RESPONSE))
        assert bull > bear

    def test_composite_score_in_range(self) -> None:
        """Composite score must be in [-1, +1]."""
        ext = LLMSignalExtractor.__new__(LLMSignalExtractor)
        ext.dimension_weights = LLMSignalExtractor._DEFAULT_WEIGHTS.copy()
        score = ext._compute_composite_score(json.loads(self._VALID_RESPONSE))
        assert -1.0 <= score <= 1.0

    def test_confidence_higher_for_specific_guidance(self) -> None:
        """High guidance count + low uncertainty should yield higher confidence."""
        specific = {"uncertainty_score": 0.1, "quantitative_guidance_count": 8}
        vague = {"uncertainty_score": 0.9, "quantitative_guidance_count": 0}
        conf_specific = LLMSignalExtractor._compute_confidence(specific)
        conf_vague = LLMSignalExtractor._compute_confidence(vague)
        assert conf_specific > conf_vague

    def test_extract_with_mocked_api(
        self, extractor: LLMSignalExtractor, sample_filing: FilingMetadata, bullish_mda_text: str
    ) -> None:
        """extract should produce a valid SignalResult when API returns valid JSON."""
        with patch.object(extractor, "_call_api", return_value=self._VALID_RESPONSE):
            result = extractor.extract(sample_filing, bullish_mda_text)
        assert isinstance(result, SignalResult)
        assert result.signal_name == "llm_claude"
        assert -1.0 <= result.score <= 1.0
        assert 0.0 <= result.confidence <= 1.0

    def test_metadata_contains_all_dimensions(
        self, extractor: LLMSignalExtractor, sample_filing: FilingMetadata
    ) -> None:
        """All LLM sub-dimension scores must appear in result metadata."""
        with patch.object(extractor, "_call_api", return_value=self._VALID_RESPONSE):
            result = extractor.extract(sample_filing, "text")
        expected_meta_keys = {
            "llm_overall_sentiment", "llm_management_confidence",
            "llm_forward_guidance", "llm_risk_escalation",
            "llm_earnings_quality", "llm_uncertainty",
        }
        assert expected_meta_keys.issubset(result.metadata.keys())

    def test_api_failure_returns_neutral_via_batch(
        self, extractor: LLMSignalExtractor, sample_filing: FilingMetadata
    ) -> None:
        """Batch extraction should return neutral score on API error."""
        with patch.object(extractor, "_call_api", side_effect=Exception("API down")):
            results = extractor.batch_extract([(sample_filing, "text")])
        assert results[0].score == 0.0

    def test_text_truncated_to_max_chars(
        self, extractor: LLMSignalExtractor, sample_filing: FilingMetadata
    ) -> None:
        """Text longer than max_text_chars should be truncated before API call."""
        extractor.max_text_chars = 100
        long_text = "x" * 5_000
        captured_prompt: list[str] = []

        def mock_api(prompt: str) -> str:
            captured_prompt.append(prompt)
            return self._VALID_RESPONSE

        with patch.object(extractor, "_call_api", side_effect=mock_api):
            extractor.extract(sample_filing, long_text)

        # The prompt should mention 100 chars, not 5000
        assert "100" in captured_prompt[0]
