"""Classical NLP baseline signal extractors for methodological comparison.

Implements two well-established baselines against which the LLM extractor is evaluated:

1. **Loughran-McDonald (LM) Dictionary**: Finance-domain word lists (Loughran &
   McDonald, 2011, JF) that classify words as positive, negative, uncertain, litigious,
   modal-strong, or modal-weak. Industry standard for financial text analysis.

2. **TF-IDF Logistic Regression**: Bag-of-words TF-IDF features with an L2-regularised
   logistic regression trained on historical filings and subsequent return quintiles.
   Represents a strong ML baseline without LLM capabilities.

References:
    Loughran, T., & McDonald, B. (2011). When is a liability not a liability?
    *Journal of Finance*, 66(1), 35-65.

    Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media
    in the stock market. *Journal of Finance*, 62(3), 1139-1168.

Copyright 2026 Edgar Alpha Research Team. MIT License.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from edgar_alpha.data.edgar_client import FilingMetadata
from edgar_alpha.signals.base import BaseSignalExtractor, SignalResult
from edgar_alpha.utils.logging import get_logger

logger = get_logger(__name__)

# ── Loughran-McDonald Word Lists (embedded minimal version) ──────────────────
# Full lists available at: https://sraf.nd.edu/loughranmcdonald-master-dictionary/
# This embedded subset covers the most discriminative terms; replace with the
# full CSV download for production use.

_LM_POSITIVE = frozenset(
    {
        "achieve", "achieved", "achieves", "achieving", "advance", "advances",
        "advantageous", "benefit", "benefits", "benefiting", "breakthrough",
        "committed", "confident", "deliver", "delivered", "delivering", "effective",
        "efficiency", "efficient", "exceed", "exceeded", "exceeds", "excellent",
        "exceptional", "expand", "expanded", "expanding", "growth", "growing",
        "improved", "improvement", "improvements", "improves", "increasing",
        "innovative", "leader", "leading", "momentum", "opportunit", "outperform",
        "outstanding", "positive", "profit", "profitable", "profitability",
        "record", "robust", "significant", "strength", "strong", "stronger",
        "strongest", "succeed", "succeeded", "success", "successful", "superior",
        "surpass", "surpassed", "sustainable", "thriving", "value",
    }
)

_LM_NEGATIVE = frozenset(
    {
        "abandon", "adverse", "adversely", "allegations", "bankrupt", "below",
        "breach", "cancel", "cease", "challenges", "claim", "claims", "closure",
        "concern", "concerns", "decline", "declined", "declining", "decrease",
        "decreased", "decreasing", "defaults", "deficit", "delay", "delays",
        "deteriorate", "deteriorating", "difficult", "difficulties", "dispute",
        "disruption", "downturn", "expensive", "failure", "falling", "foreclosure",
        "fraud", "impair", "impairment", "inability", "inadequate", "investigation",
        "lawsuit", "layoffs", "litigation", "lose", "losses", "lower", "negative",
        "obstacle", "penalty", "poor", "problem", "recall", "restructuring",
        "risk", "risks", "shortage", "shortfall", "slow", "slowdown", "suffer",
        "terminated", "threat", "uncertainty", "unfavorable", "violation", "weak",
        "weakness", "withdraw", "worse", "write-down", "write-off",
    }
)

_LM_UNCERTAIN = frozenset(
    {
        "approximately", "believe", "believes", "believed", "could", "depend",
        "depending", "estimated", "expects", "factors", "if", "likely", "may",
        "might", "not certain", "pending", "possible", "potentially", "project",
        "projected", "roughly", "should", "subject to", "uncertain", "uncertainty",
        "unknown", "unless", "until", "varies", "whether", "would",
    }
)

_LM_LITIGIOUS = frozenset(
    {
        "alleged", "allegations", "arbitration", "attorney", "breach", "claim",
        "claims", "class action", "complaint", "contested", "criminal", "defendant",
        "deposition", "enforcement", "filed suit", "indemnif", "injunction",
        "lawsuit", "legal proceedings", "liability", "litigat", "penalty",
        "plaintiff", "prosecution", "regulat", "settlement", "sued", "subpoena",
        "verdict", "violation",
    }
)


class LoughranMcDonaldSignalExtractor(BaseSignalExtractor):
    """Loughran-McDonald dictionary-based sentiment signal extractor.

    Computes a net sentiment score as (positive − negative) / (positive + negative + 1),
    normalised by the total word count. Uncertainty and litigious word fractions
    are included as secondary signals and reflected in confidence.

    Attributes:
        name: Extractor identifier = ``"lm_dictionary"``.
        lm_path: Optional path to the official LM Master Dictionary CSV.
            When provided, overrides the embedded word lists.

    Example::

        extractor = LoughranMcDonaldSignalExtractor()
        result = extractor.extract(filing, mda_text)
        print(result.score, result.metadata)
    """

    name = "lm_dictionary"

    def __init__(self, lm_csv_path: Path | None = None) -> None:
        """Initialise with optional full LM Master Dictionary.

        Args:
            lm_csv_path: Path to ``Loughran-McDonald_MasterDictionary_1993-2023.csv``.
                         If not provided, the embedded word lists are used.
        """
        if lm_csv_path and lm_csv_path.exists():
            self._positive, self._negative, self._uncertain, self._litigious = (
                self._load_lm_csv(lm_csv_path)
            )
            logger.info("LM Master Dictionary loaded", path=str(lm_csv_path))
        else:
            self._positive = _LM_POSITIVE
            self._negative = _LM_NEGATIVE
            self._uncertain = _LM_UNCERTAIN
            self._litigious = _LM_LITIGIOUS
            logger.info("LM using embedded word lists")

    @staticmethod
    def _load_lm_csv(
        path: Path,
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
        """Parse the official LM Master Dictionary CSV.

        Args:
            path: Path to the LM CSV file.

        Returns:
            Tuple of (positive, negative, uncertain, litigious) frozensets.
        """
        df = pd.read_csv(path, usecols=["Word", "Positive", "Negative", "Uncertainty", "Litigious"])
        df["Word"] = df["Word"].str.lower()
        positive = frozenset(df.loc[df["Positive"] != 0, "Word"])
        negative = frozenset(df.loc[df["Negative"] != 0, "Word"])
        uncertain = frozenset(df.loc[df["Uncertainty"] != 0, "Word"])
        litigious = frozenset(df.loc[df["Litigious"] != 0, "Word"])
        return positive, negative, uncertain, litigious

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase and tokenise text into alphabetic tokens.

        Args:
            text: Raw or cleaned filing text.

        Returns:
            List of lowercase alphabetic tokens.
        """
        return re.findall(r"[a-z]+", text.lower())

    def extract_from_text(self, text: str, filing: FilingMetadata) -> SignalResult:
        """Compute LM dictionary sentiment from filing text.

        Args:
            text: Filing text to analyse.
            filing: Source filing metadata.

        Returns:
            ``SignalResult`` with net sentiment score and LM sub-metric metadata.
        """
        tokens = self._tokenize(text)
        n_total = max(len(tokens), 1)

        n_pos = sum(1 for t in tokens if t in self._positive)
        n_neg = sum(1 for t in tokens if t in self._negative)
        n_unc = sum(1 for t in tokens if t in self._uncertain)
        n_lit = sum(1 for t in tokens if t in self._litigious)

        # Net sentiment in [-1, +1]
        denom = n_pos + n_neg + 1
        score = (n_pos - n_neg) / denom

        # Uncertainty ratio → reduces confidence
        uncertainty_ratio = n_unc / n_total
        confidence = max(0.1, 1.0 - uncertainty_ratio * 2.0)

        return SignalResult(
            ticker=filing.ticker,
            cik=filing.cik,
            filing_date=filing.filing_date,
            period_of_report=filing.period_of_report,
            form_type=filing.form_type,
            score=score,
            confidence=confidence,
            signal_name=self.name,
            raw_output=f"pos={n_pos}, neg={n_neg}, unc={n_unc}, lit={n_lit}",
            metadata={
                "lm_positive_count": n_pos,
                "lm_negative_count": n_neg,
                "lm_uncertain_count": n_unc,
                "lm_litigious_count": n_lit,
                "lm_positive_ratio": n_pos / n_total,
                "lm_negative_ratio": n_neg / n_total,
                "lm_uncertainty_ratio": uncertainty_ratio,
                "lm_litigious_ratio": n_lit / n_total,
                "lm_net_sentiment": score,
                "total_tokens": n_total,
            },
        )


class TFIDFSignalExtractor(BaseSignalExtractor):
    """TF-IDF + Logistic Regression baseline signal extractor.

    Trains a sklearn Pipeline (TfidfVectorizer → StandardScaler → LogisticReg)
    on historical (filing_text, return_quintile) pairs and uses the fitted
    model to score new filings.

    This represents a strong ML baseline: it uses the same textual data
    as the LLM extractor but without language model capabilities.

    Attributes:
        name: Extractor identifier = ``"tfidf_logreg"``.
        pipeline: Fitted sklearn ``Pipeline`` (``None`` until ``fit`` is called).
        is_fitted: Whether the pipeline has been trained.

    Example::

        extractor = TFIDFSignalExtractor()
        extractor.fit(train_texts, train_labels)
        result = extractor.extract(filing, mda_text)
    """

    name = "tfidf_logreg"

    def __init__(
        self,
        max_features: int = 10_000,
        ngram_range: tuple[int, int] = (1, 2),
        C: float = 1.0,
        min_df: int = 5,
    ) -> None:
        """Initialise the TF-IDF pipeline.

        Args:
            max_features: Maximum vocabulary size for TF-IDF vectoriser.
            ngram_range: N-gram range for feature extraction.
            C: Inverse regularisation strength for logistic regression.
            min_df: Minimum document frequency for a term to be included.
        """
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=max_features,
                        ngram_range=ngram_range,
                        min_df=min_df,
                        sublinear_tf=True,
                        stop_words="english",
                        strip_accents="unicode",
                    ),
                ),
                (
                    "logreg",
                    LogisticRegression(
                        C=C,
                        max_iter=1000,
                        solver="lbfgs",
                        multi_class="multinomial",
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        self.is_fitted: bool = False
        logger.info("TFIDFSignalExtractor initialised", max_features=max_features)

    def fit(self, texts: list[str], labels: list[int]) -> "TFIDFSignalExtractor":
        """Fit the TF-IDF + LogReg pipeline on training data.

        Args:
            texts: List of preprocessed filing text strings.
            labels: Return-quintile labels (0=worst, 4=best) aligned with texts.

        Returns:
            Self (for method chaining).
        """
        logger.info("Fitting TF-IDF pipeline", n_samples=len(texts))
        self.pipeline.fit(texts, labels)
        self.is_fitted = True
        return self

    def extract_from_text(self, text: str, filing: FilingMetadata) -> SignalResult:
        """Score a filing using the fitted TF-IDF + LogReg model.

        Args:
            text: Filing text to score.
            filing: Source filing metadata.

        Returns:
            ``SignalResult`` with probability-weighted quintile score.

        Raises:
            RuntimeError: If ``fit`` has not been called before ``extract``.
        """
        if not self.is_fitted:
            raise RuntimeError("TFIDFSignalExtractor.fit() must be called before extraction.")

        proba = self.pipeline.predict_proba([text])[0]  # shape: (n_classes,)
        n_classes = len(proba)
        # Map class probabilities to a [-1, +1] score
        # Classes 0–4 represent quintiles 1–5 (worst to best)
        quintile_midpoints = np.linspace(-1.0, 1.0, n_classes)
        score = float(np.dot(proba, quintile_midpoints))
        confidence = float(np.max(proba))

        return SignalResult(
            ticker=filing.ticker,
            cik=filing.cik,
            filing_date=filing.filing_date,
            period_of_report=filing.period_of_report,
            form_type=filing.form_type,
            score=score,
            confidence=confidence,
            signal_name=self.name,
            raw_output=str(proba.tolist()),
            metadata={
                "tfidf_class_probas": str(proba.tolist()),
                "tfidf_predicted_quintile": int(np.argmax(proba)),
            },
        )

    def save(self, path: Path) -> None:
        """Persist the fitted pipeline to disk using joblib.

        Args:
            path: File path for the serialised pipeline.
        """
        import joblib

        joblib.dump(self.pipeline, path)
        logger.info("TF-IDF pipeline saved", path=str(path))

    @classmethod
    def load(cls, path: Path) -> "TFIDFSignalExtractor":
        """Load a pre-fitted pipeline from disk.

        Args:
            path: Path to a joblib-serialised pipeline.

        Returns:
            ``TFIDFSignalExtractor`` instance with the loaded pipeline.
        """
        import joblib

        instance = cls.__new__(cls)
        instance.pipeline = joblib.load(path)
        instance.is_fitted = True
        logger.info("TF-IDF pipeline loaded", path=str(path))
        return instance
