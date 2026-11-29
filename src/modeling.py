"""Leakage-safe vectorization and grouped model experiment utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.features import NUMERIC_FEATURES, pair_features


class PairFeatureTransformer(BaseEstimator, TransformerMixin):
    """Learn TF-IDF vocabulary on training pairs; append interpretable measures."""

    def __init__(self, max_features: int = 8000, min_df: int = 2):
        self.max_features = max_features
        self.min_df = min_df

    @staticmethod
    def _build(rows: pd.DataFrame) -> tuple[list[str], np.ndarray]:
        values = [pair_features(r, j) for r, j in zip(rows["resume_text"], rows["job_description"])]
        texts = [v["combined_text"] for v in values]
        numeric = np.asarray([[v[name] for name in NUMERIC_FEATURES] for v in values], dtype=float)
        return texts, numeric

    def fit(self, X: pd.DataFrame, y=None):
        texts, numeric = self._build(X)
        self.vectorizer_ = TfidfVectorizer(ngram_range=(1, 2), min_df=self.min_df,
                                           max_features=self.max_features, sublinear_tf=True)
        self.scaler_ = StandardScaler(with_mean=False)
        self.vectorizer_.fit(texts)
        self.scaler_.fit(numeric)
        self.n_features_out_ = len(self.vectorizer_.vocabulary_) + numeric.shape[1]
        return self

    def transform(self, X: pd.DataFrame):
        check_is_fitted(self, ["vectorizer_", "scaler_"])
        texts, numeric = self._build(X)
        return hstack([self.vectorizer_.transform(texts),
                       csr_matrix(self.scaler_.transform(numeric))], format="csr")
