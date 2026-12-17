"""URL-only models v2. Every model takes RAW email text (like the TF-IDF scorer), so it can be
saved with joblib and called as model.predict_proba([text]).
  lr_ngram : LogisticRegression on [char 3-5-grams of the URL strings  +  v2 hand features]
  hgb      : HistGradientBoosting on v2 hand features (needs scikit-learn >= 1.2)
  ens      : average of the two probabilities"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from url_features import extract_urls
from url_features_v2 import featurize_v2


@lru_cache(maxsize=None)
def _join_urls(text: str) -> str:
    return " ".join(re.sub(r"\d", "0", u.lower()) for u in extract_urls(text))


class UrlJoiner(BaseEstimator, TransformerMixin):
    """email text -> its URLs joined in one lowercase string, digits collapsed to '0'."""
    def __sklearn_is_fitted__(self):      # stateless transformer: always "fitted"
        return True

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [_join_urls("" if t is None else str(t)) for t in X]


class HandFeaturizer(BaseEstimator, TransformerMixin):
    def __sklearn_is_fitted__(self):
        return True

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return featurize_v2(list(X))


class AvgEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, members=None):
        self.members = members

    def fit(self, X, y):
        self.members_ = [clone(m).fit(X, y) for m in self.members]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.members_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_model_v2(kind: str, seed: int = 42, C: float = 1.0):
    hand = lambda scale: Pipeline([("f", HandFeaturizer())] + (
        [("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())] if scale else []))
    if kind == "lr_ngram":
        ngram = Pipeline([("urls", UrlJoiner()), ("tfidf", TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
            max_features=100_000, dtype=np.float32))])
        return Pipeline([("feats", FeatureUnion([("ngram", ngram), ("hand", hand(True))])),
                         ("clf", LogisticRegression(solver="liblinear", class_weight="balanced",
                                                    C=C, max_iter=2000, random_state=seed))])
    if kind == "hgb":
        return Pipeline([("feats", hand(False)),
                         ("clf", HistGradientBoostingClassifier(
                             max_depth=4, learning_rate=0.06, max_iter=300, l2_regularization=1.0,
                             class_weight="balanced", early_stopping=False, random_state=seed))])
    if kind == "ens":
        return AvgEnsemble([make_model_v2("lr_ngram", seed, C), make_model_v2("hgb", seed)])
    raise ValueError(kind)
