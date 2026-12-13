"""Late-fusion STACKING of a body-text model (URLs masked) and a URL model.
Meta features: [logit(p_text), has_url*logit(p_url), has_url]  ->  when a mail has no URL the
meta-model falls back on the text alone (this is what removes the 70%-recall ceiling of URL-only).
Base-model probabilities used to train the meta-model are OUT-OF-FOLD (no leakage)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from url_features import URL_RE, extract_urls, reverse_defang
from url_models_v2 import make_model_v2


@lru_cache(maxsize=None)
def _mask(text: str) -> str:
    return URL_RE.sub(" urltoken ", reverse_defang(text))


@lru_cache(maxsize=None)
def _has_url(text: str) -> bool:
    return len(extract_urls(text)) > 0


class MaskUrls(BaseEstimator, TransformerMixin):
    def __sklearn_is_fitted__(self):
        return True

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [_mask(str(t)) for t in X]


def make_text_model(seed=42, C=3.0):
    return Pipeline([("mask", MaskUrls()),
                     ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                               max_features=200_000)),
                     ("clf", LogisticRegression(solver="liblinear", class_weight="balanced",
                                                C=C, random_state=seed))])


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class FusionModel(BaseEstimator, ClassifierMixin):
    def __init__(self, url_kind="ens", seed=42, n_splits=5):
        self.url_kind, self.seed, self.n_splits = url_kind, seed, n_splits

    def _meta(self, p_text, p_url, has):
        return np.column_stack([_logit(p_text), has * _logit(p_url), has])

    def fit(self, texts, y, groups=None):
        X, y = np.asarray(list(texts), dtype=object), np.asarray(y).astype(int)
        cv = (StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=self.seed)
              if groups is not None else StratifiedKFold(self.n_splits, shuffle=True, random_state=self.seed))
        text_m, url_m = make_text_model(self.seed), make_model_v2(self.url_kind, self.seed)
        kw = dict(cv=cv, method="predict_proba")
        if groups is not None:
            kw["params"] = {"groups": groups}
        p_text = cross_val_predict(text_m, X, y, **kw)[:, 1]
        p_url = cross_val_predict(url_m, X, y, **kw)[:, 1]
        has = np.array([_has_url(str(t)) for t in X], dtype=float)
        self.meta_ = LogisticRegression(class_weight="balanced", C=1.0).fit(self._meta(p_text, p_url, has), y)
        self.text_, self.url_ = clone(text_m).fit(X, y), clone(url_m).fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, texts):
        X = np.asarray(list(texts), dtype=object)
        has = np.array([_has_url(str(t)) for t in X], dtype=float)
        p = self.meta_.predict_proba(self._meta(self.text_.predict_proba(X)[:, 1],
                                                self.url_.predict_proba(X)[:, 1], has))[:, 1]
        return np.column_stack([1 - p, p])
