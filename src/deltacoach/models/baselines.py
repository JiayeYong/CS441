"""Non-neural scorers. Every scorer maps a list of examples to an array of scores
(higher = more likely to earn a delta).

Learned baselines are trained *pairwise*: logistic regression on the feature
difference (positive - negative) of replies to the same post, which directly
optimises ranking within a post (like the cross-encoder).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, featurize_many


class Scorer:
    name = "scorer"
    needs_metadata: tuple[str, ...] = ()

    def score(self, examples: list[dict]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class ConstantScorer(Scorer):
    """Random ranking: all ties, which the metrics resolve as expected random order."""

    name = "random"

    def score(self, examples):
        return np.zeros(len(examples))


class MetadataScorer(Scorer):
    def __init__(self, name: str, key: str, sign: float = 1.0):
        self.name, self.key, self.sign = name, key, sign
        self.needs_metadata = (key,)

    def score(self, examples):
        return self.sign * np.array([float(e[self.key]) for e in examples])


def length_scorer():
    return MetadataScorer("length", "n_words")


def earliest_scorer():
    return MetadataScorer("earliest", "minutes_after_post", sign=-1.0)


def upvote_scorer():
    """Final upvotes: only known after the fact, reported as a reference, not a baseline."""
    return MetadataScorer("upvotes_posthoc", "score")


def _logreg(c: float) -> LogisticRegression:
    """L2 logistic regression with inverse strength c (scikit-learn >= 1.10 renamed C to alpha = 1/C)."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / c, fit_intercept=False, max_iter=2000)
    return LogisticRegression(C=c, fit_intercept=False, max_iter=2000)


def _pairwise_xy(x_pos, x_neg):
    diff = x_pos - x_neg
    stack = sp.vstack if sp.issparse(diff) else np.vstack
    x = stack([diff, -diff])
    y = np.r_[np.ones(diff.shape[0]), np.zeros(diff.shape[0])]
    return x, y


class _PairwiseLR(Scorer):
    def _fit_lr(self, x_pos, x_neg, x_val_pos, x_val_neg, cs=(0.01, 0.1, 1.0, 10.0)):
        x, y = _pairwise_xy(x_pos, x_neg)
        best = None
        for c in cs:
            lr = _logreg(c)
            lr.fit(x, y)
            w = lr.coef_.ravel()
            acc = float(np.mean(x_val_pos @ w > x_val_neg @ w))
            if best is None or acc > best[0]:
                best = (acc, c, lr)
        self.val_acc, self.C, self.lr = best
        return self

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path):
        with path.open("rb") as f:
            return pickle.load(f)


class FeatureLR(_PairwiseLR):
    name = "features_lr"

    def _x(self, posts, replies):
        return featurize_many(list(posts), list(replies))

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        xp, xn = self._x(train.post, train.pos_text), self._x(train.post, train.neg_text)
        self.scaler = StandardScaler().fit(np.vstack([xp, xn]))
        t = self.scaler.transform
        vp, vn = t(self._x(val.post, val.pos_text)), t(self._x(val.post, val.neg_text))
        return self._fit_lr(t(xp), t(xn), vp, vn)

    def score(self, examples):
        x = self.scaler.transform(self._x([e["post"] for e in examples], [e["text"] for e in examples]))
        return x @ self.lr.coef_.ravel()

    def coefficients(self) -> dict[str, float]:
        return dict(sorted(zip(FEATURE_NAMES, self.lr.coef_.ravel().round(3)), key=lambda kv: -abs(kv[1])))


class TfidfLR(_PairwiseLR):
    """Word 1-2gram TF-IDF of the reply + cosine similarity to the post."""

    name = "tfidf_lr"

    def _x(self, posts, replies):
        r = self.vec.transform(list(replies))
        p = self.vec.transform(list(posts))
        cos = np.asarray(r.multiply(p).sum(axis=1)).ravel()  # rows are L2-normalised
        return sp.hstack([r, sp.csr_matrix(cos[:, None] * self.cos_weight)]).tocsr()

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, cos_weight: float = 5.0):
        self.cos_weight = cos_weight
        self.vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=5, max_features=200_000, sublinear_tf=True, strip_accents="unicode"
        )
        self.vec.fit(pd.concat([train.pos_text, train.neg_text, train.post.drop_duplicates()]))
        xp, xn = self._x(train.post, train.pos_text), self._x(train.post, train.neg_text)
        vp, vn = self._x(val.post, val.pos_text), self._x(val.post, val.neg_text)
        return self._fit_lr(xp, xn, vp, vn)

    def score(self, examples):
        x = self._x([e["post"] for e in examples], [e["text"] for e in examples])
        return x @ self.lr.coef_.ravel()

    def top_terms(self, n: int = 20) -> dict[str, list[str]]:
        w = self.lr.coef_.ravel()[:-1]
        vocab = np.array(self.vec.get_feature_names_out())
        order = np.argsort(w)
        return {"positive": vocab[order[::-1][:n]].tolist(), "negative": vocab[order[:n]].tolist()}
