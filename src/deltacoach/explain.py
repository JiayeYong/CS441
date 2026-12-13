"""Sentence-level explanations and score interpretation for the app.

Leave-one-sentence-out: contribution(s) = score(full) - score(without s).
Removing *any* sentence shortens the reply, and the model likes longer replies,
so raw drops are mostly positive. We therefore report contributions centered
on the mean drop: > 0 means the sentence helps more than an average sentence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class Explanation:
    score: float
    win_prob: float | None
    percentile: float | None
    sentences: list[tuple[str, float]]  # (sentence incl. trailing whitespace, centered contribution)


def split_sentences(text: str) -> list[str]:
    """Split keeping separators attached, so ''.join(parts) == text."""
    parts, last = [], 0
    for m in SPLIT_RE.finditer(text):
        parts.append(text[last : m.end()])
        last = m.end()
    if last < len(text):
        parts.append(text[last:])
    return [p for p in parts if p]


class ScoreReference:
    """Interpret raw scores against scores of real replies from the validation set."""

    def __init__(self, pos_scores: np.ndarray, neg_scores: np.ndarray):
        self.all = np.sort(np.r_[pos_scores, neg_scores])
        self.neg = np.asarray(neg_scores)

    def percentile(self, s: float) -> float:
        return float(np.searchsorted(self.all, s) / len(self.all))

    def win_prob(self, s: float) -> float:
        """Bradley-Terry probability (the training objective) of out-ranking a typical non-delta reply."""
        return float(np.mean(1.0 / (1.0 + np.exp(-(s - self.neg)))))


def explain(scorer, post: str, reply: str, reference: ScoreReference | None = None) -> Explanation:
    parts = split_sentences(reply)
    content = [i for i, p in enumerate(parts) if p.strip()]
    variants = [reply] + ["".join(p for j, p in enumerate(parts) if j != i) for i in content]
    scores = scorer.score([{"post": post, "text": v, "n_words": len(v.split())} for v in variants])
    full = float(scores[0])
    drops = full - scores[1:]
    centered = drops - drops.mean() if len(drops) > 1 else drops
    contrib = dict(zip(content, centered.tolist()))
    return Explanation(
        score=full,
        win_prob=reference.win_prob(full) if reference else None,
        percentile=reference.percentile(full) if reference else None,
        sentences=[(p, contrib.get(i, 0.0)) for i, p in enumerate(parts)],
    )
