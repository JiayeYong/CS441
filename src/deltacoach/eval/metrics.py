"""Ranking metrics with exact handling of ties and bootstrap confidence intervals.

Ties are resolved by *expected value under random tie-breaking*, so a scorer
that outputs constants gets exactly the random baseline instead of a lucky or
unlucky fixed order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _rank_counts(scores: np.ndarray, labels: np.ndarray) -> tuple[int, int, int]:
    """For a pool with exactly one positive: (#neg above, #neg tied, #neg)."""
    pos = scores[labels == 1][0]
    neg = scores[labels == 0]
    return int((neg > pos).sum()), int((neg == pos).sum()), len(neg)


def hit_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    above, tied, _ = _rank_counts(scores, labels)
    # positive lands uniformly on ranks above+1 .. above+tied+1
    return max(0, min(tied + 1, k - above)) / (tied + 1)


def reciprocal_rank(scores: np.ndarray, labels: np.ndarray) -> float:
    above, tied, _ = _rank_counts(scores, labels)
    return float(np.mean([1.0 / r for r in range(above + 1, above + tied + 2)]))


def pool_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    above, tied, n_neg = _rank_counts(scores, labels)
    return (n_neg - above - tied + 0.5 * tied) / n_neg


def per_pool_metrics(pools: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    """pools: list of (scores, labels) with one positive each -> per-pool metric arrays."""
    out = {"hit@1": [], "hit@3": [], "mrr": [], "auc": []}
    for s, y in pools:
        s, y = np.asarray(s, float), np.asarray(y, int)
        out["hit@1"].append(hit_at_k(s, y, 1))
        out["hit@3"].append(hit_at_k(s, y, 3))
        out["mrr"].append(reciprocal_rank(s, y))
        out["auc"].append(pool_auc(s, y))
    return {k: np.asarray(v) for k, v in out.items()}


def per_pair_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray) -> dict[str, np.ndarray]:
    """Pairwise accuracy per pair (ties count 0.5)."""
    pos, neg = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    return {"pair_acc": (pos > neg) + 0.5 * (pos == neg)}


@dataclass
class Estimate:
    mean: float
    lo: float
    hi: float

    def as_dict(self) -> dict[str, float]:
        return {"mean": round(self.mean, 4), "ci95_lo": round(self.lo, 4), "ci95_hi": round(self.hi, 4)}


def bootstrap(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Estimate:
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return Estimate(float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Difference a - b on the same items; p is the two-sided bootstrap p-value."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {
        "diff": round(float(d.mean()), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
        "p_value": round(float(min(1.0, p)), 4),
    }
