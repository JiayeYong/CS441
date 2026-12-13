import numpy as np
import pytest

from deltacoach.eval import metrics as M


def test_perfect_and_worst_ranking():
    y = np.array([1, 0, 0, 0])
    assert M.hit_at_k(np.array([4, 3, 2, 1]), y, 1) == 1
    assert M.hit_at_k(np.array([1, 4, 3, 2]), y, 3) == 0
    assert M.reciprocal_rank(np.array([1, 4, 3, 2]), y) == pytest.approx(0.25)
    assert M.pool_auc(np.array([4, 3, 2, 1]), y) == 1.0


def test_constant_scores_equal_random_baseline():
    y = np.array([0] * 9 + [1])
    s = np.zeros(10)
    assert M.hit_at_k(s, y, 3) == pytest.approx(0.3)
    assert M.hit_at_k(s, y, 1) == pytest.approx(0.1)
    assert M.reciprocal_rank(s, y) == pytest.approx(np.mean([1 / r for r in range(1, 11)]))
    assert M.pool_auc(s, y) == pytest.approx(0.5)


def test_partial_ties():
    # positive tied with one negative, one negative above -> ranks 2 or 3
    s, y = np.array([5, 3, 3, 1]), np.array([0, 1, 0, 0])
    assert M.hit_at_k(s, y, 2) == pytest.approx(0.5)
    assert M.hit_at_k(s, y, 3) == 1.0


def test_pair_metrics_and_bootstrap():
    per = M.per_pair_metrics(np.array([1, 2, 3]), np.array([0, 2, 4]))
    assert per["pair_acc"].tolist() == [1, 0.5, 0]
    est = M.bootstrap(np.ones(50))
    assert est.mean == est.lo == est.hi == 1.0


def test_paired_bootstrap_detects_difference():
    rng = np.random.default_rng(0)
    a = rng.random(500) < 0.7
    b = rng.random(500) < 0.4
    d = M.paired_bootstrap(a, b)
    assert d["diff"] > 0.2 and d["p_value"] < 0.01
