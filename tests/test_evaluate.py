import numpy as np
import pandas as pd

from deltacoach.eval import evaluate as E
from deltacoach.models.baselines import ConstantScorer, length_scorer


def _pools():
    pools = []
    for i in range(20):
        ex = [
            {
                "post": "p",
                "text": "x " * (50 if j == 0 else 10 + j),
                "n_words": 50 if j == 0 else 10 + j,
                "comment_id": f"{i}-{j}",
                "label": int(j == 0),
            }
            for j in range(10)
        ]
        pools.append({"post_id": str(i), "examples": ex})
    return pools


def test_run_pools_length_scorer_is_perfect_on_toy():
    pred, per = E.run_pools(length_scorer(), _pools())
    assert per["hit@1"].mean() == 1.0 and len(pred) == 200


def test_run_pools_skips_scorer_missing_metadata():
    pools = _pools()
    for p in pools:
        for e in p["examples"]:
            del e["n_words"]
    assert E.run_pools(length_scorer(), pools) is None


def test_save_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "RESULTS", tmp_path)
    for name, scorer in (("length", length_scorer()), ("random", ConstantScorer())):
        pred, per = E.run_pools(scorer, _pools())
        E.save(name, "pools_random", pred, per)
    md = E.report(reference="length")
    assert "pools_random" in md and "random" in md
    assert (tmp_path / "summary.json").exists()
    df = pd.read_parquet(tmp_path / "predictions" / "length" / "pools_random.parquet")
    assert set(df.columns) == {"post_id", "comment_id", "label", "score"}
    per = np.load(tmp_path / "predictions" / "random" / "pools_random_per_item.npz")
    assert np.isclose(per["hit@3"].mean(), 0.3)
