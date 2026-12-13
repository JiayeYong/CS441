import numpy as np
import pandas as pd

from deltacoach.data import rewrites as R
from deltacoach.eval import ensemble as ENS
from deltacoach.eval import evaluate as E


def _write(pred_dir, model, rng, signal):
    d = pred_dir / model
    d.mkdir(parents=True)
    n = 400
    pd.DataFrame(
        {
            "post_id": [str(i) for i in range(n)],
            "pos_score": signal + rng.normal(size=n),
            "neg_score": rng.normal(size=n),
        }
    ).to_parquet(d / "val.parquet")
    rows = [
        {
            "post_id": str(i),
            "comment_id": f"{i}-{j}",
            "label": int(j == 0),
            "score": float(signal * (j == 0) + rng.normal()),
        }
        for i in range(60)
        for j in range(10)
    ]
    pd.DataFrame(rows).to_parquet(d / "pools_random.parquet")


def test_fusion_weights_follow_signal_and_outputs_align(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "RESULTS", tmp_path)
    monkeypatch.setattr(ENS, "PRED", tmp_path / "predictions")
    monkeypatch.setattr(R, "RESULTS", tmp_path / "rewrites")
    rng = np.random.default_rng(0)
    _write(tmp_path / "predictions", "strong", rng, signal=2.0)
    _write(tmp_path / "predictions", "noise", rng, signal=0.0)

    w, stats = ENS.fit(["strong", "noise"])
    assert w[0] > 1.0 and abs(w[1]) < 0.3 and set(stats) == {"strong", "noise"}

    name = ENS.run(["strong", "noise"], name="ens")
    pred = pd.read_parquet(tmp_path / "predictions" / name / "pools_random.parquet")
    strong = pd.read_parquet(tmp_path / "predictions" / "strong" / "pools_random.parquet")
    assert list(pred.post_id.unique()) == list(strong.post_id.unique())  # per-item arrays stay paired
    per = np.load(tmp_path / "predictions" / name / "pools_random_per_item.npz")
    assert len(per["hit@3"]) == 60 and per["hit@3"].mean() > 0.6


def test_fit_aligns_several_pairs_per_post(tmp_path, monkeypatch):
    monkeypatch.setattr(ENS, "PRED", tmp_path)
    rng = np.random.default_rng(1)
    n = 300  # 100 posts x 3 pairs; the second model saved its rows in another order
    base = pd.DataFrame(
        {
            "post_id": [str(i // 3) for i in range(n)],
            "pos_id": [f"p{i // 3}" for i in range(n)],
            "neg_id": [f"n{i}" for i in range(n)],
        }
    )
    margin = rng.normal(size=n)
    for model, signal, order in (("a", margin, np.arange(n)), ("b", margin, rng.permutation(n))):
        d = tmp_path / model
        d.mkdir()
        df = base.assign(pos_score=signal + 0.5, neg_score=0.0).iloc[order]
        df.to_parquet(d / "val.parquet")
    w, _ = ENS.fit(["a", "b"])
    assert ENS.pair_key([base]) == ["post_id", "pos_id", "neg_id"]
    assert np.isfinite(w).all() and abs(w[0] - w[1]) < 1e-6  # identical scores once aligned
