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
