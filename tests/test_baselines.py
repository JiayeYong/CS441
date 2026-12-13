import numpy as np
import pandas as pd

from deltacoach.models import baselines as B
from deltacoach.models.features import FEATURE_NAMES, featurize


def test_featurize_shape_and_signals():
    post = "CMV: cats are better pets than dogs because cats are independent"
    reply = "> cats are independent\n\nA study found dogs reduce stress. https://example.com You might reconsider?"
    f = featurize(post, reply)
    assert f.shape == (len(FEATURE_NAMES),)
    d = dict(zip(FEATURE_NAMES, f))
    assert d["n_links"] == 1 and d["n_quote_lines"] == 1 and d["evidence_rate"] > 0
    assert d["hedge_rate"] > 0 and d["jaccard_post"] > 0


def _toy_pairs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        topic = f"topic{i % 7}"
        good = f"I see your point about {topic}, but a study shows evidence otherwise. " * int(rng.integers(1, 3))
        bad = f"lol this is stupid {topic}"
        rows.append(
            {
                "post_id": str(i),
                "post": f"CMV: {topic} is great",
                "pos_text": good,
                "neg_text": bad,
                "pos_words": len(good.split()),
                "neg_words": len(bad.split()),
            }
        )
    return pd.DataFrame(rows)


def test_pairwise_models_learn_direction():
    tr, va = _toy_pairs(200, 0), _toy_pairs(50, 1)
    for model in (B.FeatureLR().fit(tr, va), B.TfidfLR().fit(tr, va)):
        assert model.val_acc > 0.95
        ex = [{"post": "CMV: topic1 is great", "text": t} for t in ("lol this is stupid", "a study shows evidence")]
        s = model.score(ex)
        assert s[1] > s[0]


def test_metadata_scorers():
    ex = [{"n_words": 5, "minutes_after_post": 30, "score": 2}, {"n_words": 9, "minutes_after_post": 5, "score": 1}]
    assert B.length_scorer().score(ex).argmax() == 1
    assert B.earliest_scorer().score(ex).argmax() == 1
    assert B.upvote_scorer().score(ex).argmax() == 0
    assert (B.ConstantScorer().score(ex) == 0).all()


def test_save_load_roundtrip(tmp_path):
    tr, va = _toy_pairs(100, 0), _toy_pairs(20, 1)
    m = B.FeatureLR().fit(tr, va)
    m.save(tmp_path / "m.pkl")
    m2 = B._PairwiseLR.load(tmp_path / "m.pkl")
    ex = [{"post": "p", "text": "some reply text here"}]
    assert np.allclose(m.score(ex), m2.score(ex))
