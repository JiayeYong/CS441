import numpy as np

from deltacoach.explain import ScoreReference, explain, split_sentences


class CountScorer:
    """Score = number of times 'evidence' appears (lets us check attribution direction)."""

    needs_metadata = ()

    def score(self, examples):
        return np.array([e["text"].count("evidence") for e in examples], dtype=float)


def test_split_roundtrip():
    text = "First one. Second one!\nThird line\n\nFourth? yes"
    assert "".join(split_sentences(text)) == text


def test_explain_attributes_to_the_right_sentence():
    reply = "Here is evidence. Some filler. More filler."
    ex = explain(CountScorer(), "post", reply)
    contrib = {s.strip(): c for s, c in ex.sentences}
    assert contrib["Here is evidence."] > 0 > contrib["Some filler."]
    assert abs(sum(contrib.values())) < 1e-9  # centered


def test_reference():
    ref = ScoreReference(np.array([2.0, 3.0]), np.array([0.0, 1.0]))
    assert ref.percentile(10) == 1.0 and ref.percentile(-10) == 0.0
    assert 0.5 < ref.win_prob(2.0) < 1.0
