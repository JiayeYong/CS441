import random

from deltacoach.data.rewrites import EVIDENCE_RE, _sentences, _typos


def test_evidence_regex():
    assert EVIDENCE_RE.search("A 2019 study found this.")
    assert EVIDENCE_RE.search("See https://example.org")
    assert EVIDENCE_RE.search("For example, Norway taxes cars.")
    assert not EVIDENCE_RE.search("I just think you are wrong about this.")


def test_sentences_split():
    assert len(_sentences("One. Two! Three?")) == 3


def test_typos_keep_length_and_change_some_words():
    text = " ".join(["persuasion"] * 200)
    out = _typos(text, random.Random(0), rate=0.1)
    assert out != text and len(out) == len(text) and len(out.split()) == 200
