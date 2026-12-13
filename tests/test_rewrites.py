import random

from deltacoach.data.rewrites import EVIDENCE_RE, _length_matched_subset, _sentences, _typos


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


def test_random_removal_matches_evidence_word_count():
    sents = ["A 2019 study of 4,000 people found the opposite effect overall."]  # 11 words of evidence
    sents += [
        "Short one here.",
        "Another fairly short sentence.",
        "This sentence has exactly six words.",
        "Four words right here.",
        "Yes.",
    ]
    chosen = _length_matched_subset(sents, [0], list(range(1, len(sents))), random.Random(0))
    assert chosen and 0 not in chosen
    assert abs(sum(len(sents[i].split()) for i in chosen) - 11) <= 2


def test_random_removal_gives_up_when_no_match():
    sents = ["See https://example.org for 40 pages of data on this exact question today.", "Ok."]
    assert _length_matched_subset(sents, [0], [1], random.Random(0)) is None


def test_summary_counts_unchanged_as_half_and_compares_with_matched_control():
    import pandas as pd

    from deltacoach.data.rewrites import summarize_scores

    rows = []
    for i in range(10):
        rows += [
            {"item_id": i, "edit": "original", "score": float(i)},
            {"item_id": i, "edit": "typos", "score": float(i)},  # unchanged
            {"item_id": i, "edit": "paraphrase", "score": i + 1.0},
            {"item_id": i, "edit": "rude", "score": i - 1.0},
        ]
    res = summarize_scores(pd.DataFrame(rows))
    assert res["typos"]["drop_rate"] == 0.5 and res["typos"]["mean_delta_sd"] == 0.0
    assert res["rude"]["drop_rate"] == 1.0 and res["paraphrase"]["drop_rate"] == 0.0
    assert res["rude_vs_paraphrase"]["lower_than_control_rate"] == 1.0
    assert "evidence_vs_random" not in res
