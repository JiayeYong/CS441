import argparse
import json

from deltacoach.data import pools


def reply(cid, n_words, **flags):
    base = {
        "comment_id": cid,
        "text": "w " * n_words,
        "n_words": n_words,
        "minutes_after_post": 1.0,
        "score": 1,
        "op_replied": False,
        "delta_op": False,
        "delta_other": False,
        "delta_unconfirmed": False,
        "delta_op_subthread": False,
    }
    return {**base, **flags}


def post(pid, replies):
    return {
        "post_id": pid,
        "title": "CMV: t",
        "post_text": "b",
        "created_utc": 1.8e9,
        "removed": False,
        "op_deleted": False,
        "replies": replies,
    }


def run(tmp_path, monkeypatch, posts, **kw):
    src = tmp_path / "posts.jsonl"
    src.write_text("\n".join(json.dumps(p) for p in posts))
    monkeypatch.setattr(pools, "REDDIT_POSTS", src)
    monkeypatch.setattr(pools, "POOLS_DIR", tmp_path)
    args = argparse.Namespace(after=None, before=None, k=3, k_op=2, min_words=10, seed=0, **kw)
    pools.build(args)
    return {
        s: [json.loads(line) for line in (tmp_path / f"{s}.jsonl").read_text().splitlines()]
        for s in ("random", "op_engaged", "length_matched")
    }


def test_ambiguous_replies_never_negatives(tmp_path, monkeypatch):
    replies = [
        reply("pos", 50, delta_op=True),
        reply("other", 50, delta_other=True),
        reply("unconf", 50, delta_unconfirmed=True),
        reply("sub", 50, delta_op_subthread=True),
        reply("short", 3),
        reply("n1", 20, op_replied=True),
        reply("n2", 40, op_replied=True),
        reply("n3", 300),
    ]
    out = run(tmp_path, monkeypatch, [post("p", replies)])
    for s, ps in out.items():
        assert len(ps) == 1, s
        ids = {c["comment_id"] for c in ps[0]["candidates"]}
        assert "pos" in ids and not ids & {"other", "unconf", "sub", "short"}
        assert sum(c["label"] for c in ps[0]["candidates"]) == 1
    assert {c["comment_id"] for c in out["op_engaged"][0]["candidates"]} == {"pos", "n1", "n2"}


def test_length_matched_picks_closest(tmp_path, monkeypatch):
    replies = [reply("pos", 100, delta_op=True)] + [reply(f"n{w}", w) for w in (10, 20, 90, 110, 120, 1000)]
    out = run(tmp_path, monkeypatch, [post("p", replies)])
    negs = {c["comment_id"] for c in out["length_matched"][0]["candidates"] if c["label"] == 0}
    assert negs == {"n90", "n110", "n120"}


def test_posts_without_delta_or_enough_negatives_skipped(tmp_path, monkeypatch):
    out = run(
        tmp_path,
        monkeypatch,
        [
            post("nodelta", [reply("a", 50), reply("b", 50)]),
            post("few", [reply("pos", 50, delta_op=True), reply("a", 50)]),
        ],
    )
    assert all(len(v) == 0 for v in out.values())
