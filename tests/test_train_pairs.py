import pandas as pd

from deltacoach.data.train_pairs import assign_split, build_pairs
from test_pools import post, reply


def test_pairs_use_only_clean_negatives():
    replies = [
        reply("pos1", 50, delta_op=True),
        reply("pos2", 60, delta_op=True),
        reply("pos3", 70, delta_op=True),
        reply("other", 50, delta_other=True),
        reply("unconf", 50, delta_unconfirmed=True),
        reply("sub", 50, delta_op_subthread=True),
        reply("short", 3),
        reply("n1", 20),
        reply("n2", 40),
    ]
    df, skipped = build_pairs([post("p", replies)], k=3, max_pos=2)
    assert not skipped
    assert df.pos_id.nunique() == 2  # max_pos caps the Δ replies used per post
    assert set(df.neg_id) == {"n1", "n2"}  # ambiguous and short replies are never negatives
    assert len(df) == 4  # 2 positives x min(k, 2 negatives)


def test_posts_without_usable_pairs_are_skipped():
    posts = [
        post("removed", [reply("pos", 50, delta_op=True), reply("n", 50)]) | {"removed": True},
        post("no_delta", [reply("n", 50)]),
        post("no_negs", [reply("pos", 50, delta_op=True), reply("other", 50, delta_other=True)]),
    ]
    df, skipped = build_pairs(posts)
    assert df.empty
    assert sum(skipped.values()) == 3


def test_pairs_are_deterministic():
    replies = [reply("pos", 50, delta_op=True)] + [reply(f"n{i}", 20 + i) for i in range(8)]
    a, _ = build_pairs([post("p", replies)], seed=1)
    b, _ = build_pairs([post("p", replies)], seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_split_keeps_each_post_in_one_split_and_is_stable():
    df = pd.DataFrame({"post_id": [f"p{i // 3}" for i in range(6000)]})
    out = assign_split(df, val_frac=0.1)
    assert out.groupby("post_id").split.nunique().max() == 1
    assert 0.07 < out[out.split == "val"].post_id.nunique() / 2000 < 0.13
    # adding posts does not move existing ones between splits
    more = assign_split(pd.concat([df, pd.DataFrame({"post_id": ["new1", "new2"]})]), val_frac=0.1)
    assert (more.split.iloc[: len(out)].to_numpy() == out.split.to_numpy()).all()
