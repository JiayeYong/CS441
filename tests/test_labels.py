from deltacoach.data.labels import label_thread

POST = {
    "id": "p1",
    "title": "CMV: x",
    "selftext": "body",
    "author": "op",
    "created_utc": 1000,
    "num_comments": 10,
    "score": 5,
}


def c(cid, parent, author, body, t=1100, **kw):
    return {"id": cid, "parent_id": parent, "author": author, "body": body, "created_utc": t, "score": 1, **kw}


def make_thread():
    comments = [
        # A: OP awards a confirmed delta directly
        c("a", "t3_p1", "alice", "Argument A is long enough."),
        c("a1", "t1_a", "op", "Good point, here is a Δ because of X."),
        c("a2", "t1_a1", "DeltaBot", "Confirmed: 1 delta awarded to /u/alice"),
        # B: OP replied but no delta
        c("b", "t3_p1", "bob", "Argument B."),
        c("b1", "t1_b", "op", "I disagree."),
        # C: delta from another user, not OP
        c("c", "t3_p1", "carol", "Argument C."),
        c("c1", "t1_c", "dave", "!delta nice"),
        c("c2", "t1_c1", "DeltaBot", "Confirmed: 1 delta awarded to /u/carol"),
        # D: OP awards a delta deep in D's sub-thread, to D's author
        c("d", "t3_p1", "dan", "Argument D."),
        c("d1", "t1_d", "op", "But what about Y?"),
        c("d2", "t1_d1", "dan", "Y is handled by Z."),
        c("d3", "t1_d2", "op", "Fair, Δ"),
        c("d4", "t1_d3", "DeltaBot", "Confirmed: 1 delta awarded to /u/dan"),
        # E: OP typed a delta but no DeltaBot confirmation is present
        c("e", "t3_p1", "erin", "Argument E."),
        c("e1", "t1_e", "op", "Δ for this"),
        # filtered top-level comments
        c("f", "t3_p1", "[deleted]", "[removed]"),
        c("g", "t3_p1", "AutoModerator", "Rules reminder"),
        c("h", "t3_p1", "op", "OP clarifies"),
        c("s", "t3_p1", "DeltaBot", "/u/op (OP) has awarded 2 delta(s) in this post."),
    ]
    return {"post": POST, "comments": comments, "n_unexpanded_children": 0}


def test_labels():
    rec = label_thread(make_thread())
    by = {r["comment_id"]: r for r in rec["replies"]}
    assert set(by) == {"a", "b", "c", "d", "e"}
    assert by["a"]["delta_op"] and not by["a"]["delta_other"]
    assert not by["b"]["delta_op"] and by["b"]["op_replied"]
    assert by["c"]["delta_other"] and not by["c"]["delta_op"]
    assert by["d"]["delta_op_subthread"] and by["d"]["delta_op_subthread_same_author"] and not by["d"]["delta_op"]
    assert by["e"]["delta_unconfirmed"] and not by["e"]["delta_op"]
    assert rec["n_delta_op"] == 1 and rec["n_delta_op_any_depth"] == 2


def test_leakage_removed_from_reply_text():
    t = make_thread()
    t["comments"][0]["body"] = "Argument A.\n\nEdit: thanks for the delta!"
    rec = label_thread(t)
    a = next(r for r in rec["replies"] if r["comment_id"] == "a")
    assert "delta" not in a["text"].lower()


def test_deleted_delta_target_is_counted_missing():
    t = make_thread()
    t["comments"][0].update(author="[deleted]", body="[removed]")
    rec = label_thread(t)
    assert rec["n_delta_op"] == 0 and rec["n_delta_target_missing"] == 1
