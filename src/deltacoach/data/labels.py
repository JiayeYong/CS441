"""Turn a cached thread into a labeled record of top-level replies.

A top-level reply is labeled delta_op=True when DeltaBot confirmed a delta
that the original poster (OP) awarded in a direct reply to it:

    top-level reply  <-  OP comment containing Δ/!delta  <-  DeltaBot "Confirmed: ..."
"""

from .text import DELETED, DELTA_RE, clean_comment, clean_post, n_words

BOTS = {"DeltaBot", "AutoModerator"}


def label_thread(thread):
    post = thread["post"]
    pid, op = post["id"], post["author"]
    cs = thread["comments"]
    by_id = {c["id"]: c for c in cs}
    kids = {}
    for c in cs:
        kids.setdefault(c["parent_id"], []).append(c)

    delta_op, delta_other, delta_unconfirmed = set(), set(), set()
    for c in cs:
        if c["author"] != "DeltaBot" or not (c["body"] or "").startswith("Confirmed"):
            continue
        award = by_id.get(c["parent_id"][3:])
        if not award:
            continue
        target = award["parent_id"][3:]
        (delta_op if award["author"] == op and op not in DELETED else delta_other).add(target)
    # OP wrote Δ/!delta under a reply but the DeltaBot confirmation is missing
    # (collapsed / rejected / bot downtime) -> ambiguous, never use as negative.
    for c in cs:
        if c["author"] == op and DELTA_RE.search(c["body"] or "") and c["parent_id"].startswith("t1_"):
            t = c["parent_id"][3:]
            if t not in delta_op:
                delta_unconfirmed.add(t)

    # Deltas earned deeper in a back-and-forth: flag the top-level reply that
    # starts that chain so it is never used as a negative.
    def top_ancestor(cid):
        for _ in range(500):
            c = by_id.get(cid)
            if c is None:
                return None
            if c["parent_id"].startswith("t3_"):
                return c
            cid = c["parent_id"][3:]
        return None

    sub_any, sub_same = set(), set()
    for t in delta_op | delta_unconfirmed:
        tc = by_id.get(t)
        if tc is None or tc["parent_id"].startswith("t3_"):
            continue
        anc = top_ancestor(t)
        if anc:
            sub_any.add(anc["id"])
            if anc["author"] == tc["author"]:
                sub_same.add(anc["id"])

    top = []
    for c in cs:
        if c["parent_id"] != f"t3_{pid}":
            continue
        body = c["body"] or ""
        if c["author"] in BOTS or c["author"] in DELETED or body.strip() in DELETED:
            continue
        if c["author"] == op or c.get("stickied") or c.get("distinguished"):
            continue
        clean = clean_comment(body)
        replies = kids.get(f"t1_{c['id']}", [])
        top.append(
            {
                "comment_id": c["id"],
                "text": clean,
                "text_raw": body,
                "n_words": n_words(clean),
                "created_utc": c["created_utc"],
                "minutes_after_post": round((c["created_utc"] - post["created_utc"]) / 60, 1),
                "score": c["score"],
                "edited": bool(c.get("edited")),
                "n_direct_replies": len(replies),
                "op_replied": any(r["author"] == op for r in replies),
                "delta_op": c["id"] in delta_op,
                "delta_other": c["id"] in delta_other and c["id"] not in delta_op,
                "delta_unconfirmed": c["id"] in delta_unconfirmed,
                "delta_op_subthread": c["id"] in sub_any,
                "delta_op_subthread_same_author": c["id"] in sub_same,
            }
        )
    top.sort(key=lambda r: r["created_utc"])
    kept = {r["comment_id"] for r in top}
    top_level_targets = {
        t for t in delta_op if by_id.get(t, {}).get("parent_id", "").startswith("t3_") or t not in by_id
    }
    return {
        "post_id": pid,
        "title": post["title"],
        "post_text": clean_post(post.get("selftext")),
        "post_text_raw": post.get("selftext"),
        "created_utc": post["created_utc"],
        "num_comments": post["num_comments"],
        "post_score": post["score"],
        "link_flair_text": post.get("link_flair_text"),
        "removed": bool(post.get("removed_by_category"))
        or (post.get("selftext") or "").strip() in ("[removed]", "[deleted]"),
        "op_deleted": op in DELETED,
        "n_top_level": len(top),
        "n_delta_op": sum(r["delta_op"] for r in top),
        "n_delta_op_any_depth": len(delta_op),
        "n_delta_target_missing": len(top_level_targets - kept),  # deleted/removed after the delta
        "n_unexpanded_children": thread.get("n_unexpanded_children", 0),
        "replies": top,
    }
