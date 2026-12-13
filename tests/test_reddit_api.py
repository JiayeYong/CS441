"""fetch_thread against a fake API (no network)."""

import pytest

from deltacoach.data.reddit_api import RedditClient


def t1(cid, parent, author="u", body="x", depth=0, replies=None):
    return {
        "kind": "t1",
        "data": {
            "id": cid,
            "parent_id": parent,
            "link_id": "t3_p",
            "author": author,
            "body": body,
            "created_utc": 1,
            "score": 1,
            "depth": depth,
            "replies": {"data": {"children": replies or []}} if replies else "",
        },
    }


def more(children, depth, parent):
    return {"kind": "more", "data": {"children": children, "depth": depth, "parent_id": parent, "count": len(children)}}


class FakeClient(RedditClient):
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def get(self, path, params=None, max_tries=8):
        self.calls.append((path, params))
        if path.startswith("/comments/"):
            return self.pages["tree"]
        return {
            "json": {
                "data": {
                    "things": [self.pages["more"][c] for c in params["children"].split(",") if c in self.pages["more"]]
                }
            }
        }


@pytest.fixture
def pages():
    post = {
        "kind": "t3",
        "data": {
            "id": "p",
            "title": "t",
            "selftext": "s",
            "author": "op",
            "created_utc": 0,
            "num_comments": 5,
            "score": 1,
        },
    }
    tree = [
        t1("a", "t3_p", replies=[more(["a1"], 1, "t1_a")]),
        more(["b"], 0, "t3_p"),
        t1(
            "c",
            "t3_p",
            depth=0,
            replies=[
                t1("c1", "t1_c", depth=1, replies=[t1("c2", "t1_c1", depth=2, replies=[more(["deep"], 3, "t1_c2")])])
            ],
        ),
    ]
    return {
        "tree": [{"data": {"children": [post]}}, {"data": {"children": tree}}],
        "more": {"a1": t1("a1", "t1_a", depth=1), "b": t1("b", "t3_p"), "deep": t1("deep", "t1_c2", depth=3)},
    }


def test_shallow_stubs_expanded_in_one_batched_call(pages):
    client = FakeClient(pages)
    th = client.fetch_thread("p")
    ids = {c["id"] for c in th["comments"]}
    assert {"a", "a1", "b", "c", "c1", "c2"} <= ids
    more_calls = [c for c in client.calls if c[0] == "/api/morechildren"]
    assert len(more_calls) == 1  # a1, b (and spare capacity for deep) in one call
    assert th["n_unexpanded_shallow"] == 0


def _only_deep_stub(pages):
    pages["tree"][1]["data"]["children"] = pages["tree"][1]["data"]["children"][2:]  # keep only c-chain
    return pages


def test_deep_stubs_skipped_when_no_delta_missing(pages):
    client = FakeClient(_only_deep_stub(pages))
    th = client.fetch_thread("p")
    assert not [c for c in client.calls if c[0] == "/api/morechildren"]
    assert th["n_unexpanded_children"] == 1


def test_deep_stubs_expanded_when_deltas_missing(pages):
    pages = _only_deep_stub(pages)
    sticky = t1("s", "t3_p", author="DeltaBot", body="/u/op (OP) has awarded 1 delta(s) in this post.")
    pages["tree"][1]["data"]["children"].append(sticky)
    th = FakeClient(pages).fetch_thread("p")
    assert "deep" in {c["id"] for c in th["comments"]}
