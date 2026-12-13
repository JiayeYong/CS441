"""Minimal Reddit OAuth client (application-only) with rate limiting and retries.

Free tier: 1000 requests per 10-minute window per client id (~100/min).
We pace requests at >= 0.65s and also back off when the server says the
window is nearly used up.
"""

import os
import re
import time

import requests

from ..paths import ROOT

TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
API = "https://oauth.reddit.com"

POST_FIELDS = (
    "id",
    "title",
    "selftext",
    "author",
    "created_utc",
    "num_comments",
    "score",
    "upvote_ratio",
    "link_flair_text",
    "removed_by_category",
    "permalink",
    "over_18",
)
OP_SUMMARY_RE = re.compile(r"\(OP\) has awarded (\d+) delta", re.I)
COMMENT_FIELDS = (
    "id",
    "parent_id",
    "link_id",
    "author",
    "body",
    "created_utc",
    "score",
    "edited",
    "stickied",
    "distinguished",
    "controversiality",
    "depth",
)


def load_env(path=ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))


def slim(d, fields):
    return {k: d.get(k) for k in fields}


class RedditClient:
    def __init__(self, min_interval=0.65):
        load_env()
        self.cid = os.environ["REDDIT_CLIENT_ID"]
        self.secret = os.environ["REDDIT_CLIENT_SECRET"]
        self.ua = os.environ.get("REDDIT_USER_AGENT", "python:deltacoach:v0.1")
        self.min_interval = min_interval
        self.session = requests.Session()
        self.session.headers["User-Agent"] = self.ua
        self.token, self.token_exp, self._last = None, 0.0, 0.0
        self.n_requests = 0

    # ---------------------------------------------------------------- core
    def _auth(self):
        r = self.session.post(
            TOKEN_URL, auth=(self.cid, self.secret), data={"grant_type": "client_credentials"}, timeout=60
        )
        r.raise_for_status()
        j = r.json()
        self.token = j["access_token"]
        self.token_exp = time.time() + j.get("expires_in", 3600) - 300

    def get(self, path, params=None, max_tries=8):
        params = {"raw_json": 1, **(params or {})}
        for attempt in range(max_tries):
            if not self.token or time.time() > self.token_exp:
                self._auth()
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.session.get(
                    API + path, params=params, timeout=90, headers={"Authorization": f"bearer {self.token}"}
                )
            except requests.RequestException:
                time.sleep(min(60, 2**attempt))
                continue
            self.n_requests += 1
            if r.status_code == 401:
                self.token = None
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                reset = float(r.headers.get("x-ratelimit-reset") or 0)
                time.sleep(max(min(reset, 600), min(60, 2**attempt)))
                continue
            r.raise_for_status()
            self._respect_ratelimit(r.headers)
            try:
                return r.json()
            except ValueError:
                time.sleep(min(60, 2**attempt))
        raise RuntimeError(f"GET {path} failed after {max_tries} tries")

    @staticmethod
    def _respect_ratelimit(h):
        try:
            remaining = float(h.get("x-ratelimit-remaining", 100))
            reset = float(h.get("x-ratelimit-reset", 0))
        except ValueError:
            return
        if remaining < 10 and reset > 0:
            time.sleep(reset + 1)

    # ------------------------------------------------------------ helpers
    def iter_listing(self, path, params=None, max_pages=10):
        """Yield post dicts from a listing; Reddit caps listings at ~1000 items."""
        after = None
        for _ in range(max_pages):
            p = {"limit": 100, **(params or {})}
            if after:
                p["after"] = after
            j = self.get(path, p)
            kids = j["data"]["children"]
            for k in kids:
                yield k["data"]
            after = j["data"].get("after")
            if not after or not kids:
                break

    def info(self, fullnames):
        """Look up up to 100 things (t1_/t3_ fullnames) per call."""
        out = []
        for i in range(0, len(fullnames), 100):
            j = self.get("/api/info", {"id": ",".join(fullnames[i : i + 100])})
            out += [c["data"] for c in j["data"]["children"]]
        return out

    def fetch_thread(self, post_id, shallow_depth=2, max_shallow_calls=40, max_deep_calls=30):
        """Fetch a post and the parts of its comment tree needed for labels.

        Collapsed "load more comments" stubs are expanded via /api/morechildren,
        batching up to 100 ids from different stubs per call, shallowest first:
          * depth <= shallow_depth is always expanded: top-level replies (0),
            OP's answers to them (1) and DeltaBot confirmations (2);
          * deeper stubs are expanded only while DeltaBot's sticky says OP
            awarded more deltas than we have found so far.
        "Continue this thread" stubs (no child ids, ~10 levels down) are skipped.
        """
        j = self.get(f"/comments/{post_id}", {"limit": 500, "depth": 10})
        post = j[0]["data"]["children"][0]["data"]
        op = post.get("author")
        comments, pending = {}, {}  # pending: child id -> depth of its stub

        def add(thing):
            if thing["kind"] == "t1":
                d = thing["data"]
                replies = d.get("replies")
                comments[d["id"]] = slim(d, COMMENT_FIELDS)
                pending.pop(d["id"], None)
                if isinstance(replies, dict):
                    for ch in replies["data"]["children"]:
                        add(ch)
            elif thing["kind"] == "more":
                for cid in thing["data"].get("children", []):
                    if cid not in comments:
                        pending[cid] = thing["data"].get("depth", 0)

        for ch in j[1]["data"]["children"]:
            add(ch)

        def deltas_missing():
            claimed = 0
            for c in comments.values():
                if c["author"] == "DeltaBot" and c["parent_id"].startswith("t3_"):
                    m = OP_SUMMARY_RE.search(c["body"] or "")
                    if m:
                        claimed = max(claimed, int(m.group(1)))
            found = sum(
                1
                for c in comments.values()
                if c["author"] == "DeltaBot"
                and (c["body"] or "").startswith("Confirmed")
                and comments.get(c["parent_id"][3:], {}).get("author") == op
            )
            return claimed > found

        calls = {"shallow": 0, "deep": 0}
        while pending:
            depth = min(pending.values())
            kind = "shallow" if depth <= shallow_depth else "deep"
            if kind == "shallow" and calls["shallow"] >= max_shallow_calls:
                break
            if kind == "deep" and (calls["deep"] >= max_deep_calls or not deltas_missing()):
                break
            batch = sorted(pending, key=pending.get)[:100]
            r = self.get(
                "/api/morechildren",
                {
                    "link_id": f"t3_{post_id}",
                    "children": ",".join(batch),
                    "api_type": "json",
                    "limit_children": "false",
                },
            )
            calls[kind] += 1
            for cid in batch:  # never re-request ids the API did not return
                pending.pop(cid, None)
            for th in r.get("json", {}).get("data", {}).get("things", []):
                add(th)
        return {
            "post": slim(post, POST_FIELDS),
            "comments": list(comments.values()),
            "n_more_calls": calls["shallow"] + calls["deep"],
            "n_unexpanded_children": len(pending),
            "n_unexpanded_shallow": sum(d <= shallow_depth for d in pending.values()),
            "fetched_utc": int(time.time()),
        }
