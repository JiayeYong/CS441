"""Load processed data as model-ready examples.

An *example* is a dict with at least ``post`` (title + body) and ``text`` (reply);
pools and crawled training pairs also carry ``n_words``, ``minutes_after_post`` and ``score``.
"""

from __future__ import annotations

import json

import pandas as pd

from ..paths import POOLS_DIR, PROCESSED

POOL_SETTINGS = ("random", "op_engaged", "length_matched")


def join_post(title: str, body: str) -> str:
    body = (body or "").strip()
    return f"{title.strip()}\n\n{body}" if body else title.strip()


def load_train_val() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Crawled 2022-01..2024-05 pairs (`data.train_pairs`), split by post (each post in one split)."""
    df = pd.read_parquet(PROCESSED / "train_pairs.parquet")
    df["post"] = [join_post(t, b) for t, b in zip(df.title, df.post_text)]
    return df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)


def pairs_to_examples(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    pos = [{"post": p, "text": t, "n_words": n} for p, t, n in zip(df.post, df.pos_text, df.pos_words)]
    neg = [{"post": p, "text": t, "n_words": n} for p, t, n in zip(df.post, df.neg_text, df.neg_words)]
    for side, rows in (("pos", pos), ("neg", neg)):  # crawled pairs also carry reply metadata
        for key, col in (("score", f"{side}_score"), ("minutes_after_post", f"{side}_minutes")):
            if col in df:
                for r, v in zip(rows, df[col]):
                    r[key] = v
    return pos, neg


def load_pools(setting: str) -> list[dict]:
    pools = []
    with (POOLS_DIR / f"{setting}.jsonl").open() as f:
        for line in f:
            p = json.loads(line)
            post = join_post(p["title"], p["post_text"])
            p["examples"] = [{"post": post, **c} for c in p["candidates"]]
            pools.append(p)
    return pools
