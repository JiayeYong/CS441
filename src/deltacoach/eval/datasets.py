"""Load processed data as model-ready examples.

An *example* is a dict with at least ``post`` (title + body) and ``text`` (reply);
pools also carry ``n_words``, ``minutes_after_post`` and ``score`` metadata.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..paths import POOLS_DIR, PROCESSED

POOL_SETTINGS = ("random", "op_engaged", "length_matched")


def join_post(title: str, body: str) -> str:
    body = (body or "").strip()
    return f"{title.strip()}\n\n{body}" if body else title.strip()


def load_train_val(val_frac: float = 0.1, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """HF 2017-01..2024-05 pairs, split by post (each post appears in one split)."""
    df = pd.read_parquet(PROCESSED / "hf_pairs_train.parquet")
    df = df[df.keep].reset_index(drop=True)
    df["post"] = [join_post(t, b) for t, b in zip(df.title, df.post_text)]
    posts = df.post_id.unique()
    rng = np.random.default_rng(seed)
    val_posts = set(rng.choice(posts, size=int(len(posts) * val_frac), replace=False))
    is_val = df.post_id.isin(val_posts)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def load_hf_test() -> pd.DataFrame:
    """HF 2024-06..2025-12 pairs (later than all training data)."""
    df = pd.read_parquet(PROCESSED / "hf_pairs_test.parquet")
    df = df[df.keep].reset_index(drop=True)
    df["post"] = [join_post(t, b) for t, b in zip(df.title, df.post_text)]
    return df


def pairs_to_examples(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    pos = [{"post": p, "text": t, "n_words": n} for p, t, n in zip(df.post, df.pos_text, df.pos_words)]
    neg = [{"post": p, "text": t, "n_words": n} for p, t, n in zip(df.post, df.neg_text, df.neg_words)]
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
