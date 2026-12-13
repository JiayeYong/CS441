"""Training pairs (post, Δ reply, non-Δ reply) from our own training crawl.

    python -m deltacoach.data.train_pairs --before 2024-06-01

Reads the parsed training crawl (`crawl parse --tag train`) and applies the same reply filters
as the test pools: direct replies with >= 10 words; ambiguous replies (Δ from another user,
unconfirmed Δ, Δ later in the sub-thread) are never negatives. Each post contributes up to
`--max-pos` Δ replies, each paired with `--k` random non-Δ replies of the same post.
Posts are split into train / val (10 %) by a hash of the post id, so no post is in both and the
split of a post does not change when more posts are crawled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from ..log import get_logger
from ..paths import PROCESSED, crawl_paths
from .pools import AMBIGUOUS

log = get_logger("train_pairs")
TRAIN_PAIRS = PROCESSED / "train_pairs.parquet"


def ts(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()


def build_pairs(posts, k: int = 3, max_pos: int = 2, min_words: int = 10, seed: int = 0):
    rows, skipped = [], Counter()
    for p in posts:
        if p["removed"] or p["op_deleted"]:
            skipped["removed post / OP deleted"] += 1
            continue
        valid = [r for r in p["replies"] if r["n_words"] >= min_words]
        positives = [r for r in valid if r["delta_op"]]
        negatives = [r for r in valid if not any(r[f] for f in AMBIGUOUS)]
        if not positives:
            skipped["no OP delta on a direct reply"] += 1
            continue
        if not negatives:
            skipped["no usable negatives"] += 1
            continue
        rng = random.Random(f"{seed}-{p['post_id']}")
        for pos in rng.sample(positives, min(max_pos, len(positives))):
            for neg in rng.sample(negatives, min(k, len(negatives))):
                rows.append(
                    {
                        "post_id": p["post_id"],
                        "title": p["title"],
                        "post_text": p["post_text"],
                        "created_utc": p["created_utc"],
                        "pos_id": pos["comment_id"],
                        "pos_text": pos["text"],
                        "pos_words": pos["n_words"],
                        "pos_score": pos["score"],
                        "pos_minutes": pos["minutes_after_post"],
                        "neg_id": neg["comment_id"],
                        "neg_text": neg["text"],
                        "neg_words": neg["n_words"],
                        "neg_score": neg["score"],
                        "neg_minutes": neg["minutes_after_post"],
                    }
                )
    return pd.DataFrame(rows), skipped


def is_val(post_id: str, val_frac: float = 0.1) -> bool:
    h = int(hashlib.sha256(post_id.encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < val_frac


def assign_split(df: pd.DataFrame, val_frac: float = 0.1) -> pd.DataFrame:
    return df.assign(split=["val" if is_val(p, val_frac) else "train" for p in df.post_id])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--after")
    ap.add_argument("--before", default="2024-06-01", help="keep training data before the test period")
    ap.add_argument("--k", type=int, default=3, help="negatives per Δ reply")
    ap.add_argument("--max-pos", type=int, default=2, help="Δ replies used per post")
    ap.add_argument("--min-words", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lo, hi = ts(a.after) if a.after else 0, ts(a.before)
    with crawl_paths("train")[2].open() as f:
        posts = [p for p in map(json.loads, f) if lo <= p["created_utc"] < hi]
    df, skipped = build_pairs(posts, a.k, a.max_pos, a.min_words, a.seed)
    df = assign_split(df)
    df.to_parquet(TRAIN_PAIRS, index=False)
    by = df.groupby("split")
    log.info(f"{len(posts)} posts -> {df.post_id.nunique()} with pairs; pairs {by.size().to_dict()}")
    log.info(
        f"posts per split {by.post_id.nunique().to_dict()}; Δ reply longer in {(df.pos_words > df.neg_words).mean():.1%}"
    )
    log.info(f"skipped: {dict(skipped)} -> {TRAIN_PAIRS}")


if __name__ == "__main__":
    main()
