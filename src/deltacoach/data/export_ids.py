"""Export the post / comment ids behind every dataset, so the data can be shared without its text.

    python -m deltacoach.data.export_ids          # -> data_ids/*.csv

Reddit's Data API terms do not allow redistributing post and comment text, so the repository
ships only ids; `data_ids/README.md` explains how to re-crawl the text from them.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from ..eval.datasets import join_post
from ..log import get_logger
from ..paths import POOLS_DIR, ROOT
from .rewrites import REWRITES
from .train_pairs import TRAIN_PAIRS

log = get_logger("export_ids")
OUT = ROOT / "data_ids"
SETTINGS = ("random", "op_engaged", "length_matched")


def train_pairs() -> pd.DataFrame:
    return pd.read_parquet(TRAIN_PAIRS, columns=["post_id", "pos_id", "neg_id", "split"])


def pools(setting: str) -> pd.DataFrame:
    rows = []
    with (POOLS_DIR / f"{setting}.jsonl").open() as f:
        for p in map(json.loads, f):
            rows += [
                {"post_id": p["post_id"], "comment_id": c["comment_id"], "label": c["label"]} for c in p["candidates"]
            ]
    return pd.DataFrame(rows)


def rewrites() -> pd.DataFrame:
    """One row per edited reply; post swaps also name the post the reply was moved to."""
    post_ids = {}
    for s in SETTINGS:
        with (POOLS_DIR / f"{s}.jsonl").open() as f:
            for p in map(json.loads, f):
                post_ids[join_post(p["title"], p["post_text"])] = p["post_id"]
    rows = []
    with REWRITES.open() as f:
        for r in map(json.loads, f):
            swap = post_ids.get(r["post"]) if r["edit"] == "post_swap" else None
            rows.append(
                {
                    "item_id": r["item_id"],
                    "edit": r["edit"],
                    "post_id": r["post_id"],
                    "comment_id": r["comment_id"],
                    "swap_post_id": swap,
                }
            )
    df = pd.DataFrame(rows)
    missing = df[(df.edit == "post_swap") & df.swap_post_id.isna()]
    if len(missing):
        raise ValueError(f"{len(missing)} post swaps could not be matched to a pool post")
    return df


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    OUT.mkdir(exist_ok=True)
    tables = {"train_pairs": train_pairs(), "rewrites": rewrites()}
    tables.update({f"test_pools_{s}": pools(s) for s in SETTINGS})
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        log.info(f"{name}: {len(df)} rows -> {OUT / f'{name}.csv'}")


if __name__ == "__main__":
    main()
