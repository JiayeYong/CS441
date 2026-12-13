"""Where does a model beat the length baseline? Slice analysis on the 2026 random pools.

    python -m deltacoach.eval.analysis --model ce_ce_base

Writes results/analysis.md with Hit@3 by slice and a few concrete wins/losses.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..log import get_logger
from ..paths import ROOT
from .datasets import load_pools

RESULTS = ROOT / "results"
log = get_logger("analysis")


def per_pool_frame(model: str, setting: str = "random") -> pd.DataFrame:
    pools = load_pools(setting)
    per_m = np.load(RESULTS / "predictions" / model / f"pools_{setting}_per_item.npz")
    per_l = np.load(RESULTS / "predictions" / "length" / f"pools_{setting}_per_item.npz")
    rows = []
    for i, p in enumerate(pools):
        pos = next(c for c in p["candidates"] if c["label"] == 1)
        negs = [c for c in p["candidates"] if c["label"] == 0]
        rows.append(
            {
                "post_id": p["post_id"],
                "month": datetime.fromtimestamp(p["created_utc"], timezone.utc).strftime("%Y-%m"),
                "pos_words": pos["n_words"],
                "pos_is_longest": pos["n_words"] > max(c["n_words"] for c in negs),
                "n_delta_in_post": p["n_delta_in_post"],
                "hit3_model": per_m["hit@3"][i],
                "hit3_length": per_l["hit@3"][i],
            }
        )
    df = pd.DataFrame(rows)
    df["source"] = np.where(df.month < "2026-07", "Jan-Jun (top of year)", "Jul-Dec (all posts)")
    df["n_delta_in_post"] = np.where(df.n_delta_in_post >= 3, "3+", df.n_delta_in_post.astype(str))
    df["pos_len_bin"] = pd.qcut(df.pos_words, 4, labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
    return df


def slice_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col, observed=True)
    out = g.agg(n=("post_id", "size"), model=("hit3_model", "mean"), length=("hit3_length", "mean"))
    out["model - length"] = out.model - out.length
    return out.round(3).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ce_ce_base")
    a = ap.parse_args()
    df = per_pool_frame(a.model)
    parts = [f"# Slice analysis: `{a.model}` vs length (2026 random pools, Hit@3)", ""]
    for col, title in [
        ("pos_len_bin", "Length of the Δ reply (quartiles)"),
        ("pos_is_longest", "Δ reply is the longest in its pool"),
        ("source", "Post source"),
        ("n_delta_in_post", "Number of Δ replies in the post"),
    ]:
        t = slice_table(df, col)
        parts += [f"## {title}", "", t.to_markdown(index=False), ""]
    md = "\n".join(parts)
    (RESULTS / "analysis.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
