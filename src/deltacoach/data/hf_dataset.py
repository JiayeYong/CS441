"""Training pairs from the public HF dataset simonycl/cmv_2017_2025, verified against Reddit.

    python -m deltacoach.data.hf_dataset download        # ~120 MB parquet
    python -m deltacoach.data.hf_dataset check-parents   # Reddit /api/info: which replies are top-level
    python -m deltacoach.data.hf_dataset build           # cleaned pairs -> data/processed/hf_pairs_*.parquet
    python -m deltacoach.data.hf_dataset all

Each row = one post + one OP-delta reply (positive) + one non-delta reply (negative).
Known quirks (see README): negatives were picked with a lower score than the
positive in 100% of rows, so upvotes are not a valid baseline on this data, and
a few negatives are nested replies rather than top-level ones (check-parents).
The post ids are also exported so the same posts can be re-crawled and re-labelled with
`python -m deltacoach.data.crawl threads --ids-file ...`.
"""

import argparse
import json
import os

import pandas as pd
import requests

from ..log import get_logger
from ..paths import HF_COMMENT_INFO, HF_RAW, PROCESSED, ensure_dirs
from .reddit_api import RedditClient
from .text import DELETED, clean_comment, clean_post, n_words

log = get_logger("hf_dataset")

REPO = "simonycl/cmv_2017_2025"
SPLITS = ("train", "test")


def cmd_download(args):
    for s in SPLITS:
        out = HF_RAW / f"{s}.parquet"
        if out.exists():
            log.info(f"{out} exists")
            continue
        url = f"https://huggingface.co/datasets/{REPO}/resolve/main/data/{s}-00000-of-00001.parquet"
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            tmp = out.with_suffix(".tmp")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        os.replace(tmp, out)
        log.info(f"downloaded {out} ({out.stat().st_size / 1e6:.0f} MB)")


def load_info():
    info = {}
    if HF_COMMENT_INFO.exists():
        with HF_COMMENT_INFO.open() as f:
            for line in f:
                r = json.loads(line)
                info[r["id"]] = r
    return info


def cmd_check_parents(args):
    ids = set()
    for s in SPLITS:
        df = pd.read_parquet(HF_RAW / f"{s}.parquet", columns=["positive_comment_id", "negative_comment_id"])
        ids |= set(df.positive_comment_id) | set(df.negative_comment_id)
    info = load_info()
    todo = sorted(ids - set(info))
    log.info(f"{len(ids)} comment ids, {len(info)} cached, querying {len(todo)} (~{len(todo) / 100 / 90:.0f} min)")
    client = RedditClient()
    with HF_COMMENT_INFO.open("a") as f:
        for i in range(0, len(todo), 100):
            batch = todo[i : i + 100]
            got = {c["id"]: c for c in client.info([f"t1_{x}" for x in batch])}
            for cid in batch:
                c = got.get(cid)
                rec = {"id": cid, "found": c is not None}
                if c:
                    rec.update(
                        parent_id=c["parent_id"],
                        link_id=c["link_id"],
                        score=c["score"],
                        body_status=c["body"] if c["body"] in DELETED else "ok",
                    )
                f.write(json.dumps(rec) + "\n")
            if (i // 100) % 50 == 0:
                log.info(f"  {i + len(batch)}/{len(todo)}")
    log.info("done")


def cmd_build(args):
    info = load_info()

    def top_level(cid):
        r = info.get(cid)
        if r is None or not r.get("found"):
            return None  # unknown
        return r["parent_id"].startswith("t3_")

    for s in SPLITS:
        df = pd.read_parquet(HF_RAW / f"{s}.parquet")
        out = pd.DataFrame(
            {
                "split": s,
                "post_id": df.post_id,
                "title": df.post_title,
                "post_text": df.post_text.map(clean_post),
                "created_utc": df.post_timestamp,
                "pos_id": df.positive_comment_id,
                "pos_text": df.positive.map(clean_comment),
                "neg_id": df.negative_comment_id,
                "neg_text": df.negative.map(clean_comment),
                "pos_score": df.positive_comment_score,
                "neg_score": df.negative_comment_score,
            }
        )
        out["pos_words"] = out.pos_text.map(n_words)
        out["neg_words"] = out.neg_text.map(n_words)
        out["pos_top_level"] = out.pos_id.map(top_level)
        out["neg_top_level"] = out.neg_id.map(top_level)
        # keep rows where both replies are top-level (or unknown when parents were not checked)
        # unknown (None) top-level status counts as kept, only a confirmed nested reply is dropped
        out["keep"] = (
            (out.pos_words > 0) & (out.neg_words > 0) & out.pos_top_level.ne(False) & out.neg_top_level.ne(False)
        )
        path = PROCESSED / f"hf_pairs_{s}.parquet"
        out.to_parquet(path, index=False)
        (PROCESSED / f"hf_post_ids_{s}.txt").write_text("\n".join(out.post_id) + "\n")
        k = out[out.keep]
        log.info(
            f"[{s}] {len(out)} pairs, keep {len(k)} | dropped nested neg: {out.neg_top_level.eq(False).sum()}"
            f" nested pos: {out.pos_top_level.eq(False).sum()} | "
            f"length baseline (pos longer) on kept: {(k.pos_words > k.neg_words).mean():.3f} -> {path}"
        )


def main():
    ensure_dirs()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["download", "check-parents", "build", "all"])
    args = ap.parse_args()
    steps = {
        "download": [cmd_download],
        "check-parents": [cmd_check_parents],
        "build": [cmd_build],
        "all": [cmd_download, cmd_check_parents, cmd_build],
    }[args.cmd]
    for f in steps:
        f(args)


if __name__ == "__main__":
    main()
