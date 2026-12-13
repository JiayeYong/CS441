from __future__ import annotations

import os
from pathlib import Path

# repo root (src/deltacoach/paths.py -> parents[2]); override with DELTACOACH_ROOT
ROOT = Path(os.environ.get("DELTACOACH_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"

REDDIT_RAW = RAW / "reddit"
LISTING_FILE = REDDIT_RAW / "listing.jsonl"  # post metadata from listings
THREADS_DIR = REDDIT_RAW / "threads"  # one cached JSON per post
REDDIT_POSTS = PROCESSED / "reddit_posts.jsonl"  # parsed + labeled posts


def crawl_paths(tag: str | None = None) -> tuple[Path, Path, Path]:
    """(listing file, thread cache dir, parsed posts file) for a crawl; a tag keeps crawls separate.

    No tag = the 2026 test crawl; tag "train" = the 2022-2024 training crawl.
    """
    if not tag:
        return LISTING_FILE, THREADS_DIR, REDDIT_POSTS
    raw = RAW / f"reddit_{tag}"
    return raw / "listing.jsonl", raw / "threads", PROCESSED / f"reddit_{tag}_posts.jsonl"


HF_RAW = RAW / "hf" / "cmv_2017_2025"
HF_COMMENT_INFO = RAW / "hf" / "comment_info.jsonl"
POOLS_DIR = PROCESSED / "pools"


def ensure_dirs():
    for p in (REDDIT_RAW, THREADS_DIR, PROCESSED, HF_RAW, POOLS_DIR):
        p.mkdir(parents=True, exist_ok=True)
