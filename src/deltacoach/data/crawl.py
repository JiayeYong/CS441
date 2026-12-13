"""Crawl r/changemyview.

    python -m deltacoach.data.crawl list [--sources new,search-delta,top-year]
    python -m deltacoach.data.crawl list-arctic --after 2026-01-01 --before 2026-07-01
    python -m deltacoach.data.crawl threads [--after 2026-01-01] [--min-age-days 7] [--ids-file f]
    python -m deltacoach.data.crawl parse
    # training crawl, kept separate from the test crawl:
    python -m deltacoach.data.crawl list-arctic --tag train --flair "Delta(s) from OP" --after 2022-01-01 --before 2024-06-01
    python -m deltacoach.data.crawl threads --tag train --flair Delta
    python -m deltacoach.data.crawl parse --tag train

Reddit listings only reach ~1000 posts back, so older post ids come from
Arctic Shift (list-arctic) or from an existing dataset (--ids-file);
the comment trees themselves are always fetched from the Reddit API.
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone

import requests

from ..log import get_logger
from ..paths import crawl_paths, ensure_dirs
from .labels import label_thread
from .reddit_api import RedditClient

log = get_logger("crawl")

SUB = "changemyview"
SOURCES = {
    "new": (f"/r/{SUB}/new", {}),
    "search-delta": (f"/r/{SUB}/search", {"q": 'flair:"Delta(s) from OP"', "restrict_sr": 1, "sort": "new"}),
    "top-year": (f"/r/{SUB}/top", {"t": "year"}),
    "top-month": (f"/r/{SUB}/top", {"t": "month"}),
    "controversial-year": (f"/r/{SUB}/controversial", {"t": "year"}),
}
LISTING_KEYS = ("id", "created_utc", "title", "num_comments", "link_flair_text", "removed_by_category", "selftext")


def ts(date_str):
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def day(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")


def load_listing(listing):
    rows = {}
    if listing.exists():
        with listing.open() as f:
            for line in f:
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


def save_listing(rows, listing):
    listing.parent.mkdir(parents=True, exist_ok=True)
    tmp = listing.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in sorted(rows.values(), key=lambda r: r["created_utc"]):
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, listing)


def listing_row(p, source):
    r = {k: p.get(k) for k in LISTING_KEYS}
    r["selftext"] = (r["selftext"] or "")[:20]  # only kept to detect [removed]
    r["source"] = source
    return r


# --------------------------------------------------------------------- list
def cmd_list(args):
    client = RedditClient()
    listing, _, _ = crawl_paths(args.tag)
    rows = load_listing(listing)
    for name in args.sources.split(","):
        path, params = SOURCES[name]
        got = [listing_row(p, name) for p in client.iter_listing(path, params)]
        new = sum(r["id"] not in rows for r in got)
        for r in got:
            rows.setdefault(r["id"], r).update(
                {k: r[k] for k in ("num_comments", "link_flair_text", "removed_by_category")}
            )
        span = f"{day(min(r['created_utc'] for r in got))} -> {day(max(r['created_utc'] for r in got))}" if got else "-"
        log.info(f"[{name}] {len(got)} posts ({span}), {new} new")
    save_listing(rows, listing)
    log.info(f"listing total: {len(rows)} posts -> {listing}")


def cmd_list_arctic(args):
    """Historical post ids from Arctic Shift (no auth; heavily rate limited)."""
    base = "https://arctic-shift.photon-reddit.com/api/posts/search"
    listing, _, _ = crawl_paths(args.tag)
    rows = load_listing(listing)
    after, end, n_new, fails, pages = ts(args.after), ts(args.before), 0, 0, 0
    done = [r["created_utc"] for r in rows.values() if r.get("source") == "arctic" and after <= r["created_utc"] < end]
    if done and args.resume:
        after = int(max(done)) + 1
        log.info(f"resuming after {day(after)} ({len(done)} posts already listed in range)")
    while after < end:
        r = requests.get(
            base,
            timeout=90,
            headers={"User-Agent": "python:deltacoach:v0.1"},
            params={
                "subreddit": SUB,
                "after": after,
                "before": end,
                "limit": 100,
                "sort": "asc",
                "fields": "id,created_utc,title,num_comments,link_flair_text,selftext",
                **({"link_flair_text": args.flair} if args.flair else {}),
            },
        )
        data = r.json().get("data") if r.headers.get("content-type", "").startswith("application/json") else None
        if data is None:
            fails += 1
            time.sleep(min(120, 5 * fails))
            continue
        fails = 0
        for p in data:
            if p["id"] not in rows:
                rows[p["id"]] = listing_row(p, "arctic")
                n_new += 1
        if len(data) < 100:
            break
        after = data[-1]["created_utc"] + 1
        log.info(f"  arctic: up to {day(after)}, +{n_new}")
        pages += 1
        if pages % 10 == 0:  # save as we go so `threads` can start on what is listed so far
            save_listing(rows, listing)
        time.sleep(2)
    save_listing(rows, listing)
    log.info(f"arctic: {n_new} new posts; listing total {len(rows)}")


# ------------------------------------------------------------------ threads
def select_ids(args):
    if args.ids_file:
        with open(args.ids_file) as f:
            return [line.strip() for line in f if line.strip()]
    rows = load_listing(crawl_paths(args.tag)[0]).values()
    lo = ts(args.after) if args.after else 0
    hi = min(ts(args.before) if args.before else 1 << 40, time.time() - args.min_age_days * 86400)
    keep = [
        r
        for r in rows
        if lo <= r["created_utc"] < hi
        and (r.get("num_comments") or 0) >= args.min_comments
        and not r.get("removed_by_category")
        and (r.get("selftext") or "").strip() not in ("[removed]", "[deleted]")
        and (not args.flair or args.flair.lower() in (r.get("link_flair_text") or "").lower())
    ]
    return [r["id"] for r in sorted(keep, key=lambda r: r["created_utc"], reverse=args.newest_first)]


def cmd_threads(args):
    threads_dir = crawl_paths(args.tag)[1]
    threads_dir.mkdir(parents=True, exist_ok=True)
    client = RedditClient()
    ids = select_ids(args)
    todo = [i for i in ids if not (threads_dir / f"{i}.json").exists()]
    n_cached = len(ids) - len(todo)
    if args.limit:
        todo = todo[: args.limit]
    log.info(f"{len(ids)} posts selected, {n_cached} cached, fetching {len(todo)}")
    t0, failed, n_skipped = time.time(), [], 0
    for k, pid in enumerate(todo, 1):
        if (threads_dir / f"{pid}.json").exists():  # another worker (crawling from the other end) got it
            n_skipped += 1
            continue
        try:
            th = client.fetch_thread(pid)
        except Exception as e:  # keep going; failed ids can be retried by rerunning
            failed.append(pid)
            log.info(f"  ! {pid}: {e}")
            continue
        tmp = threads_dir / f"{pid}.tmp"
        tmp.write_text(json.dumps(th))
        os.replace(tmp, threads_dir / f"{pid}.json")
        if k % 25 == 0 or k == len(todo):
            el = time.time() - t0
            log.info(
                f"  {k}/{len(todo)} posts | {client.n_requests} requests | {el / 60:.1f} min elapsed"
                f" | ETA {el / k * (len(todo) - k) / 60:.1f} min"
            )
    log.info(
        f"done: {len(todo) - len(failed) - n_skipped} fetched, {n_skipped} fetched by another worker, {len(failed)} failed"
    )


# -------------------------------------------------------------------- parse
def cmd_parse(args):
    _, threads_dir, posts_file = crawl_paths(args.tag)
    files = sorted(threads_dir.glob("*.json"))
    n = n_delta = 0
    tmp = posts_file.with_suffix(".tmp")
    with tmp.open("w") as f:
        for p in files:
            rec = label_thread(json.loads(p.read_text()))
            f.write(json.dumps(rec) + "\n")
            n += 1
            n_delta += rec["n_delta_op"] > 0
    os.replace(tmp, posts_file)
    log.info(f"parsed {n} threads ({n_delta} with an OP delta on a top-level reply) -> {posts_file}")


def main():
    ensure_dirs()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("list")
    a.add_argument("--sources", default="new", help=f"comma list of {list(SOURCES)}")
    a.set_defaults(func=cmd_list)
    a = sub.add_parser("list-arctic")
    a.add_argument("--after", required=True)
    a.add_argument("--before", required=True)
    a.add_argument("--flair", help='server-side flair filter, e.g. "Delta(s) from OP"')
    a.add_argument("--resume", action="store_true", help="continue after the newest post already listed")
    a.set_defaults(func=cmd_list_arctic)
    a = sub.add_parser("threads")
    a.add_argument("--after")
    a.add_argument("--before")
    a.add_argument("--min-age-days", type=float, default=7, help="let deltas settle before crawling")
    a.add_argument("--min-comments", type=int, default=10)
    a.add_argument("--ids-file", help="crawl these post ids instead of the listing")
    a.add_argument("--limit", type=int)
    a.set_defaults(func=cmd_threads)
    a = sub.add_parser("parse")
    a.set_defaults(func=cmd_parse)
    for a in sub.choices.values():
        a.add_argument("--tag", help='keep this crawl separate, e.g. "train" -> data/raw/reddit_train/')
    sub.choices["threads"].add_argument("--flair", help='only posts whose flair contains this, e.g. "Delta"')
    sub.choices["threads"].add_argument("--newest-first", action="store_true", help="crawl recent posts first")
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
