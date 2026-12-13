"""Build ranking pools (1 delta reply + k non-delta replies per post) from crawled posts.

    python -m deltacoach.pools --after 2026-01-01

Settings (all from the same post):
  random          k random non-delta top-level replies
  op_engaged      non-delta replies OP answered (OP saw them and was not persuaded)
  length_matched  k non-delta replies closest in length to the delta reply

Replies that are ambiguous are never negatives: deltas from other users,
OP deltas without a DeltaBot confirmation, and top-level replies whose
sub-thread later earned an OP delta.
"""

import argparse
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone

from ..log import get_logger
from ..paths import POOLS_DIR, REDDIT_POSTS, ensure_dirs

log = get_logger("pools")

AMBIGUOUS = ("delta_op", "delta_other", "delta_unconfirmed", "delta_op_subthread")
CAND_KEYS = ("comment_id", "text", "n_words", "minutes_after_post", "score", "op_replied")


def ts(s):
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()


def hit_at(cands, key, k=3):
    """1 if the positive is in the top-k when ranking by key (ties -> worst case)."""
    pos = next(c for c in cands if c["label"] == 1)
    better = sum(c[key] > pos[key] for c in cands)
    ties = sum(c[key] == pos[key] for c in cands if c["label"] == 0)
    return int(better + ties < k)


def build(args):
    lo = ts(args.after) if args.after else 0
    hi = ts(args.before) if args.before else float("inf")
    ks = {"random": args.k, "op_engaged": args.k_op, "length_matched": args.k}
    pools = {s: [] for s in ks}
    skipped = Counter()
    with REDDIT_POSTS.open() as f:
        posts = [json.loads(line) for line in f]
    for p in posts:
        if not lo <= p["created_utc"] < hi:
            continue
        if p["removed"] or p["op_deleted"]:
            skipped["removed post / OP deleted"] += 1
            continue
        valid = [r for r in p["replies"] if r["n_words"] >= args.min_words]
        positives = [r for r in valid if r["delta_op"]]
        if not positives:
            skipped["no OP delta on a top-level reply"] += 1
            continue
        negatives = [r for r in valid if not any(r[f] for f in AMBIGUOUS)]
        rng = random.Random(f"{args.seed}-{p['post_id']}")
        pos = rng.choice(positives)
        cand_negs = {
            "random": rng.sample(negatives, ks["random"]) if len(negatives) >= ks["random"] else None,
            "op_engaged": None,
            "length_matched": None,
        }
        eng = [r for r in negatives if r["op_replied"]]
        if len(eng) >= ks["op_engaged"]:
            cand_negs["op_engaged"] = rng.sample(eng, ks["op_engaged"])
        if len(negatives) >= ks["length_matched"]:
            lp = math.log1p(pos["n_words"])
            cand_negs["length_matched"] = sorted(negatives, key=lambda r: abs(math.log1p(r["n_words"]) - lp))[
                : ks["length_matched"]
            ]
        for s, negs in cand_negs.items():
            if negs is None:
                skipped[f"{s}: < {ks[s]} usable negatives"] += 1
                continue
            cands = [{**{k: pos[k] for k in CAND_KEYS}, "label": 1}] + [
                {**{k: r[k] for k in CAND_KEYS}, "label": 0} for r in negs
            ]
            rng.shuffle(cands)
            pools[s].append(
                {
                    "post_id": p["post_id"],
                    "title": p["title"],
                    "post_text": p["post_text"],
                    "created_utc": p["created_utc"],
                    "setting": s,
                    "n_delta_in_post": len(positives),
                    "candidates": cands,
                }
            )

    summary = {"args": vars(args), "skipped": dict(skipped), "settings": {}}
    for s, ps in pools.items():
        path = POOLS_DIR / f"{s}.jsonl"
        with path.open("w") as f:
            for x in ps:
                f.write(json.dumps(x) + "\n")
        n = len(ps)
        stats = {"n_pools": n, "pool_size": ks[s] + 1, "random_hit@3": round(3 / (ks[s] + 1), 3)}
        if n:
            stats["length_hit@3"] = round(sum(hit_at(x["candidates"], "n_words") for x in ps) / n, 3)
            stats["upvotes_hit@3 (post-hoc, reference only)"] = round(
                sum(hit_at(x["candidates"], "score") for x in ps) / n, 3
            )
            stats["earliest_hit@3"] = round(
                sum(hit_at([{**c, "neg_t": -c["minutes_after_post"]} for c in x["candidates"]], "neg_t") for x in ps)
                / n,
                3,
            )
        summary["settings"][s] = stats
        log.info(f"[{s}] {stats} -> {path}")
    (POOLS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info(f"skipped: {dict(skipped)}")


def main():
    ensure_dirs()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--after", help="post date lower bound, YYYY-MM-DD")
    ap.add_argument("--before")
    ap.add_argument("--k", type=int, default=9, help="negatives per pool (random / length_matched)")
    ap.add_argument("--k-op", type=int, default=9, help="negatives per pool for op_engaged")
    ap.add_argument("--min-words", type=int, default=10, help="drop very short replies from pools")
    ap.add_argument("--seed", type=int, default=0)
    build(ap.parse_args())


if __name__ == "__main__":
    main()
