# Data card

All data comes from r/changemyview (CMV). A reply "earns a Δ" when the original poster
(OP) awards a delta in a direct reply to it and DeltaBot confirms it
(`Confirmed: 1 delta awarded to /u/...`). Deltas awarded by other users do not count.

All data is collected by our crawler (`deltacoach.data.crawl`): comment trees come from the
official Reddit Data API (free tier, OAuth, ~100 requests/min) and labels from our own pipeline.

| Split | Period | Source | Unit | Size (after cleaning) |
|---|---|---|---|---|
| train | 2022-01 → 2024-05 | our crawl (`--tag train`) | (post, Δ reply, non-Δ reply) | 10,320 pairs (2,570 posts) |
| val | same period, ~10 % of posts (hash of post id) | same | pair | 1,153 pairs (286 posts) |
| **test (self-built)** | 2026-01 → 2026-12 | our crawl | 1 Δ + 9 non-Δ top-level replies | see §2 |
| rewrites (self-built) | 2026 | edits of real Δ replies from the test pools | (original, edited) | see the report §3.2 |

Training and test posts are 19 months apart, so no post or reply appears in two splits.

## 1. Training crawl (2022-01 → 2024-05)

Reddit's own listings reach back only ~1,000 posts, so older post ids are found with the
[Arctic Shift](https://arctic-shift.photon-reddit.com) archive search (no account needed), filtered
server-side to the "Delta(s) from OP" flair, which DeltaBot sets on a post once OP has awarded a
delta. Only the ids are taken from the archive: every comment tree is then fetched from the Reddit
API with the same code as the test crawl (§2), and labelled with the same rules.

```
make crawl-train   # list ids -> fetch threads -> parse -> build pairs
```

Crawl of 2026-12-13 (1.8 h with two workers sharing the API budget, 0 failures):

| | count |
|---|---|
| Δ-flaired post ids listed, 2022-01-01 → 2024-05-31 | 9,925 |
| … with ≥10 comments and not removed at archive time → threads fetched | 8,459 |
| comments fetched (median 98 per thread), API calls | 1,403,373, 10,387 |
| post later deleted or removed, or OP's account deleted (OP's deltas cannot be verified) | 3,669 |
| no OP Δ on a usable direct reply (the Δ went to a nested reply, or the reply was deleted or < 10 words) | 1,925 |
| no usable negative | 9 |
| **posts with pairs** | **2,856** |

**Pairs.** Each post contributes up to 2 Δ replies, each paired with 3 random non-Δ direct
replies of the same post (≥10 words; ambiguous replies are never negatives, as in §4):
11,473 pairs. Negatives are **not** selected by score: the Δ reply has the higher final score
in 74.6 % of pairs, so the upvote reference rule can be evaluated on val too.

**Length bias.** The Δ reply is longer than the non-Δ reply in 70.8 % of pairs; median 146 vs
73 words. "Pick the longer reply" is a strong baseline that every model must beat.

**Selection.** Only posts whose OP awarded at least one delta are crawled (a post without one
gives no positive pair). 43 % of the fetched threads are lost because OP later deleted the post
or the account; the archive still holds some of that text, but we use only what Reddit serves
today, as for the test set. Training starts in 2022 to keep the crawl to a few hours at the
free-tier rate (~1 s per thread).

## 2. Self-built 2026 test set (crawled)

The test crawl uses the Reddit API listings directly:

* Post ids: `/r/changemyview/new` (reaches back to 2026-07), `/top?t=year` (popular posts
  from 2026-01 onward) and a search for the "Delta(s) from OP" flair. Posts younger than
  7 days are skipped so that deltas have settled.
* Each thread is fetched with `/comments/{id}`; collapsed comments are expanded with
  `/api/morechildren`, batching 100 ids per call. Depths 0–2 (top-level replies, OP's
  answers, DeltaBot confirmations) are always fully expanded; deeper levels only while
  DeltaBot's sticky reports more OP deltas than found.

Crawl of 2026-12-13 (≈30 min, 1,641 API calls for threads, 0 failures):

| | count |
|---|---|
| post ids listed (970 `/new` + 361 extra from `/top?t=year`; the flair search added none) | 1,331 |
| posts from 2026-01-01 to 2026-12-06 with ≥10 comments, not removed → threads fetched | 1,237 |
| comments fetched (median 135 per thread) | 265,986 |
| threads with any un-expanded comments (all deep; none at depth ≤ 2) | 76 |
| posts with an OP Δ anywhere / on a direct reply | 826 / 574 |
| … of which the Δ reply was later deleted (unusable) | 92 |
| posts with more than one OP Δ on direct replies (one is sampled as the positive) | 209 |
| **pools: random / OP-engaged / length-matched** | **511 / 178 / 511** |

OP-engaged pools need 9 non-Δ replies that OP answered, which only 178 posts have.
January–June posts come from the "top of the year" listing and are therefore more popular
than average; July–December are complete. Pools per month (random setting):
Jan 31, Feb 31, Mar 24, Apr 23, May 26, Jun 28, Jul 83, Aug 47, Sep 75, Oct 77, Nov 52,
Dec 14.

Simple rules on the pools (Hit@3, random = 0.30): pick the longest reply 0.59 / 0.59 /
0.39, the earliest reply 0.52 / 0.30 / 0.51, the most upvoted (known only afterwards)
0.81 / 0.70 / 0.80.

## 3. Label leakage removed

* Replies: sentences mentioning Δ / ∆ / `!delta` / "delta" and "Edit: thanks …" lines
  are removed (people often edit a reply after it earns a Δ).
* Posts: all `EDIT:` / `UPDATE:` lines (written after replies came in) and the old
  moderator footer are removed.
* Usernames, flair (which shows a user's Δ count) and scores are never model inputs.

## 4. Ambiguous replies are never negatives

In the training pairs and the test pools, a non-Δ reply is excluded from the negatives if it received a Δ from a
user other than OP, if OP typed a Δ under it without a DeltaBot confirmation, or if OP
awarded a Δ somewhere in its sub-thread. Replies shorter than 10 words are dropped.

## 5. Terms

Reddit content is used for non-commercial academic research under the Reddit Data API
terms. Raw text is not redistributed; share post/comment ids and re-crawl instead.
