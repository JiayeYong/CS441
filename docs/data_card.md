# Data card

All data comes from r/changemyview (CMV). A reply "earns a Δ" when the original poster
(OP) awards a delta in a direct reply to it and DeltaBot confirms it
(`Confirmed: 1 delta awarded to /u/...`). Deltas awarded by other users do not count.

| Split | Period | Source | Unit | Size (after cleaning) |
|---|---|---|---|---|
| train | 2017-01 → 2024-05 | HF `simonycl/cmv_2017_2025` (train) | (post, Δ reply, non-Δ reply) | 16,466 pairs |
| val | same period, 10 % of posts | same | pair | 1,829 pairs |
| hf_test | 2024-06 → 2025-12 | HF `simonycl/cmv_2017_2025` (test) | pair | 3,875 pairs |
| **test (self-built)** | 2026-01 → 2026-12 | Reddit API crawl (this repo) | 1 Δ + 9 non-Δ top-level replies | see below |
| rewrites (self-built) | 2026 | edits of real Δ replies from the test pools | (original, edited) | see below |

Every split is strictly later than the one before it, so no post or reply appears in two splits.

## 1. Existing dataset (2017–2025): what we verified and changed

The HF dataset has one row per post: one Δ reply ("positive"), one non-Δ reply
("negative"), post title/body/timestamp and comment ids. Its card does not describe how
it was built, so we checked it against Reddit:

* **Labels are correct.** For sampled posts, the positive is exactly the comment that
  DeltaBot confirmed, and the awarder is the OP.
* **Not all replies are top-level.** Looking up every comment id with Reddit's
  `/api/info`, 6,913 train negatives (27 %) and 1,494 train positives (5.8 %) are nested
  replies inside a conversation rather than direct replies to the post. Our task and our
  test set are about direct replies, so these rows are dropped (`keep=False`):
  25,962 → 18,295 train pairs, 5,427 → 3,875 test pairs.
* **Negatives were selected by score.** In 100 % of rows the positive has a higher
  final score than the negative. Upvotes are therefore not a usable baseline on this data
  (they would score 100 %), and the model never sees scores.
* **Length bias.** The Δ reply is longer than the non-Δ reply in 71.8 % of kept train
  pairs (70.0 % in hf_test); median 165 vs 107 words. "Pick the longer reply" is a strong
  baseline that every model must beat.
* 4,793 of the 62,778 referenced comments have since been deleted or removed on Reddit;
  their text is still in the dataset and is kept.

## 2. Self-built 2026 test set (crawled)

`deltacoach.data.crawl` collects posts with the Reddit Data API (free tier, OAuth,
~100 requests/min):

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

In the test pools, a non-Δ reply is excluded from the negatives if it received a Δ from a
user other than OP, if OP typed a Δ under it without a DeltaBot confirmation, or if OP
awarded a Δ somewhere in its sub-thread. Replies shorter than 10 words are dropped.

## 5. Terms

Reddit content is used for non-commercial academic research under the Reddit Data API
terms. Raw text is not redistributed; share post/comment ids and re-crawl instead.
