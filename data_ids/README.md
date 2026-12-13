# Dataset ids

Every dataset used in the project, as Reddit ids only. Reddit's Data API terms do not allow
redistributing post and comment text, so the text has to be re-crawled from these ids
(see below). Regenerate this folder with `make ids`.

| File | Rows | Columns | What it is |
|---|---:|---|---|
| `train_pairs.csv` | 11,473 | `post_id, pos_id, neg_id, split` | training / validation pairs (2022-01 → 2024-05): Δ reply and non-Δ reply of the same post; `split` is `train` or `val` |
| `test_pools_random.csv` | 5,110 | `post_id, comment_id, label` | 2026 test pools, 511 posts × (1 Δ reply + 9 random non-Δ replies); `label` 1 = Δ reply |
| `test_pools_op_engaged.csv` | 1,780 | same | 178 pools whose 9 negatives are replies OP answered |
| `test_pools_length_matched.csv` | 5,110 | same | 511 pools whose 9 negatives are closest in length to the Δ reply |
| `rewrites.csv` | 770 | `item_id, edit, post_id, comment_id, swap_post_id` | controlled-edit set: 150 Δ replies (`edit = original`) and their 620 edited versions; `swap_post_id` is the post a reply was moved to in the `post_swap` edit |

All ids are Reddit base-36 ids without the `t1_` / `t3_` prefix. A post is at
`https://www.reddit.com/r/changemyview/comments/<post_id>/` and a comment at
`https://www.reddit.com/r/changemyview/comments/<post_id>/_/<comment_id>/`.

## Re-crawling the text

Needs Reddit API credentials in `.env` (see `.env.example`).

```bash
# test posts
tail -n +2 data_ids/test_pools_random.csv | cut -d, -f1 | sort -u > test_ids.txt
python -m deltacoach.data.crawl threads --ids-file test_ids.txt
python -m deltacoach.data.crawl parse
python -m deltacoach.data.pools --after 2026-01-01

# training posts
tail -n +2 data_ids/train_pairs.csv | cut -d, -f1 | sort -u > train_ids.txt
python -m deltacoach.data.crawl threads --tag train --ids-file train_ids.txt
python -m deltacoach.data.crawl parse --tag train
python -m deltacoach.data.train_pairs --after 2022-01-01 --before 2024-06-01
```

The pool and pair construction is seeded, so this rebuilds the same examples as long as the
comments still exist; comments deleted since 2026-12-13 cannot be recovered. The LLM edits in
the rewrite set are regenerated with `make rewrites`.
