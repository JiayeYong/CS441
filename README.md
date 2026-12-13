# DeltaCoach — will your reply change their mind?

DeltaCoach reads a r/changemyview post and a draft reply, predicts how likely the reply is
to earn a **Δ** (the original poster saying it changed their view), and highlights which
sentences help or hurt. CS 441 final project (Fall 2026) by Jiaye Yong.

* **Model**: DeBERTa-v3 cross-encoder that reads post + reply together, trained to rank
  Δ replies above non-Δ replies to the same post (pairwise logistic loss).
* **Data**: everything is collected by our own crawler from the Reddit API —
  11k (post, Δ reply, non-Δ reply) training pairs from 2022–2024, and a **self-built 2026
  test set** (1 Δ reply + 9 non-Δ replies per post, three negative-sampling settings) plus a
  controlled-edit set (rude rewrites, evidence removed, post swapped, controls).
* **Dataset ids**: [`data_ids/`](data_ids/) lists every post and comment used (text is re-crawled
  from the ids, see [`data_ids/README.md`](data_ids/README.md)).
* **Results**: full write-up in [`docs/report.md`](docs/report.md) ([PDF](docs/report.pdf)); all tables with CIs in
  [`results/summary.md`](results/summary.md). Model card: [`docs/model_card.md`](docs/model_card.md).

## Results at a glance

Self-built 2026 test set (posts crawled after all training data; 1 real Δ reply + 9 non-Δ
replies per post). Hit@3 = share of posts where the Δ reply is ranked in the top 3 (random = 0.30).

| Model | 2026 random: Hit@3 | 2026 OP-engaged: Hit@3 | 2026 length-matched: Hit@3 |
|---|---:|---:|---:|
| Length (word count) | 0.588 | 0.589 | 0.391 |
| TF-IDF + logistic regression | 0.607 | 0.612 | 0.474 |
| Features + logistic regression | 0.593 | 0.601 | 0.458 |
| LLM zero-shot (Qwen3-4B) | 0.530 | 0.534 | 0.428 |
| DeBERTa-v3-base, reply only (ablation) | 0.624 | 0.629 | 0.524 |
| **DeBERTa-v3-base cross-encoder** | **0.618** | **0.607** | **0.489** |
| DeBERTa-base + LLM (fused on val) | 0.622 | 0.612 | 0.493 |

* Meets the proposal's Hit@3 ≥ 0.50 target with random and OP-engaged negatives (0.49 when length
  is matched); beats the length baseline significantly only when length is controlled (+10 points),
  and is statistically tied with TF-IDF and feature baselines.
* Controlled edits show what the model does and does not use: it ignores the post (a reply-only
  model is as good), and evidence removal does not lower its score more than random removal. The
  LLM judge checks relevance; fusing the two fixes the post blindness without hurting ranking.
  Details in the report.

![Hit@3 on the 2026 test pools](docs/figures/fig_pools_hit3.png)

## Quick start

```bash
make setup                 # pip install -e ".[ml,app,viz,dev]"
cp .env.example .env       # Reddit API credentials (only needed for crawling)
make test                  # unit tests (CPU, no network)
make app                   # Gradio demo at http://127.0.0.1:7860 (needs checkpoints/ce_base)
```

Reproduce everything end to end (≈5.5 h on a 16 GB GPU slice, of which crawling ≈3.5 h at the free-tier API rate and training ≈1 h):

```bash
make data        # crawl 2026 test posts and 2022-24 training posts, build pools and pairs
make train       # DeBERTa-base, DeBERTa-base reply-only ablation, DeBERTa-small
make baselines eval-ce eval-llm
make rewrites    # controlled-edit test set (rule-based + local LLM rewrites) and scoring
make ensemble    # late fusion of DeBERTa-base + LLM judge (weights fit on val)
make report      # results/summary.md, results/analysis.md, docs/figures/*.png
```

`make help` lists all targets.

## Repository layout

```
src/deltacoach/
  paths.py                 all file locations (override root with DELTACOACH_ROOT)
  explain.py               sentence attributions, percentile / win-probability
  data/
    reddit_api.py          OAuth client: rate limiting, retries, comment-tree expansion
    crawl.py               list posts, fetch + cache threads, parse  (deltacoach-crawl)
    labels.py              OP-awarded Δ detection from DeltaBot confirmations
    text.py                leakage cleaning ("Edit: thanks for the Δ", mod footers)
    train_pairs.py         (post, Δ reply, non-Δ reply) training pairs from the training crawl
    export_ids.py          dataset ids (no text) for sharing -> data_ids/
    pools.py               1+k ranking pools: random / OP-engaged / length-matched
    rewrites.py            controlled-edit test set
  models/
    baselines.py           random, length, earliest, upvotes, features+LR, TF-IDF+LR
    features.py            interpretable reply/post features
    cross_encoder.py       DeBERTa cross-encoder: encoding, training loop, scorer
    train_cross_encoder.py training CLI (deltacoach-train)
    llm_zeroshot.py        local LLM judge (Qwen3-4B-Instruct) as a zero-shot comparison
  eval/
    datasets.py            load pairs / pools as model-ready examples
    metrics.py             Hit@k, MRR, AUC with exact tie handling; bootstrap CIs
    evaluate.py            score all datasets, save predictions, summary report
    ensemble.py            late fusion of saved predictions (weights fit on val)
    analysis.py            slice analysis (where the model beats the length baseline)
    figures.py             report figures
app/app.py                 Gradio demo
tests/                     unit tests (no GPU / network)
docs/                      report, data card, model card, figures
results/                   metrics and summary tables (predictions are git-ignored)
```

Generated artifacts (`data/`, `checkpoints/`, `results/predictions/`) are not tracked.

## Data sources and terms

Reddit content is used for non-commercial academic research under the Reddit Data API
terms. Raw post/comment text is not redistributed; to share the dataset, share post and
comment ids and re-crawl. Comment trees and labels come from the Reddit Data API through our
crawler; post ids older than Reddit's listings reach (2022–2024) are found with the
[Arctic Shift](https://arctic-shift.photon-reddit.com) archive search. See
[`docs/data_card.md`](docs/data_card.md) for crawl statistics and cleaning.
