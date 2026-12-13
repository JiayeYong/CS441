# DeltaCoach — will your reply change their mind?

DeltaCoach reads a r/changemyview post and a draft reply, predicts how likely the reply is
to earn a **Δ** (the original poster saying it changed their view), and highlights which
sentences help or hurt. CS 441 final project.

* **Model**: DeBERTa-v3 cross-encoder that reads post + reply together, trained to rank
  Δ replies above non-Δ replies to the same post (pairwise logistic loss).
* **Data**: 18k (post, Δ reply, non-Δ reply) pairs from 2017–2024 for training, a
  2024–2025 hold-out, and a **self-built 2026 test set** crawled from Reddit
  (1 Δ reply + 9 non-Δ replies per post, three negative-sampling settings) plus a
  controlled-edit set (rude rewrites, evidence removed, post swapped, controls).
* **Results**: see [`docs/report.md`](docs/report.md) and [`results/summary.md`](results/summary.md).

## Quick start

```bash
make setup                 # pip install -e ".[ml,app,viz,dev]"
cp .env.example .env       # Reddit API credentials (only needed for crawling)
make test                  # unit tests (CPU, no network)
make app                   # Gradio demo at http://127.0.0.1:7860 (needs checkpoints/ce_base)
```

Reproduce everything end to end (≈4 h on a 16 GB GPU slice; crawling ≈40 min):

```bash
make data        # crawl 2026 posts, download + clean 2017-2025 pairs, build test pools
make train       # DeBERTa-base, DeBERTa-base reply-only ablation, DeBERTa-small
make baselines eval-ce eval-llm
make rewrites    # controlled-edit test set (rule-based + local LLM rewrites) and scoring
make report      # results/summary.md + docs/figures/*.png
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
    hf_dataset.py          existing 2017–2025 dataset: download, top-level check, clean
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
    figures.py             report figures
app/app.py                 Gradio demo
tests/                     unit tests (no GPU / network)
docs/                      report, data card, figures
results/                   metrics and summary tables (predictions are git-ignored)
```

Generated artifacts (`data/`, `checkpoints/`, `results/predictions/`) are not tracked.

## Data sources and terms

Reddit content is used for non-commercial academic research under the Reddit Data API
terms. Raw post/comment text is not redistributed; to share the dataset, share post and
comment ids and re-crawl. The 2017–2025 pairs come from the public Hugging Face dataset
[`simonycl/cmv_2017_2025`](https://huggingface.co/datasets/simonycl/cmv_2017_2025);
see [`docs/data_card.md`](docs/data_card.md) for how it was verified and cleaned.
