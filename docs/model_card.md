# Model card: DeltaCoach cross-encoder (`checkpoints/ce_base`)

## Model

* **Architecture**: `microsoft/deberta-v3-base` (184 M parameters) with a scalar regression head,
  reading `[CLS] title + post [SEP] reply [SEP]` (post ≤ 160 tokens, reply keeps its first 75 %
  and last 25 % of the remaining budget, 512 tokens in total).
* **Objective**: pairwise logistic (Bradley–Terry) loss `−log σ(s_Δ − s_non-Δ)` on
  (post, Δ reply, non-Δ reply) triples, so scores are only meaningful *relative to other replies*.
* **Training**: 10,320 pairs from r/changemyview, 2022-01 → 2024-05, crawled by us from the
  Reddit API; 2 epochs, AdamW, lr 3e-5, 16 pairs per step, linear warm-up (6 %) and decay, bf16
  autocast with fp32 weights, seed 0; 26 minutes on one 16 GB H200 MIG slice. The
  checkpoint with the best validation pairwise accuracy (1,153 held-out pairs) is kept. Exact config: `checkpoints/ce_base/ce_config.json`.
* **Inference**: batched scoring takes ≈ 5 ms per reply on the GPU slice (5,110 test replies in 28 s).
  Explaining a 10-sentence reply (11 forward passes) takes well under a second on the GPU and ≈ 20 s
  on CPU.

## Intended use

Feedback for someone drafting a reply in an online debate: *is this draft likely to be more
persuasive to this particular poster than a typical reply, and which sentences carry it?*
The output is a percentile among real replies and a win probability against a typical non-Δ
reply, plus per-sentence contributions.

**Not intended for**: moderating, ranking or hiding other people's comments; judging whether a
claim is true; grading students; any decision about a person. A high score means "resembles
replies that earned a Δ", not "correct" or "good".

## Evaluation

See [`report.md`](report.md) §5 for full results with confidence intervals. Summary on the
self-built 2026 test set (posts unseen in training, 1 Δ reply + 9 non-Δ replies per post):

| Test set | Metric | DeBERTa-base | Length baseline | Random |
|---|---|---:|---:|---:|
| 2026, random negatives (511 posts) | Hit@3 | 0.618 [0.575, 0.658] | 0.588 | 0.300 |
| 2026, OP-engaged negatives (178 posts) | Hit@3 | 0.607 [0.534, 0.680] | 0.589 | 0.300 |
| 2026, length-matched negatives (511 posts) | Hit@3 | 0.489 [0.446, 0.532] | 0.391 | 0.300 |
| validation pairs (1,153; used for model selection) | pairwise accuracy | 0.736 [0.711, 0.761] | 0.729 | 0.500 |

The gain over length is significant only on the length-matched pools (p < 0.001), not on random
(p = 0.16) or OP-engaged pools (p = 0.63); simple learned baselines (TF-IDF + LR, features + LR)
are statistically tied with the model. Controlled edits: pairing the reply with an unrelated post
barely changes the score (55 %, −0.06 SD); removing evidence lowers it no more than removing the
same number of random words (48 %); rude rewrites score below neutral paraphrases (91 %, −0.59 SD),
but this differs a lot between model variants (reply-only 68 %, DeBERTa-small 30 %).

## Known limitations and biases

* **Length.** Longer replies earn more deltas, and the model has learned this. Most of its edge
  over "pick the longest reply" appears when length is controlled (length-matched pools).
* **Ignores the post.** The score barely depends on which post the reply answers; a model trained
  without the post is as good. LLM-polished text scores higher than the original wording (+0.48 SD),
  and the tone penalty is not stable across training runs.
* **Truncation.** Only ~350 reply tokens are read; the middle of a very long reply is ignored.
* **Labels are noisy.** "No Δ" often means OP never read the reply. Deltas also reflect OP's
  mood, timing and attention, not only argument quality. Ceiling performance is well below 1.
* **Domain.** Trained only on r/changemyview, English, 2022–2024. Other forums, languages or
  norms (e.g. where rudeness is common) are out of distribution.
* **Gaming.** The score can be raised by imitating surface features of Δ replies (length,
  links, quoting OP) without being more persuasive; it should be read as feedback, not a target.
* **Sentence contributions** come from leave-one-out deletion, centred on the mean change. They
  show what the model reacts to, which is not necessarily what persuades people.

## Data and privacy

Reddit content used for non-commercial academic research under the Reddit Data API terms.
Usernames, flair, timing and votes are never model inputs. The checkpoint is not distributed
with the repository; raw text is not redistributed (see [`data_card.md`](data_card.md)).
