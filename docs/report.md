# DeltaCoach: Will Your Reply Change Their Mind?

CS 441 final project report, Fall 2026. Author: **Jiaye Yong** (individual project).

* **Code**: <https://github.com/JiayeYong/CS441>
* **Data**: every dataset as Reddit ids in [`data_ids/`](https://github.com/JiayeYong/CS441/tree/main/data_ids)
  (text is re-crawled from the ids; §9), described in
  [`docs/data_card.md`](https://github.com/JiayeYong/CS441/blob/main/docs/data_card.md).

**Summary.** We built a model that scores how likely a reply to a r/changemyview post is to earn
a Δ, trained on 10,320 reply pairs that we crawled from Reddit (2022–2024), and a test set of 511
posts from 2026 (also crawled by us, after all training data), each with its real Δ reply and 9
non-Δ replies, plus 620 controlled edits of real Δ replies.

* A DeBERTa-v3-base cross-encoder trained with a pairwise ranking loss puts the real Δ reply in the
  top 3 of 10 for **62 %** of test posts (random = 30 %), meeting the proposal's ≥ 50 % target with
  random and OP-engaged negatives; with length-matched negatives it reaches 49 %.
* **Reply length is a very strong baseline (59 %).** The model's edge over it is significant only
  when length is controlled (49 % vs 39 %, p < 0.001); on ordinary pools it is +3.0 points
  (p = 0.16). Simple learned baselines (TF-IDF, interpretable features) are statistically tied with it.
* **The model does not use the post**: a reply-only model is at least as good, and swapping in
  another post hardly changes the score. Removing evidence does not lower the score more than
  removing random words.
* A zero-shot LLM judge (Qwen3-4B) ranks real replies worse (53 %) but checks relevance and tone;
  fusing it with the cross-encoder leaves ranking unchanged and makes the score drop for off-topic
  replies in 95 % of cases.
* The app shows a percentile, a win probability against a typical non-Δ reply, and per-sentence
  contributions (§5.8).

**Where the graded items are.**

| Rubric item | Section |
|---|---|
| Goal and motivation; use case; ML formulation | §1.1; §1.2; §1.3 |
| Baseline and proposed approach, design rationale; training and hyperparameters | §4.1–4.4; §4.2 (table) |
| Data sources and collection; curation and organisation | §2; §2–3, [`data_card.md`](data_card.md), `data_ids/` |
| Results; statistical significance; conclusions | §5.1, §5.4–5.6; §5.2; §5.3, §6, §7 |
| Evaluation data collected by us (not an ML dataset) | §2.3, §3 |
| Group attribution and contributions; links to code and data | §11; top of this report and §9 |

## 1. Motivation, use case and task

### 1.1 Goal and motivation

Online debates are full of long replies that convince no one, while short, well-aimed ones
sometimes do. DeltaCoach reads a r/changemyview post and a draft reply, predicts how likely the
reply is to change the poster's mind, and shows which sentences help or hurt. We also want to find
out what actually makes a reply persuasive. r/changemyview gives unusually clean evidence for that:
when a reply changes the original poster's (OP's) view, OP awards it a **Δ (delta)** and a bot
records it, so every thread contains real "this changed my mind" labels.

### 1.2 Intended user and use case

The user is someone who takes part in online discussions, or a student practising argumentative
writing. Right before posting a reply, they paste the post and their draft into the app and get:
(1) how the draft compares with real replies to similar posts (a percentile and the chance of
out-ranking a typical reply that earned no Δ), and (2) the draft's sentences highlighted by how much
each one raises or lowers the score. They can then cut the sentence that hurts, or add a concrete
argument, and check again. The benefit is feedback on whether a reply is likely to persuade *this*
poster, not just whether it sounds good to its author. Because users only need to tell stronger
drafts from weaker ones, a good **ranking** matters more than a calibrated probability.

### 1.3 Machine-learning formulation

Persuasiveness depends on whether a reply answers the poster's actual reasoning, and on its tone and
evidence, which fixed rules such as length or keywords cannot capture. We therefore learn it from
thousands of replies that did or did not earn a Δ.

Given a r/changemyview post (title + body) and a direct reply to it, predict how likely the
reply is to earn a **Δ** from OP, and show which sentences help or hurt.

* **Input**: post text and reply text (no usernames, timing or votes).
* **Output**: a real-valued score; the app turns it into a percentile among real replies
  and a win probability against a typical non-Δ reply (§4.4), plus a score per sentence.
* **Training signal**: pairs of a Δ reply and a non-Δ reply to the same post (pairwise ranking).
* **Main metric**: Hit@3 — share of test posts where the real Δ reply is ranked in the top 3
  of a pool of 10 replies to the same post (random = 0.30). Also Hit@1, MRR, within-pool AUC,
  and pairwise accuracy on (Δ, non-Δ) pairs.
* **Target** (from the proposal): Hit@3 ≥ 0.50 and clearly better than sorting by length.

## 2. Data

| Split | Period | Source | Unit | Size |
|---|---|---|---|---|
| train / val | 2022-01 → 2024-05 | our crawler | (post, Δ reply, non-Δ reply) | 10,320 / 1,153 pairs |
| **2026 test (self-built)** | 2026-01 → 2026-12 | our crawler | 1 Δ + 9 non-Δ replies | 511 random / 178 OP-engaged / 511 length-matched pools |
| **rewrite test (self-built)** | 2026 | edits of 2026 Δ replies | (original, edited) Δ reply | 150 Δ replies, 620 edited versions (7 edit types) |

All text and labels are collected by our own crawler from the official Reddit Data API (OAuth,
free tier, ≈ 100 requests per minute) and labelled by our own pipeline. Train and validation are
split by post; the test posts are from 2026, 19 months after the last training post, so no post
appears in two splits. Full statistics are in [`data_card.md`](data_card.md).

### 2.1 Labels: what counts as "earned a Δ"

On r/changemyview the original poster (OP) awards a delta by replying to a comment with "Δ" and an
explanation; a bot (DeltaBot) then confirms it with "Confirmed: 1 delta awarded to /u/…". A reply
is a **positive** if OP awarded it a delta and DeltaBot confirmed it, found by following the chain
DeltaBot confirmation → OP's award comment → the reply it answers. Deltas from other users do not
count, and only direct (top-level) replies to the post are used, because the app scores a draft
reply to a post.

### 2.2 Training data: our crawler, 2022–2024

Reddit's own listings reach back only about 1,000 posts, so older post ids are found with the
Arctic Shift archive search, filtered to posts with the "Delta(s) from OP" flair (DeltaBot sets it
once OP has awarded a delta; posts without one give no positive pair). Only the ids come from the
archive: each comment tree is fetched from the Reddit API with the same code as the test crawl
(§2.3, step 3) and labelled as in §2.1.

* **Crawl.** 9,925 Δ-flaired posts from 2022-01 to 2024-05; 8,459 had ≥ 10 comments
  and were not removed, and their threads (1,403,373 comments) were fetched with 10,387 API calls
  in 1.8 hours, using two workers that share the rate limit.
* **Usable posts.** 3,669 posts were later deleted or removed, or their OP deleted the account (OP's
  deltas can then not be verified), 1,925 had no OP delta on a usable direct reply (the delta went
  to a nested reply, or the reply was deleted or under 10 words) and 9 had no usable negative,
  leaving **2,856 posts**.
* **Pairs.** Each post gives up to 2 Δ replies, each paired with 3 random non-Δ direct replies of
  the same post (≥ 10 words; ambiguous replies are never negatives, §3.1): 10,320 training
  and 1,153 validation pairs, split by a hash of the post id (~10 % of posts in validation).
* **Biases.** The Δ reply is longer in 70.8 % of pairs (median 146 vs
  73 words), so length is a strong baseline. Negatives are not selected by score:
  the Δ reply has more upvotes in 74.6 % of pairs.
* We start in 2022 to keep the crawl to a few hours at the free-tier rate (about 1 s per thread).

### 2.3 Test data: our crawler, 2026

For 2026 we list posts with the Reddit API itself:

1. **Find posts.** `/r/changemyview/new` reaches back only ~1,000 posts (to 2026-07), so
   January–June posts come from `/top?t=year` and are therefore more popular than average (see §7).
   1,331 post ids in total.
2. **Filter.** Keep posts from 2026 that are at least 7 days old (so deltas have settled), have at
   least 10 comments and were not removed: 1,237 threads.
3. **Fetch full comment trees.** `/comments/{id}`, then `/api/morechildren` for collapsed comments,
   100 ids per call. The first three levels (direct replies, OP's answers, DeltaBot confirmations)
   are always fully expanded; deeper levels only while DeltaBot's summary reports more OP deltas
   than we have found. Result: 265,986 comments with 1,641 API calls in 27 minutes, no failures.
   Each thread is cached as JSON, so the crawl can be resumed.
4. **Label** as in §2.1: 574 posts have an OP-awarded Δ on a direct reply (92 more are unusable
   because the Δ reply was later deleted).
5. **Build pools** (§3.1).

### 2.4 Removing label leakage

People often edit a reply after it earns a delta, and OPs edit their post afterwards. We remove
sentences in replies that mention Δ / "delta" or thank for one ("Edit: thanks for the Δ"), all
`EDIT:` / `UPDATE:` lines in posts, and the old moderator footer. Usernames, flair (which shows a
user's delta count), timestamps and votes are never model inputs.

## 3. Test-set design

### 3.1 2026 ranking pools

All posts are from 2026, after every training and validation example. For each post with
an OP-awarded Δ on a direct reply, we form a pool of that Δ reply and 9 non-Δ direct replies
(≥10 words). Because "no Δ" can simply mean "OP never read it", we build three versions:

| Setting | Negatives | What it controls for |
|---|---|---|
| random | 9 random non-Δ replies | realistic, easiest |
| OP-engaged | non-Δ replies OP answered | OP read them and was not persuaded — cleanest labels |
| length-matched | the 9 non-Δ replies closest in length | removes the length shortcut |

Replies with ambiguous labels (Δ from another user, unconfirmed Δ, Δ later in the
sub-thread) are never negatives.

### 3.2 Controlled-edit (rewrite) set

Starting from real Δ replies in the 2026 pools, we edit one property at a time and check
the score moves as expected:

| Edit | How | Expected |
|---|---|---|
| post swap | reply paired with an unrelated 2026 post | drop (the reply no longer answers the post) |
| remove evidence | drop sentences with links, numbers, "study", "for example", … | drop, more than random removal |
| rude | local LLM rewrites to a condescending tone, same arguments and length | drop |
| generic | local LLM removes engagement with OP's specific points | drop |
| remove random (control) | drop random non-evidence sentences with the same total word count | smaller drop than evidence |
| paraphrase (control) | local LLM rewording, same content and tone | ~no change |
| typos (control) | swap letters in 3 % of words | ~no change |

Rule-based edits (post swap, typos, evidence/random removal) are applied to 150 Δ replies (80–400 words) sampled from
the random pools (evidence removal only where 1–60 % of sentences contain evidence and a word-matched
random removal exists: 73 replies). LLM edits use the first 60 of them; outputs whose word count
is outside 0.6–1.6× the original are discarded. The LLM (Qwen3-4B-Instruct, greedy decoding) is
told to keep the length; for *generic* the target word count is given explicitly, because without it
most outputs came back too short.

## 4. Methods

**Design rationale.** The baselines test whether simple signals already solve the task: length
(the obvious shortcut), reply timing and upvotes (attention rather than argument), and two linear
models on interpretable features and on words. The proposed model is a **cross-encoder** that reads
the post and the reply *together*, because our hypothesis (§1.3) is that a persuasive reply engages
the poster's specific reasoning, which a model that sees the reply alone cannot judge. We train it
with a **pairwise ranking loss** because Δ labels are only meaningful relative to other replies to the
same post (whether OP read a reply at all is unknown) and because the evaluation is a ranking within
a post. A **zero-shot LLM judge** shows what a general model achieves without any training data.

### 4.1 Baselines
* **Random** (all scores tied; ties are scored as their expected value under random order).
* **Length** (number of words) — the strongest simple rule on this data.
* **Earliest reply** and **upvotes** (final upvotes are known only after the fact, so this is a
  reference, not a usable baseline). Both use reply metadata that the model never sees.
* **Features + LR**: 23 interpretable features (length, sentences, links, quotes of OP,
  hedges, certainty words, questions, second-person rate, rude words, evidence words, word
  overlap with the post, …) and **TF-IDF + LR** (reply word 1–2-grams + post–reply cosine).
  Both are trained *pairwise*: logistic regression on the feature difference
  (Δ reply − non-Δ reply), which ranks replies within a post. The regularisation strength C is
  chosen on val from {0.01, 0.1, 1, 10} (chosen: 0.01 for features, 0.1 for TF-IDF; TF-IDF uses
  1–2-grams, min document frequency 5, sublinear tf).

### 4.2 Cross-encoder (proposed model)
DeBERTa-v3 reads `[CLS] title + post [SEP] reply [SEP]` (post ≤160 tokens; reply keeps its
beginning and end, 512 tokens total) and outputs a scalar score. Training minimises
`−log σ(s_Δ − s_non-Δ)` over the pairs, i.e. it learns to rank the Δ reply higher, which
matches Hit@k. AdamW, lr 3e-5, linear warm-up/decay, 2 epochs, 16 pairs per step, bf16
autocast with fp32 weights; the checkpoint with the best val pairwise accuracy is kept.
Variants: **DeBERTa-v3-base** (main), **DeBERTa-v3-base reply-only** (ablation: is reading
the post useful?), **DeBERTa-v3-small** (the model named in the proposal).

| Hyperparameter | DeBERTa-v3-base (and reply-only) | DeBERTa-v3-small |
|---|---|---|
| parameters | 184 M | 141 M |
| input | `[CLS] title + post [SEP] reply [SEP]`, 512 tokens; post ≤ 160 tokens; a long reply keeps its first 75 % and last 25 % (reply-only: reply alone) | same |
| loss | pairwise logistic `−log σ(s_Δ − s_non-Δ)` | same |
| optimiser | AdamW, lr 3e-5, weight decay 0.01, linear warm-up over 6 % of steps then linear decay | same |
| batch | 16 pairs per step (8 × 2 gradient accumulation) | 16 pairs per step |
| epochs | 2 (1,290 steps over 10,320 pairs) | 2 |
| precision | bf16 autocast, fp32 weights; scoring head in fp32 | same |
| model selection | val pairwise accuracy every 300 steps; best checkpoint kept | same |
| selected checkpoint | step 600 (epoch 0.93; reply-only: step 300) | step 300 |
| seed / hardware | 0; one 16 GB H200 MIG slice; 26 min (reply-only 23 min) | 0; 13 min |

Validation accuracy peaks within the first epoch and then falls as training loss keeps dropping
(base: 0.736 at step 600, 0.706 after epoch 2; `docs/figures/fig_training.png`), so the second
epoch overfits and checkpoint selection on val matters.

### 4.3 Zero-shot LLM judge
Qwen3-4B-Instruct (local, open weights; its training data predates the 2026 test posts) is
asked whether the reply would make OP award a Δ; the score is logit("Yes") − logit("No").

### 4.4 Sentence highlights and score interpretation
Each sentence is removed in turn and the score change is recorded. Removing any sentence
makes the reply shorter, which the model dislikes, so we report contributions relative to
the mean change: positive = the sentence helps more than an average sentence. The raw score
is shown as (a) a percentile among real val replies and (b) the Bradley-Terry probability
of out-ranking a typical non-Δ reply, `mean_j σ(s − s_j)` over val non-Δ replies — the
quantity the pairwise loss is trained to model. We do not report an absolute "probability
of earning a Δ": the real base rate depends on how many replies a post gets and whether
OP reads them, which the text cannot tell us.

## 5. Results

All numbers below are generated by `make report` into [`results/summary.md`](../results/summary.md)
(with 95 % bootstrap CIs for every cell) and [`results/rewrites/summary.json`](../results/rewrites/summary.json).
Model selection used only the validation split; the 2026 test set was never used for any choice.

### 5.1 Main results

Pairwise accuracy on the validation pairs (used for model selection, so not a test result); Hit@3
on the 2026 pools (CIs in `results/summary.md`).

| Model                       | val pairs: pair acc   | 2026 random: Hit@3   | 2026 OP-engaged: Hit@3   | 2026 length-matched: Hit@3   |
|:----------------------------|:----------------------------------------|:---------------------|:-------------------------|:-----------------------------|
| Random                      | 0.500                                   | 0.300                | 0.300                    | 0.300                        |
| Length (words)                      | 0.729                                   | 0.588                | 0.589                    | 0.391                        |
| Earliest reply                    | 0.632                                   | 0.520                | 0.303                    | 0.511                        |
| Upvotes (post-hoc)             | 0.792                                   | 0.807                | 0.699                    | 0.800                        |
| TF-IDF + LR                    | 0.707                                   | 0.607                | 0.612                    | 0.474                        |
| Features + LR                 | 0.721                                   | 0.593                | 0.601                    | 0.458                        |
| LLM zero-shot (Qwen3-4B)                | 0.680                                   | 0.530                | 0.534                    | 0.428                        |
| DeBERTa-small                 | 0.724                                   | 0.609                | 0.607                    | 0.487                        |
| DeBERTa-base, reply only       | 0.747                                   | 0.624                | 0.629                    | 0.524                        |
| **DeBERTa-base**                  | 0.736                                   | 0.618                | 0.607                    | 0.489                        |
| DeBERTa-base + LLM (fused) | 0.739                                   | 0.622                | 0.612                    | 0.493                        |

![Hit@3 on the 2026 test pools](figures/fig_pools_hit3.png)

* **The proposal's Hit@3 ≥ 0.50 target is met** with random negatives (DeBERTa-base 0.62) and
  OP-engaged negatives (0.61), against 0.30 for random ranking. With length-matched negatives it
  reaches 0.49 (95 % CI 0.45–0.53), just short of the target.
* **Length is a very strong baseline.** Word count alone gives 0.59 Hit@3 on random pools and 0.73
  pairwise accuracy on the validation pairs, against 0.74 for DeBERTa-base.
* **The fine-tuned models are only slightly better than the simple learned baselines.** TF-IDF + LR
  reaches 0.61 / 0.61 / 0.47 and the feature model 0.59 / 0.60 / 0.46, within about 3 points of
  DeBERTa-base on every pool; none of these differences is significant (next section). The best cross-encoder is the
  one that does not read the post (§5.3).
* **Final upvotes** (known only after the fact) rank the Δ reply in the top 3 for 81 % of posts and
  win 79 % of validation pairs: deltas and upvotes both reflect visibility and quality. This is a
  reference, not a baseline. Our training pairs do not select negatives by score, so it can be
  measured on the validation pairs too.

### 5.2 Is the improvement real? Paired tests

Difference a − b on the same posts, 95 % CI, paired bootstrap p.

| comparison                               | 2026 random (Hit@3)            | 2026 OP-engaged (Hit@3)        | 2026 length-matched (Hit@3)    |
|:-----------------------------------------|:--------------------------------|:--------------------------------|:--------------------------------|
| **DeBERTa-base** − Length (words)                      | +0.030 [-0.010, +0.072] p=0.162 | +0.018 [-0.056, +0.091] p=0.634 | +0.099 [+0.045, +0.150] p<0.001 |
| **DeBERTa-base** − Features + LR                 | +0.025 [-0.016, +0.065] p=0.244 | +0.006 [-0.073, +0.079] p=0.954 | +0.031 [-0.025, +0.082] p=0.269 |
| **DeBERTa-base** − TF-IDF + LR                    | +0.012 [-0.029, +0.051] p=0.618 | -0.006 [-0.073, +0.067] p=0.936 | +0.016 [-0.035, +0.063] p=0.591 |
| **DeBERTa-base** − LLM zero-shot (Qwen3-4B)                | +0.088 [+0.037, +0.137] p=0.001 | +0.073 [-0.011, +0.157] p=0.122 | +0.062 [-0.002, +0.119] p=0.059 |
| **DeBERTa-base** − DeBERTa-base, reply only       | -0.006 [-0.037, +0.027] p=0.762 | -0.022 [-0.090, +0.039] p=0.570 | -0.035 [-0.080, +0.006] p=0.090 |
| **DeBERTa-base** − DeBERTa-small                 | +0.010 [-0.024, +0.045] p=0.606 | +0.000 [-0.062, +0.062] p=1.000 | +0.002 [-0.047, +0.045] p=0.954 |
| DeBERTa-base + LLM (fused) − **DeBERTa-base** | +0.004 [-0.025, +0.035] p=0.860 | +0.006 [-0.051, +0.062] p=0.925 | +0.004 [-0.033, +0.043] p=0.867 |

* **Against length**, DeBERTa-base is significantly better only on the length-matched pools
  (+9.9 points Hit@3, p < 0.001). On random and OP-engaged pools the gain (+3.0 and +1.8 points) is
  **not statistically significant**. The proposal's second target, "clearly beat sorting by length",
  is therefore met only where length is held fixed. With 511 posts the 95 % CI of a paired Hit@3
  difference is about ±4 points; detecting a real 2-point gain with 80 % power would need roughly
  4,000 test posts.
* **Against the learned baselines** (features + LR, TF-IDF + LR) no difference is significant.
* **Base vs small** are tied everywhere (differences ≤ 1 point).
* **Cross-encoder vs zero-shot LLM**: the fine-tuned model is better in every setting (+6 to +9
  points Hit@3), significantly on the random pools (p = 0.001).

### 5.3 Does the model read the post?

The proposal's core hypothesis (§1.3) is that persuasion depends on answering *this* poster's
reasoning, so a model that reads post and reply together should win. Two tests say our model
does not use the post:

1. **Reply-only ablation.** The same DeBERTa-base trained without the post is at least as good on
   every test set (reply-only − base: +0.6, +2.2 and +3.5 points Hit@3; the last p = 0.09) and on the
   validation pairs (0.747 vs 0.736).
2. **Post swap.** Pairing a real Δ reply with an unrelated 2026 post lowers DeBERTa-base's score
   in only 55 % of the 150 cases (50 % would mean no effect), by a negligible 0.06 SD on average.
   The zero-shot LLM, in contrast, drops in 100 % of cases (by 2.5 SD): it clearly checks relevance.
   So does TF-IDF + LR (99 %), through its explicit post–reply similarity feature.

So what the fine-tuned models learn is a property of the reply itself (length, structure, style),
not how well it engages OP. Two plausible reasons: with about 10 k training pairs, reply-only cues
are much easier to learn; and our training negatives are replies to the *same* post, so "is it on
topic?" almost never separates positive from negative during training. Hard negatives taken from
other posts would force the model to use the post (see §7).

### 5.4 Controlled edits

Share of edited replies whose score went down relative to the comparison (unchanged counts as half,
so 50 % = no effect), and in brackets the mean change in SDs of the original scores. For the first
four rows higher is better.

| Edit | n | Length (words) | Features + LR | LLM zero-shot (Qwen3-4B) | DeBERTa-small | DeBERTa-base, reply only | **DeBERTa-base** | DeBERTa-base + LLM (fused) |
|:--------------------------------|---:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| Paired with another post (vs original) | 150 | 50% (+0.00) | 49% (-0.11) | 100% (-2.54) | 56% (-0.04) | 50% (+0.00) | 55% (-0.06) | 95% (-1.18) |
| Evidence removed (vs random removal, same words) | 73 | 47% (-0.00) | 67% (-0.13) | 49% (+0.01) | 51% (-0.04) | 53% (-0.08) | 48% (-0.03) | 55% (-0.02) |
| Rude tone (vs LLM paraphrase) | 54 | 7% (+0.50) | 57% (-0.15) | 78% (-0.93) | 30% (+0.29) | 68% (-0.33) | 91% (-0.59) | 83% (-0.91) |
| Ignores OP's points (vs LLM paraphrase) | 60 | 68% (-0.11) | 45% (+0.07) | 70% (-0.21) | 75% (-0.29) | 70% (-0.20) | 60% (-0.12) | 70% (-0.20) |
| *Control:* typos (vs original) | 150 | 50% (+0.00) | 83% (-0.00) | 56% (-0.02) | 60% (-0.02) | 69% (-0.04) | 88% (-0.10) | 82% (-0.10) |
| *Control:* LLM paraphrase (vs original) | 60 | 86% (-0.23) | 65% (-0.05) | 33% (+0.14) | 43% (+0.16) | 5% (+0.71) | 10% (+0.48) | 15% (+0.47) |
| *Control:* random removal (vs original) | 73 | 100% (-0.62) | 97% (-0.42) | 89% (-0.48) | 94% (-0.52) | 99% (-0.43) | 84% (-0.28) | 94% (-0.45) |

![Controlled edits](figures/fig_rewrites.png)

Each edit is compared with the control that shares its confound: evidence removal with removing
random sentences of the same total length, and the LLM's *rude* and *generic* rewrites with the
same LLM's neutral paraphrase. LLM rewriting by itself makes text more polished, and all fine-tuned
models score LLM paraphrases **higher** than the originals (by +0.48 SD for DeBERTa-base) even
though paraphrases are ~9 % shorter.

* **Evidence**: removing evidence sentences hurts DeBERTa-base no more than removing the same number
  of words at random (48 %, 95 % CI 36–59 %). Only the feature model, which counts evidence words,
  reacts (67 %). The test is valid: length alone gives 47 %, i.e. no effect, as intended.
* **Tone**: rude rewrites score below the paraphrase for DeBERTa-base in 91 % of cases (−0.59 SD),
  and for the LLM judge in 78 %. This is **not stable across the fine-tuned models**, though: the
  reply-only model penalises rudeness in 68 % of cases and DeBERTa-small *rewards* it (30 %). With
  one training run per model and 54 edits, we read this as "DeBERTa-base happened to learn a tone
  signal", not as a robust property. CMV moderators remove rude comments (Rule 2), so the training
  data contains few examples to learn from.
* **Generic replies** (engagement with OP removed, length kept): every model scores them below the
  paraphrase about as often as the length baseline does (DeBERTa-base 60 %, LLM 70 %, length 68 %):
  the generic versions also came out shorter (median 0.85× vs 0.91× the original) and sometimes
  dropped links. This edit is inconclusive.
* **Controls**: typos lower DeBERTa-base's score slightly but consistently (88 % of edits,
  −0.10 SD), which is the expected size of a non-effect.

### 5.5 Combining the fine-tuned model with the LLM judge

The two models fail in different ways: the cross-encoder ranks real replies better but ignores the
post; the LLM judge checks relevance and tone but ranks real replies worse. A late fusion of their
standardised scores, with weights fit on the validation pairs only (`deltacoach.eval.ensemble`),
gives the cross-encoder weight 0.97 and the LLM 0.37. Ranking does not change measurably
(+0.4 / +0.6 / +0.4 points Hit@3 on the random / OP-engaged / length-matched pools, p ≥ 0.86).
It does fix the most visible blind spot: pairing a reply with an unrelated post now lowers the score
in **95 %** of cases (95 % CI 92–98 %, −1.18 SD; DeBERTa-base alone: 55 %), and rude rewrites are
penalised by both members (83 % below the paraphrase). Running a 4B LLM next to the 184 M-parameter
cross-encoder costs about 25× the compute per reply, so the demo app uses DeBERTa-base alone.

### 5.6 Where does the model beat length, and where does it fail?

Hit@3 on the 2026 random pools by length quartile of the Δ reply:

| Δ reply length |   n |   DeBERTa-base |   Length |   difference     |
|:--------------|----:|--------:|---------:|-----------------:|
| Q1 shortest   | 129 |   0.217 |    0.058 |            0.159 |
| Q2            | 127 |   0.551 |    0.433 |            0.118 |
| Q3            | 129 |   0.829 |    0.876 |           -0.047 |
| Q4 longest    | 126 |   0.881 |    0.992 |           -0.111 |

The model's advantage is concentrated on **short Δ replies** (shortest quartile: 0.22 vs 0.06
Hit@3), where length is useless by construction; for the longest replies length is better (0.99 vs
0.88). On the January–June posts (top-of-year listing, §7) the model gains 5.8 points over length,
on the complete July–December posts only 1.7 (`results/analysis.md`).

The largest remaining failure class is short replies that change OP's mind with **one decisive
fact or one new angle**, which the model ranks as low-effort: 24 % of the shortest-quartile Δ
replies are ranked 8th–10th of 10. Two examples, both ranked 9th:

* *"Is it true that 'most Americans don't own stocks'? Multiple sources tell me that around 60 % of
  Americans own stocks."* (20 words; corrects a factual premise of the post)
* *"He wasn't elected to the presidency in 2020 though. The Electoral College elected Biden. […]
  Trump's claim is that he won the election and the Electoral College erred […]"* (41 words;
  reframes OP's premise)

Both need knowledge of the world or close reading of OP's argument, which is exactly what §5.3
shows the model does not do.

### 5.7 Things that did not help

* **Adding log-length on top of the cross-encoder** (2-feature logistic regression fit on val):
  0.622 vs 0.618 Hit@3 on random pools. The model already captures length.
* **Averaging the three cross-encoders** (standardised scores): 0.614 vs 0.618 on random pools;
  0.523 vs 0.489 on length-matched pools, which is no better than the reply-only model alone (0.524).
* **Reading the post** (§5.3): no measurable gain.
* **Fusing with the LLM judge** (§5.5): no ranking gain, though it helps a lot on the edits.

### 5.8 Sentence highlights

The app removes each sentence in turn and shows its contribution relative to an average sentence.
Below is a real Δ reply from the 2026 test set (picked at random among 110–170-word Δ replies) to
*"CMV: The enemy of your enemy is NOT your friend"*. The model places it at only the **31st
percentile** of real validation replies (win probability against a typical non-Δ reply 0.41): another
short reframing reply that it underrates (§5.6). The highlights are still sensible:

| Contribution | Sentence |
|-------:|:------------------------------------------------------------|
| −0.01 | The original saying isn't about you and a enemie's enemy being drinkin buddies |
| +0.07 | Its about war, where if your enemy has an enemy, that is an *asset* that can be used and not just yet another enemy to fight. |
| **+0.39** | And if your current enemy has wastes resources on your "friend", that's an advantage you can exploit. |
| −0.05 | Same goes for them too. |
| +0.08 | If you have a common enemy, better to use each other than fight two battles at once. |
| **+0.28** | If you dislike the enemy's enemy, you can sort that out later *after* the current enemy is gone. |
| −0.00 | Basically it's about using political relations to one's advantage and picking one's battles. |
| +0.10 | "Friend" isn't supposed to be literal. |
| **−0.86** | Not sure if the body is an elaborate example or your true argument, but eh |

The concrete strategic arguments carry the reply; the dismissive closing line hurts it most.
Explaining a 10-sentence reply takes 11 forward passes: well under a second on the GPU, ≈ 20 s on CPU.

## 6. Targets and review questions

| Proposal target | Result |
|:------------------|:------------------------------------------------------------|
| Hit@3 ≥ 0.50 on test posts | **Met** with random (0.62) and OP-engaged (0.61) negatives; **just short** with length-matched negatives (0.49, CI 0.45–0.53) |
| Clearly beat length | **Met only when length is controlled** (+9.9 points, p < 0.001); **not significant** on random (+3.0, p = 0.16) and OP-engaged pools (+1.8, p = 0.63) |
| Clearly beat upvotes | Not applicable at writing time: upvotes are only known afterwards (0.81 post-hoc) |
| Rewrites: score drops as expected | **Mixed**: rude rewrites drop (91 %, but not stable across model variants); evidence removal and post swap do not (the LLM judge and the fused model react to post swap) |

1. *Is a time-based split plus our own rewrite set enough for a self-designed test set?* We built
   the whole test set ourselves: 2026 posts crawled with our own pipeline, three negative settings
   that separate "OP did not read it" (OP-engaged) and "it was shorter" (length-matched) from "it
   was not persuasive", and a controlled-edit set with matched controls.
2. *Is ~100 test posts enough?* No. We used 511 posts (178 for OP-engaged). Even so, a 2-point
   difference is not detectable; 100 posts would give a Hit@3 CI of about ±10 points.
3. *LLM zero-shot comparison?* Done (§5.2–5.5): a 4B open model is clearly worse at ranking real
   replies but much more sensitive to relevance and tone; fusing the two leaves ranking unchanged
   and makes the score react to off-topic replies.

## 7. Limitations and future work

* **Noisy labels.** "No Δ" often means OP never read the reply; the OP-engaged setting reduces
  this but covers only 178 posts. The achievable ceiling is unknown and well below 1.
* **Training data.** 10,320 pairs from 2,856 posts: the crawl starts in 2022 to fit the free-tier
  API rate, and 43 % of the crawled threads are unusable because OP later deleted the post or the
  account (§2.2). Crawling earlier years would add data at about 1 s per thread. Negatives are
  random replies to the same post; adding negatives from other posts and OP-engaged negatives is
  the most promising next step for making the model use the post.
* **Length** remains the dominant signal; the model reads only ~350 reply tokens.
* **Popularity bias** in January–June 2026 test posts (top-of-year listing); results are shown
  separately for both halves in [`results/analysis.md`](../results/analysis.md).
* **Single seed.** Each model was trained once; differences of a few points between cross-encoder
  variants should not be interpreted. The rude-tone result differs strongly between the three
  variants (91 / 68 / 30 % lower than the paraphrase), which shows how large this noise can be.
* **LLM edits** come from a 4B model and were checked by spot inspection only; *generic* rewrites
  are shorter than paraphrases and sometimes drop links, so that test is confounded.

## 8. Ethics

The intended use is feedback for the person writing a reply. The model should not be used to rank,
hide or moderate other people's comments: it rewards length and polish, does not penalise rudeness
and does not check facts. A persuasion-optimising tool can also be used to manipulate; we show
percentiles and sentence highlights rather than generating text, and the report documents what the
score does *not* measure. Usernames, flair and votes are never inputs, and raw Reddit text is not
redistributed (see [`data_card.md`](data_card.md) and [`model_card.md`](model_card.md)).

## 9. Reproducibility

One H200 MIG slice (16 GB), 16 CPU cores. Wall-clock times: test crawl 27 min (1,641 API calls);
training crawl 1.8 h with two workers sharing the rate limit (10,387 API calls; ≈ 3 h with the single
worker of `make crawl-train`); training 26 / 23 / 13 min (base / reply-only / small); LLM rewrites
≈ 15 min; LLM zero-shot ≈ 20 min on the pools and 4 min on val; all other evaluation ≈ 10 min. Seed 0 everywhere. `make all` reruns the pipeline; `make test` runs the unit
tests (CPU only, no network).

**Code and data.** All code is at <https://github.com/JiayeYong/CS441> (`README.md` lists the
`make` targets). Reddit's Data API terms do not allow redistributing post and comment text, so the
repository contains the ids of every post and comment we used (`data_ids/`: training pairs, the three
2026 test-pool settings and the controlled-edit set) together with the crawler that re-downloads the
text from them (`data_ids/README.md`).

## 10. Acknowledgements

* Data: Reddit (Data API) and the r/changemyview community and moderators, whose DeltaBot records
  every delta; the Arctic Shift project (<https://arctic-shift.photon-reddit.com>) for searching
  older post ids.
* Models: Microsoft's DeBERTa-v3 (`microsoft/deberta-v3-base`, `-small`) and Alibaba's
  Qwen3-4B-Instruct, both from the Hugging Face Hub.
* Software: PyTorch, Hugging Face Transformers, scikit-learn, pandas, NumPy, matplotlib, Gradio.
* Compute: one 16 GB slice of an NVIDIA H200 GPU.
* An AI coding assistant (Claude Code) helped write code and draft this report; the course
  restricts AI use only for the video and slides, which were made without AI. The project design,
  decisions and final text are the author's responsibility.

## 11. Group contributions

This is an individual project: **Jiaye Yong** is the only group member and is responsible for every
part of it: proposal, data collection (crawler, labelling, leakage cleaning, test-set and
controlled-edit design), models and baselines, experiments and statistical analysis, the demo app,
this report and the video (AI assistance as described in §10).
