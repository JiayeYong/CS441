# DeltaCoach: Will Your Reply Change Their Mind?

CS 441 final project report.

**Summary.** We built a model that scores how likely a reply to a r/changemyview post is to earn
a Δ, and a test set of 511 posts from 2026 (crawled by us, after all training data), each with its
real Δ reply and 9 non-Δ replies, plus 620 controlled edits of real Δ replies.

* A DeBERTa-v3-base cross-encoder trained with a pairwise ranking loss puts the real Δ reply in the
  top 3 of 10 for **61 %** of test posts (random = 30 %), meeting the proposal's ≥ 50 % target, and
  is the best single usable model in every setting.
* **Reply length is a very strong baseline (59 %).** The model's edge over it is large and
  significant when length is controlled (55 % vs 39 %) and on 2024–25 pairs (+3.4 points), but
  small and not significant on ordinary pools (+2.2 points, p = 0.18).
* **The model barely uses the post** (a reply-only model is as good; swapping in another post
  hardly changes the score) and **does not penalise rudeness**. It does react to removing evidence.
* A zero-shot LLM judge (Qwen3-4B) ranks real replies worse (53 %) but checks relevance and tone;
  fusing it with the cross-encoder slightly improves ranking (+0.9 points on the 2024–25 pairs,
  p = 0.02) and makes the score drop for off-topic replies in 94 % of cases.
* The app shows a percentile, a win probability against a typical non-Δ reply, and per-sentence
  contributions (§5.8).

## 1. Task

Given a r/changemyview post (title + body) and a direct reply to it, predict how likely the
reply is to earn a **Δ** from the original poster (OP), and show which sentences help or
hurt. The app user pastes a post and a draft reply right before posting.

* **Input**: post text and reply text (no usernames, timing or votes).
* **Output**: a real-valued score; the app turns it into a percentile among real replies
  and a win probability against a typical non-Δ reply (§4.4), plus a score per sentence.
* **Main metric**: Hit@3 — share of test posts where the real Δ reply is ranked in the top 3
  of a pool of 10 replies to the same post (random = 0.30). Also Hit@1, MRR, within-pool AUC,
  and pairwise accuracy on (Δ, non-Δ) pairs.
* **Target** (from the proposal): Hit@3 ≥ 0.50 and clearly better than sorting by length.

## 2. Data

| Split | Period | Source | Unit | Size |
|---|---|---|---|---|
| train / val | 2017-01 → 2024-05 | existing dataset, verified and cleaned | (post, Δ reply, non-Δ reply) | 16,466 / 1,829 pairs |
| 2024–25 pairs | 2024-06 → 2025-12 | same | pair | 3,875 pairs |
| **2026 test (self-built)** | 2026-01 → 2026-12 | our crawler | 1 Δ + 9 non-Δ replies | 511 random / 178 OP-engaged / 511 length-matched pools |
| **rewrite test (self-built)** | 2026 | edits of 2026 Δ replies | (original, edited) Δ reply | 150 Δ replies, 620 edited versions (7 edit types) |

Every split is strictly later than the one before it, so no post appears in two splits. Full
statistics are in [`data_card.md`](data_card.md).

### 2.1 Labels: what counts as "earned a Δ"

On r/changemyview the original poster (OP) awards a delta by replying to a comment with "Δ" and an
explanation; a bot (DeltaBot) then confirms it with "Confirmed: 1 delta awarded to /u/…". A reply
is a **positive** if OP awarded it a delta and DeltaBot confirmed it, found by following the chain
DeltaBot confirmation → OP's award comment → the reply it answers. Deltas from other users do not
count, and only direct (top-level) replies to the post are used, because the app scores a draft
reply to a post.

### 2.2 Training data: public dataset, verified against Reddit

Training and validation pairs come from the public Hugging Face dataset `simonycl/cmv_2017_2025`
(2017–2025; one Δ reply and one non-Δ reply per post). Its card does not say how it was built, so
we checked every row against Reddit with our API client:

* Sampled positives are exactly the comments DeltaBot confirmed, and the awarder is OP.
* Looking up every comment id with Reddit's `/api/info`, **27 % of the negatives and 6 % of the
  positives are nested replies** rather than direct replies to the post. We drop those rows
  (25,962 → 18,295 pairs before 2024-06; 5,427 → 3,875 after). Validation is 10 % of the posts.
* The negatives were selected to have **fewer upvotes than the positive** (true in 100 % of rows),
  so upvotes cannot be a baseline on this data, and they always come from the same post.

### 2.3 Test data: our own crawler

All test data is collected by our crawler (`deltacoach.data.crawl`) through the official Reddit
Data API (OAuth, free tier, ≈ 100 requests per minute):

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

### 4.1 Baselines
* **Random** (all scores tied; ties are scored as their expected value under random order).
* **Length** (number of words) — the strongest simple rule on this data.
* **Earliest reply** (pools only) and **upvotes** (pools only; final upvotes are known only
  after the fact, so this is a reference, not a usable baseline).
* **Features + LR**: 23 interpretable features (length, sentences, links, quotes of OP,
  hedges, certainty words, questions, second-person rate, rude words, evidence words, word
  overlap with the post, …) and **TF-IDF + LR** (reply word 1–2-grams + post–reply cosine).
  Both are trained *pairwise*: logistic regression on the feature difference
  (Δ reply − non-Δ reply), which ranks replies within a post. C is chosen on val.

### 4.2 Cross-encoder (proposed model)
DeBERTa-v3 reads `[CLS] title + post [SEP] reply [SEP]` (post ≤160 tokens; reply keeps its
beginning and end, 512 tokens total) and outputs a scalar score. Training minimises
`−log σ(s_Δ − s_non-Δ)` over the pairs, i.e. it learns to rank the Δ reply higher, which
matches Hit@k. AdamW, lr 3e-5, linear warm-up/decay, 2 epochs, 16 pairs per step, bf16
autocast with fp32 weights; the checkpoint with the best val pairwise accuracy is kept.
Variants: **DeBERTa-v3-base** (main), **DeBERTa-v3-base reply-only** (ablation: is reading
the post useful?), **DeBERTa-v3-small** (the model named in the proposal).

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

Pairwise accuracy on the 2024–25 pairs; Hit@3 on the 2026 pools (CIs in `results/summary.md`).

| Model                       | 2024–25 pairs: pair acc   | 2026 random: Hit@3   | 2026 OP-engaged: Hit@3   | 2026 length-matched: Hit@3   |
|:----------------------------|:--------------------------|:---------------------|:-------------------------|:-----------------------------|
| Random                      | 0.500                     | 0.300                | 0.300                    | 0.300                        |
| Length (words)                      | 0.712                     | 0.588                | 0.589                    | 0.391                        |
| Earliest reply                    | –                         | 0.520                | 0.303                    | 0.511                        |
| Upvotes (post-hoc)             | –                         | 0.807                | 0.699                    | 0.800                        |
| TF-IDF + LR                    | 0.689                     | 0.583                | 0.579                    | 0.475                        |
| Features + LR                 | 0.714                     | 0.593                | 0.596                    | 0.427                        |
| LLM zero-shot (Qwen3-4B)                | 0.663                     | 0.530                | 0.534                    | 0.428                        |
| DeBERTa-small                 | 0.735                     | 0.587                | 0.618                    | 0.491                        |
| DeBERTa-base, reply only       | 0.749                     | 0.607                | 0.629                    | 0.528                        |
| **DeBERTa-base**                  | 0.746                     | 0.611                | 0.624                    | 0.554                        |
| DeBERTa-base + LLM (fused) | 0.755                     | 0.616                | 0.635                    | 0.560                        |

![Hit@3 on the 2026 test pools](figures/fig_pools_hit3.png)

* **The proposal's Hit@3 ≥ 0.50 target is met** in every setting by DeBERTa-base: 0.61 (random
  negatives), 0.62 (OP-engaged) and 0.55 (length-matched), against 0.30 for random ranking.
* **Length is a very strong baseline.** Ranking by word count alone gives 0.59 on random pools
  and 0.71 pairwise accuracy on the 2024–25 pairs. The interpretable feature model and TF-IDF
  barely improve on it; their largest weights are themselves length and overlap features.
* **DeBERTa-base is the best single usable model in every setting**, but by a small margin except
  when length is controlled (next section).
* **Final upvotes** (known only after the fact) rank the Δ reply in the top 3 for 81 % of posts:
  deltas and upvotes both reflect visibility and quality. This is a reference, not a baseline.

### 5.2 Is the improvement real? Paired tests

Difference a − b on the same posts, 95 % CI, paired bootstrap p.

| comparison                               | 2024–25 pairs (pair acc)              | 2026 random (Hit@3)            | 2026 OP-engaged (Hit@3)        | 2026 length-matched (Hit@3)    |
|:-----------------------------------------|:--------------------------------|:--------------------------------|:--------------------------------|:--------------------------------|
| **DeBERTa-base** − Length (words)                      | +0.034 [+0.018, +0.050] p<0.001 | +0.022 [-0.010, +0.054] p=0.179 | +0.035 [-0.021, +0.091] p=0.206 | +0.163 [+0.113, +0.214] p<0.001 |
| **DeBERTa-base** − Features + LR                 | +0.032 [+0.017, +0.046] p<0.001 | +0.018 [-0.016, +0.049] p=0.331 | +0.028 [-0.034, +0.090] p=0.411 | +0.127 [+0.076, +0.178] p<0.001 |
| **DeBERTa-base** − TF-IDF + LR                    | +0.057 [+0.042, +0.073] p<0.001 | +0.027 [-0.006, +0.059] p=0.129 | +0.045 [-0.017, +0.101] p=0.194 | +0.078 [+0.031, +0.125] p<0.001 |
| **DeBERTa-base** − LLM zero-shot (Qwen3-4B)                | +0.082 [+0.065, +0.100] p<0.001 | +0.080 [+0.031, +0.125] p=0.002 | +0.090 [+0.006, +0.174] p=0.041 | +0.126 [+0.069, +0.183] p=0.001 |
| **DeBERTa-base** − DeBERTa-base, reply only       | -0.004 [-0.014, +0.007] p=0.527 | +0.004 [-0.024, +0.029] p=0.865 | -0.006 [-0.056, +0.039] p=0.908 | +0.025 [-0.012, +0.063] p=0.199 |
| **DeBERTa-base** − DeBERTa-small                 | +0.011 [-0.000, +0.022] p=0.056 | +0.024 [-0.002, +0.049] p=0.085 | +0.006 [-0.045, +0.056] p=0.915 | +0.063 [+0.024, +0.102] p<0.001 |
| DeBERTa-base + LLM (fused) − **DeBERTa-base** | +0.009 [+0.002, +0.018] p=0.018 | +0.006 [-0.012, +0.024] p=0.604 | +0.011 [-0.028, +0.056] p=0.720 | +0.006 [-0.024, +0.037] p=0.711 |

* **Against length**, DeBERTa-base is significantly better on the 2024–25 pairs (+3.4 points
  pairwise accuracy) and on the length-matched 2026 pools (+16.3 points Hit@3, p < 0.001). On
  random and OP-engaged pools the gain (+2.2 and +3.5 points) is **not statistically significant**
  (p ≈ 0.2). The proposal's second target, "clearly beat sorting by length", is therefore met only
  where length is held fixed. With 511 posts the 95 % CI of a paired Hit@3 difference is about ±3
  points; detecting a real 2-point gain with 80 % power would need roughly 2,500 test posts.
* **Base vs small**: base is better on the length-matched pools (+6.3 points, p < 0.001) and
  tied elsewhere.
* **Cross-encoder vs zero-shot LLM**: the fine-tuned model is better in every setting (+8 to +13
  points Hit@3 on the pools, +8.2 points pairwise accuracy on the 2024–25 pairs).

### 5.3 Does the model read the post?

The proposal's core hypothesis (§2d) is that persuasion depends on answering *this* poster's
reasoning, so a model that reads post and reply together should win. Two tests say our model
mostly does not use the post:

1. **Reply-only ablation.** The same DeBERTa-base trained without the post is statistically
   indistinguishable on every test set (differences −0.6 to +2.5 points, all p > 0.19).
2. **Post swap.** Pairing a real Δ reply with an unrelated 2026 post lowers DeBERTa-base's score
   in only 60 % of the 150 cases (50 % would mean no effect), by a negligible 0.06 SD on average.
   The zero-shot LLM, in contrast, drops in 100 % of cases (by 2.5 SD): it clearly checks relevance.

So what the fine-tuned models learn is mostly a property of the reply itself (length, structure,
evidence, tone of voice), not how well it engages OP. Two plausible reasons: with only ~16 k
training pairs, reply-only cues are much easier to learn; and the training negatives in the
existing dataset are replies to the *same* post, so "is it on topic?" almost never separates
positive from negative during training. Hard negatives taken from other posts would force the model
to use the post (see §7).

### 5.4 Controlled edits

Share of edited replies whose score went down relative to the comparison (unchanged counts as half,
so 50 % = no effect), and in brackets the mean change in SDs of the original scores. For the first
four rows higher is better.

| Edit | n | Length (words) | Features + LR | LLM zero-shot (Qwen3-4B) | DeBERTa-base, reply only | **DeBERTa-base** | DeBERTa-base + LLM (fused) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paired with another post (vs original) | 150 | 50% (+0.00) | 41% (+0.06) | 100% (-2.54) | 51% (-0.00) | 60% (-0.06) | 94% (-0.64) |
| Evidence removed (vs random removal, same words) | 73 | 47% (-0.00) | 67% (-0.11) | 49% (+0.01) | 64% (-0.13) | 62% (-0.10) | 57% (-0.09) |
| Rude tone (vs LLM paraphrase) | 54 | 7% (+0.50) | 15% (+0.38) | 78% (-0.93) | 26% (+0.38) | 28% (+0.22) | 43% (-0.01) |
| Ignores OP's points (vs LLM paraphrase) | 60 | 68% (-0.11) | 70% (-0.17) | 70% (-0.21) | 50% (-0.05) | 60% (-0.13) | 57% (-0.17) |
| *Control:* typos (vs original) | 150 | 50% (+0.00) | 16% (+0.01) | 56% (-0.02) | 82% (-0.05) | 84% (-0.07) | 82% (-0.07) |
| *Control:* LLM paraphrase (vs original) | 60 | 86% (-0.23) | 67% (-0.07) | 33% (+0.14) | 18% (+0.30) | 12% (+0.43) | 8% (+0.43) |
| *Control:* random removal (vs original) | 73 | 100% (-0.62) | 100% (-0.62) | 89% (-0.48) | 99% (-0.58) | 97% (-0.48) | 96% (-0.55) |

![Controlled edits](figures/fig_rewrites.png)

Each edit is compared with the control that shares its confound: evidence removal with removing
random sentences of the same total length, and the LLM's *rude* and *generic* rewrites with the
same LLM's neutral paraphrase. LLM rewriting by itself makes text more polished, and all fine-tuned
models score LLM paraphrases **higher** than the originals (by +0.43 SD for DeBERTa-base) even
though paraphrases are ~9 % shorter.

* **Evidence**: removing evidence sentences hurts DeBERTa-base more than removing the same
  number of words at random in 62 % of replies (95 % CI 51–73 %; length alone: 47 %, i.e. no
  effect, as intended). The LLM judge does not care (49 %).
* **Tone**: the fine-tuned models do **not** penalise rudeness: rude rewrites score *higher* than
  the paraphrase for DeBERTa-base in 72 % of cases (+0.22 SD on average). The length baseline does
  the same, because the rude versions are longer. CMV moderators remove rude comments (Rule 2), so
  the training data likely contains almost none and the penalty cannot be learned. The LLM judge
  penalises rudeness (78 % lower than the paraphrase, −0.93 SD).
* **Generic replies** (engagement with OP removed, length kept): every model scores them below the
  paraphrase about as often as the length baseline does (DeBERTa-base 60 %, LLM 70 %, length 68 %):
  the generic versions also came out shorter (median 0.85× vs 0.91× the original) and sometimes
  dropped links. This edit is inconclusive.
* **Controls**: typos lower DeBERTa-base's score slightly but consistently (84 % of edits,
  −0.07 SD), which is the expected size of a non-effect.

### 5.5 Combining the fine-tuned model with the LLM judge

The two models fail in complementary ways: the cross-encoder ranks real replies better but ignores
the post and tone; the LLM judge checks both but ranks real replies worse. A late fusion of their
standardised scores, with weights fit on the validation pairs only (`deltacoach.eval.ensemble`),
gives the cross-encoder weight 1.62 and the LLM 0.34 (on standardised scores). It changes ranking
only slightly: +0.9 points pairwise accuracy on the 3,875 pairs from 2024–25 (p = 0.02, the only
test set large enough to detect a gain this small) and +0.6 / +1.1 / +0.6 points Hit@3 on the
random / OP-engaged / length-matched pools (p ≥ 0.6). It does fix the most visible blind spot: pairing a reply with an unrelated post now lowers
the score in **94 %** of cases (95 % CI 90–97 %, −0.64 SD; DeBERTa-base alone: 60 %), and rude
rewrites are no longer preferred to the paraphrase (43 % lower, −0.01 SD; alone: 28 %, +0.22 SD).
Evidence sensitivity is about the same (57 %). Running a 4B LLM next to the 184 M-parameter
cross-encoder costs about 25× the compute per reply, so the demo app uses DeBERTa-base alone.

### 5.6 Where does the model beat length, and where does it fail?

Hit@3 on the 2026 random pools by length quartile of the Δ reply:

| Δ reply length |   n |   DeBERTa-base |   Length |   difference     |
|:--------------|----:|--------:|---------:|-----------------:|
| Q1 shortest   | 129 |   0.171 |    0.058 |            0.112 |
| Q2            | 127 |   0.48  |    0.433 |            0.047 |
| Q3            | 129 |   0.806 |    0.876 |           -0.07  |
| Q4 longest    | 126 |   0.992 |    0.992 |            0     |

The model's advantage is concentrated on **short Δ replies** (shortest quartile: 0.17 vs 0.06
Hit@3), where length is useless by construction; for the longest replies both are near 1.0. The
largest remaining failure class is short replies that change OP's mind with **one decisive fact
or one new angle**, which the model ranks as low-effort. Examples from the test set ranked
8th–10th of 10:

* *"Is it true that 'most Americans don't own stocks'? Multiple sources tell me that around 60 % of
  Americans own stocks."* (20 words; corrects a factual premise of the post)
* *"He wasn't elected to the presidency in 2020 though. The Electoral College elected Biden. […]
  Trump's claim is that he won the election and the Electoral College erred […]"* (41 words;
  reframes OP's premise)

Both need knowledge of the world or close reading of OP's argument, which is exactly what §5.3
shows the model does not do.

### 5.7 Things that did not help

* **Adding log-length on top of the cross-encoder** (2-feature logistic regression fit on val):
  0.601 vs 0.611 Hit@3 on random pools. The model already captures length.
* **Averaging the three cross-encoders** (standardised scores): 0.599–0.609 vs 0.611.
* **Reading the post** (§5.3): no measurable gain.
* **Fusing with the LLM judge** (§5.5): only a small ranking gain (+0.9 points, significant only on
  the 2024–25 pairs), though it helps a lot on the edits.

### 5.8 Sentence highlights

The app removes each sentence in turn and shows its contribution relative to an average sentence.
Below is a real Δ reply from the 2026 test set (picked at random among 110–170-word Δ replies) to
*"CMV: The enemy of your enemy is NOT your friend"*. The model places it at only the **26th
percentile** of real replies (win probability against a typical non-Δ reply 0.38): another short
reframing reply that it underrates (§5.6). The highlights are still sensible:

| Contribution | Sentence |
|---:|---|
| **+0.57** | The original saying isn't about you and a enemie's enemy being drinkin buddies |
| **+0.36** | Its about war, where if your enemy has an enemy, that is an *asset* that can be used and not just yet another enemy to fight. |
| +0.14 | And if your current enemy has wastes resources on your "friend", that's an advantage you can exploit. |
| −0.32 | Same goes for them too. |
| −0.04 | If you have a common enemy, better to use each other than fight two battles at once. |
| +0.11 | If you dislike the enemy's enemy, you can sort that out later *after* the current enemy is gone. |
| −0.16 | Basically it's about using political relations to one's advantage and picking one's battles. |
| −0.04 | "Friend" isn't supposed to be literal. |
| **−0.61** | Not sure if the body is an elaborate example or your true argument, but eh |

The reframing of the saying carries the reply; the dismissive closing line hurts it. Explaining a
10-sentence reply takes 11 forward passes: well under a second on the GPU, ≈ 20 s on CPU.

## 6. Targets and review questions

| Proposal target | Result |
|---|---|
| Hit@3 ≥ 0.50 on test posts | **Met**: 0.61 / 0.62 / 0.55 (random / OP-engaged / length-matched) |
| Clearly beat length | **Met when length is controlled** (+16 points, p < 0.001) and on 2024–25 pairs (+3.4, p < 0.001); **not significant** on random pools (+2.2, p = 0.18) |
| Clearly beat upvotes | Not applicable at writing time: upvotes are only known afterwards (0.81 post-hoc) |
| Rewrites: score drops as expected | **Mixed**: evidence removal yes; post swap and rudeness no (the LLM judge and the fused model do better) |

1. *Is a time-based split plus our own rewrite set enough for a self-designed test set?* We built
   the whole test set ourselves: 2026 posts crawled with our own pipeline, three negative settings
   that separate "OP did not read it" (OP-engaged) and "it was shorter" (length-matched) from "it
   was not persuasive", and a controlled-edit set with matched controls.
2. *Is ~100 test posts enough?* No. We used 511 posts (178 for OP-engaged). Even so, a 2-point
   difference is not detectable; 100 posts would give a Hit@3 CI of about ±10 points.
3. *LLM zero-shot comparison?* Done (§5.2–5.5): a 4B open model is clearly worse at ranking real
   replies but much more sensitive to relevance and tone; fusing the two slightly improves ranking
   and makes the score react to off-topic replies.

## 7. Limitations and future work

* **Noisy labels.** "No Δ" often means OP never read the reply; the OP-engaged setting reduces
  this but covers only 178 posts. The achievable ceiling is unknown and well below 1.
* **Training data.** The training pairs come from an existing dataset whose negatives were
  selected to have fewer upvotes than the Δ reply and are always from the same post (§2, §5.3).
  Training on our own crawled pools with negatives from other posts and OP-engaged negatives is
  the most promising next step for making the model use the post.
* **Length** remains the dominant signal; the model reads only ~350 reply tokens.
* **Popularity bias** in January–June 2026 test posts (top-of-year listing); results are shown
  separately for both halves in [`results/analysis.md`](../results/analysis.md).
* **Single seed.** Each model was trained once (12-hour project budget); differences under ~1
  point between cross-encoder variants should not be interpreted.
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

One H200 MIG slice (16 GB), 16 CPU cores. Wall-clock times: crawl 27 min (1,641 API calls);
HF download + top-level check ≈ 5 min; training 42 / 40 / 21 min (base / reply-only / small);
LLM rewrites ≈ 15 min; LLM zero-shot ≈ 20 min on the pools, 8 min on val and 18 min on the 2024–25 pairs; all other
evaluation ≈ 10 min. Seed 0 everywhere. `make all` reruns the pipeline; `make test` runs the unit
tests (CPU only, no network).
