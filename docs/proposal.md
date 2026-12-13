# CS 441 Final Project Proposal: DeltaCoach

*Original proposal, kept for reference. See [`report.md`](report.md) for what was built and how
it compares with these plans.*

## Title

DeltaCoach: Will Your Reply Change Their Mind?

## Section 2: Description

### 2a Purpose

The app reads a Reddit post and your draft reply, predicts how likely the reply is to change the poster's mind, and shows which sentences help or hurt.

### 2b User and value

People who join online debates, or students practicing argument writing, would use it right before posting a reply, usually in the evening or on weekends. They paste in the post and their draft and get a score plus highlighted strong and weak sentences. This helps them write replies that actually persuade people, not just ones that sound good to themselves.

### 2c Why do you want to work on this idea?

We often see long replies online that convince no one, while short and thoughtful ones do. We want to find out what really makes an argument persuasive, and Reddit's "Δ" system gives us real evidence to test it.

### 2d Why ML?

Whether a reply is persuasive depends on whether it responds to the poster's actual reasoning, and on its tone and evidence. Simple rules like length or keywords can't capture this. A model trained on thousands of replies that did or didn't earn a Δ can learn these patterns.

## Section 3: Problem Specification

### 3a Prediction task

Given a post and a reply, the model predicts the chance that the reply earns a Δ, meaning the original poster says it changed their mind.

### 3b Required performance

For at least half of the test posts, the real Δ reply should be in the model's top 3, and the model should clearly beat sorting by length or upvotes. Users only need to tell strong drafts from weak ones, so a useful ranking matters more than a perfect probability.

### 3c Input

Text: the original post (title and body) and the reply. Tabular (optional): simple features such as reply length and how soon after the post the reply was written.

### 3d Output

A floating-point number from 0 to 1 giving the probability that the reply earns a Δ. For the app, we also output a score for each sentence showing how much it raises or lowers the prediction.

### 3e Performance metric

Main metric: Hit@3, the share of test posts where the real Δ reply is ranked in the top 3 among that post's replies. We also report AUC (Δ vs. no-Δ replies) and, for our rewrite test set, the share of rewrites where the score drops as expected.

## Section 4: Data Plan and Proposed Approach

### 4a Training data

About 3,000 r/changemyview posts from 2023–2025, collected through the Reddit API or public Reddit archives. The DeltaBot records which replies earned a Δ, so labels come for free. For each post we keep the Δ replies and a sample of non-Δ replies, and we split by post (about 85% train, 15% validation) so the same post never appears in both.

### 4b Test data

We will build our own test set instead of using an existing dataset. First, we will collect recent r/changemyview posts that were published after our training data, so the model has never seen them. Second, we plan to make a small set of edited replies (for example, removing the evidence or making the tone rude) to check whether the model's score drops as expected.

### 4c Approach

Baselines: (1) simple rules: rank replies by length or by upvotes; (2) TF-IDF features with logistic regression, a fast and easy-to-explain ML baseline.

Proposed approach: fine-tune a pretrained transformer (DeBERTa-small) that reads the post and the reply together, so it can judge whether the reply actually answers the poster's reasoning. We train it to rank Δ replies above non-Δ replies from the same post, because this matches how we evaluate. For sentence highlights, we remove one sentence at a time and see how much the score changes.

## Additional Info to Share

Questions for the review meeting:

1. Is a time-based split plus our own rewrite set enough to count as a self-designed test set?
2. Is about 100 test posts enough, or should we collect more?
3. Should we try an LLM zero-shot model (e.g., asking an LLM to rate persuasiveness) as an extra comparison?
