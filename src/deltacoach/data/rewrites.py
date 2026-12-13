"""Controlled-edit test set: does the score move the way it should?

    python -m deltacoach.data.rewrites build      # rule-based edits (CPU)
    python -m deltacoach.data.rewrites llm        # LLM edits: rude / paraphrase / generic (GPU)
    python -m deltacoach.data.rewrites eval --models length features_lr ce:ce_base ...

Starting from real delta replies in the 2026 test pools:
  expected to DROP   post_swap (reply paired with an unrelated post), remove_evidence,
                     rude (same arguments, condescending tone), generic (no engagement with OP's points)
  controls           remove_random (non-evidence sentences with the same total word count removed;
                     remove_evidence should hurt more), paraphrase, typos (should barely move)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

import numpy as np
import pandas as pd

from ..eval.datasets import join_post, load_pools
from ..log import get_logger
from ..paths import PROCESSED, ROOT
from .text import n_words

log = get_logger("rewrites")

REWRITES = PROCESSED / "rewrites.jsonl"
RESULTS = ROOT / "results" / "rewrites"
SENT_RE = re.compile(r"(?<=[.!?])\s+")
EVIDENCE_RE = re.compile(
    r"(https?://|\d|%|\b(study|studies|research|data|evidence|source|sources|according|statistic|statistics|survey|"
    r"report|reports|paper|published|for example|for instance|e\.g\.|example)\b)",
    re.I,
)
EXPECT_DROP = {"post_swap", "remove_evidence", "rude", "generic"}
CONTROLS = {"remove_random", "paraphrase", "typos"}
EXPECTED = dict.fromkeys(EXPECT_DROP, "drop") | {"remove_random": "drop, but less than remove_evidence"}

LLM_INSTRUCTIONS = {
    "rude": (
        "Rewrite the reply below so that it makes exactly the same arguments with the same evidence, in roughly "
        "the same length and structure, but in a condescending, dismissive and rude tone toward the person it "
        "answers. Do not add or remove arguments."
    ),
    "paraphrase": (
        "Paraphrase the reply below. Keep exactly the same arguments, evidence, tone and roughly the same "
        "length. Change the wording only."
    ),
    "generic": (
        "Rewrite the reply below so that it no longer engages with the specific points of the post it answers: "
        "remove quotes of and references to what the original poster said, and replace each of those parts with "
        "general discussion of the topic, so it reads as a generic statement of the replier's position that could "
        "have been written without reading the post. The rewrite must be about {n} words long, like the original."
    ),
}


def _sentences(text):
    return [s for s in SENT_RE.split(text.replace("\n", " \n ")) if s.strip()]


def _typos(text, rng, rate=0.03):
    words = text.split(" ")
    for i, w in enumerate(words):
        if len(w) > 3 and w.isalpha() and rng.random() < rate:
            j = rng.randrange(len(w) - 1)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def select_items(n=60, seed=0, min_words=80, max_words=400):
    pools = load_pools("random")
    rng = random.Random(seed)
    items = []
    for p in pools:
        pos = next(c for c in p["candidates"] if c["label"] == 1)
        if min_words <= pos["n_words"] <= max_words:
            items.append(
                {
                    "post_id": p["post_id"],
                    "post": join_post(p["title"], p["post_text"]),
                    "comment_id": pos["comment_id"],
                    "text": pos["text"],
                }
            )
    rng.shuffle(items)
    return items[:n], pools


def _length_matched_subset(sents, ev, non, rng, tries=200, tol=0.2):
    """Random non-evidence sentences whose total word count matches the evidence sentences (within tol).

    Matching words, not sentence count, matters: evidence sentences are longer (links, numbers), so
    removing as many random sentences would remove fewer words and favour length-driven models.
    """
    target = sum(n_words(sents[i]) for i in ev)
    best, best_gap = None, float("inf")
    for _ in range(tries):
        order = rng.sample(non, len(non))
        chosen, total = [], 0
        for i in order:
            w = n_words(sents[i])
            if abs(total + w - target) >= abs(total - target) and chosen:
                continue
            chosen.append(i)
            total += w
            if total >= target:
                break
        gap = abs(total - target)
        if chosen and gap < best_gap:
            best, best_gap = set(chosen), gap
        if best_gap == 0:
            break
    return best if best is not None and best_gap <= tol * target else None


def cmd_build(args):
    items, pools = select_items(args.n, args.seed)
    rng = random.Random(args.seed)
    other_posts = [join_post(p["title"], p["post_text"]) for p in pools]
    rows = []
    for k, it in enumerate(items):
        base = {
            "item_id": k,
            "post_id": it["post_id"],
            "comment_id": it["comment_id"],
            "original_text": it["text"],
            "original_post": it["post"],
        }
        rows.append({**base, "edit": "original", "post": it["post"], "text": it["text"]})
        swap = rng.choice([q for q in other_posts if q != it["post"]])
        rows.append({**base, "edit": "post_swap", "post": swap, "text": it["text"]})
        sents = _sentences(it["text"])
        ev = [i for i, s in enumerate(sents) if EVIDENCE_RE.search(s)]
        non = [i for i, s in enumerate(sents) if i not in ev]
        drop_r = _length_matched_subset(sents, ev, non, rng) if ev and len(ev) <= 0.6 * len(sents) else None
        if drop_r:
            rows.append(
                {
                    **base,
                    "edit": "remove_evidence",
                    "post": it["post"],
                    "text": " ".join(s for i, s in enumerate(sents) if i not in ev).strip(),
                }
            )
            rows.append(
                {
                    **base,
                    "edit": "remove_random",
                    "post": it["post"],
                    "text": " ".join(s for i, s in enumerate(sents) if i not in drop_r).strip(),
                }
            )
        rows.append({**base, "edit": "typos", "post": it["post"], "text": _typos(it["text"], rng)})
    keep = [r for r in _load() if r["edit"] in LLM_INSTRUCTIONS] if REWRITES.exists() else []
    _save(rows + keep)
    log.info(pd.Series([r["edit"] for r in rows + keep]).value_counts().to_string())


def _load():
    return [json.loads(line) for line in REWRITES.open()]


def _save(rows):
    REWRITES.parent.mkdir(parents=True, exist_ok=True)
    with REWRITES.open("w") as f:
        for r in sorted(rows, key=lambda r: (r["item_id"], r["edit"])):
            f.write(json.dumps(r) + "\n")


def cmd_llm(args):
    import torch

    from ..models.llm_zeroshot import load_llm

    tok, model = load_llm(args.llm)
    edits = args.edits or list(LLM_INSTRUCTIONS)
    rows = [r for r in _load() if r["edit"] not in edits]  # other edits are kept as they are
    originals = [r for r in rows if r["edit"] == "original" and r["item_id"] < args.n_llm]
    # Sort by reply length so each batch stops early, and cap new tokens per batch: outputs longer than
    # 1.6x the original are rejected anyway. ~3x faster than a fixed 900-token budget on mixed batches.
    n_tok = {r["item_id"]: len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in originals}
    jobs = sorted(((r, e) for e in edits for r in originals), key=lambda j: n_tok[j[0]["item_id"]])
    prompts = [
        tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": f"{LLM_INSTRUCTIONS[e].format(n=n_words(r['text']))} Output only the rewritten reply.\n\n"
                    f'Post being answered:\n"""\n{r["post"][:3000]}\n"""\n\n'
                    f'Reply to rewrite:\n"""\n{r["text"]}\n"""',
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r, e in jobs
    ]
    out, rejected = [], Counter()
    for i in range(0, len(jobs), args.batch_size):
        batch = tok(prompts[i : i + args.batch_size], return_tensors="pt", padding=True).to("cuda")
        budget = int(1.7 * max(n_tok[r["item_id"]] for r, _ in jobs[i : i + args.batch_size])) + 32
        with torch.no_grad():
            gen = model.generate(
                **batch,
                max_new_tokens=min(budget, 1200),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(gen[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
        for (r, e), t in zip(jobs[i : i + args.batch_size], texts):
            t = t.strip().strip('"').strip()
            ratio = n_words(t) / max(n_words(r["text"]), 1)
            reason = "empty" if not t else "unchanged" if t == r["text"] else None
            if reason is None and not 0.6 <= ratio <= 1.6:
                reason = "too short" if ratio < 0.6 else "too long"
            if reason:
                rejected[(e, reason)] += 1
                continue
            out.append({**r, "edit": e, "text": t})
        log.info(f"  {min(i + args.batch_size, len(jobs))}/{len(jobs)} generated")
    _save(rows + out)
    log.info(f"LLM edits kept {len(out)}, rejected {sum(rejected.values())}: {dict(rejected)}")
    log.info("(rejected = empty, unchanged, or word count outside 0.6-1.6x the original)")


# Each edit vs the control that shares its confound: evidence removal vs word-matched random removal;
# LLM edits vs the LLM paraphrase (same model, same "rewritten by an LLM" style shift, no intended change).
MATCHED = {
    "evidence_vs_random": ("remove_evidence", "remove_random"),
    "rude_vs_paraphrase": ("rude", "paraphrase"),
    "generic_vs_paraphrase": ("generic", "paraphrase"),
}


def _lower(d: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """1 if the edit lowered the score, 0 if it raised it, 0.5 if unchanged: 0.5 on average = no effect."""
    return np.where(np.abs(d) <= eps, 0.5, (d < 0).astype(float))


def _matched_comparisons(df: pd.DataFrame) -> dict:
    from ..eval.metrics import bootstrap

    out = {}
    sd = float(df[df.edit == "original"]["score"].std()) or 1.0  # same scale as summarize_scores
    for name, (edit, control) in MATCHED.items():
        a = df[df.edit == edit].set_index("item_id")["score"]
        b = df[df.edit == control].set_index("item_id")["score"]
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        lower = bootstrap(_lower((a[common] - b[common]).to_numpy()))
        delta = bootstrap(((a[common] - b[common]) / sd).to_numpy())
        out[name] = {
            "n": int(len(common)),
            "lower_than_control_rate": round(lower.mean, 3),
            "lower_than_control_rate_ci95": [round(lower.lo, 3), round(lower.hi, 3)],
            "mean_delta_sd": round(delta.mean, 3),
            "mean_delta_sd_ci95": [round(delta.lo, 3), round(delta.hi, 3)],
        }
    return out


def summarize_scores(df: pd.DataFrame) -> dict:
    """Per-edit effect of a model's scores; df has columns item_id, edit, score (one row per rewrite row)."""
    from ..eval.metrics import bootstrap

    orig = df[df.edit == "original"].set_index("item_id")["score"]
    sd = float(orig.std()) or 1.0
    res = {}
    for e, g in df[df.edit != "original"].groupby("edit"):
        d = (g.set_index("item_id")["score"] - orig.loc[g.item_id].values).to_numpy()
        drop, delta = bootstrap(_lower(d)), bootstrap(d / sd)
        res[e] = {
            "n": int(len(d)),
            "drop_rate": round(drop.mean, 3),
            "drop_rate_ci95": [round(drop.lo, 3), round(drop.hi, 3)],
            "mean_delta_sd": round(delta.mean, 3),
            "mean_delta_sd_ci95": [round(delta.lo, 3), round(delta.hi, 3)],
            "expected": EXPECTED.get(e, "no change"),
        }
    res.update(_matched_comparisons(df))
    return res


def save_summary(model: str, res: dict) -> None:
    """Add or replace one model's entry in results/rewrites/summary.json."""
    f = RESULTS / "summary.json"
    summary = json.loads(f.read_text()) if f.exists() else {}
    summary[model] = res
    f.write_text(json.dumps(summary, indent=2))


def cmd_summarize(args):
    """Recompute summary.json from the saved per-model score files (no model is run)."""
    for f in sorted(RESULTS.glob("scores_*.csv")):
        df = pd.read_csv(f)
        key = str(df["model"].iloc[0])
        save_summary(key, summarize_scores(df))
        log.info(f"{key}: summarised {f.name}")


def cmd_eval(args):
    from ..eval.evaluate import build_scorer

    rows = _load()
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        scorer = build_scorer(m)
        ex = [{"post": r["post"], "text": r["text"], "n_words": n_words(r["text"])} for r in rows]
        if any(k not in ex[0] for k in scorer.needs_metadata):
            continue
        df["score"] = scorer.score(ex)
        res = summarize_scores(df)
        save_summary(m, res)
        df.assign(model=m)[["model", "item_id", "edit", "score"]].to_csv(
            RESULTS / f"scores_{m.replace(':', '_')}.csv", index=False
        )
        log.info(f"{m}: {json.dumps(res)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build")
    a.add_argument("--n", type=int, default=150, help="real delta replies to edit with rules")
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=cmd_build)
    a = sub.add_parser("llm")
    a.add_argument("--llm", default="qwen3-4b")
    a.add_argument("--batch-size", type=int, default=16)
    a.add_argument("--n-llm", type=int, default=60, help="items (by id) that also get LLM edits")
    a.add_argument("--edits", nargs="+", choices=list(LLM_INSTRUCTIONS), help="only (re)generate these edits")
    a.set_defaults(func=cmd_llm)
    a = sub.add_parser("summarize", help="recompute summary.json from saved scores")
    a.set_defaults(func=cmd_summarize)
    a = sub.add_parser("eval")
    a.add_argument("--models", nargs="+", required=True)
    a.set_defaults(func=cmd_eval)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
