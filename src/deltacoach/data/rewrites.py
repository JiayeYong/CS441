"""Controlled-edit test set: does the score move the way it should?

    python -m deltacoach.rewrites build      # rule-based edits (CPU)
    python -m deltacoach.rewrites llm        # LLM edits: rude / paraphrase / generic (GPU)
    python -m deltacoach.rewrites eval --models length features_lr ce:ce_base ...

Starting from real delta replies in the 2026 test pools:
  expected to DROP   post_swap (reply paired with an unrelated post), remove_evidence,
                     rude (same arguments, condescending tone), generic (no engagement with OP's points)
  controls           remove_random (same number of non-evidence sentences removed;
                     remove_evidence should hurt more), paraphrase, typos (should barely move)
"""

from __future__ import annotations

import argparse
import json
import random
import re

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
        "remove quotes of and references to what the original poster said, and turn it into a generic "
        "statement of the replier's position on the topic. Keep roughly the same length."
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
        if ev and len(ev) <= 0.6 * len(sents) and len(non) >= len(ev):
            drop_r = set(rng.sample(non, len(ev)))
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
    rows = [r for r in _load() if r["edit"] not in LLM_INSTRUCTIONS]
    originals = [r for r in rows if r["edit"] == "original" and r["item_id"] < args.n_llm]
    jobs = [(r, e) for e in LLM_INSTRUCTIONS for r in originals]
    prompts = [
        tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": f"{LLM_INSTRUCTIONS[e]} Output only the rewritten reply.\n\n"
                    f'Post being answered:\n"""\n{r["post"][:3000]}\n"""\n\n'
                    f'Reply to rewrite:\n"""\n{r["text"]}\n"""',
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r, e in jobs
    ]
    out, rejected = [], 0
    for i in range(0, len(jobs), args.batch_size):
        batch = tok(prompts[i : i + args.batch_size], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **batch,
                max_new_tokens=900,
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
            if not t or t == r["text"] or not 0.6 <= ratio <= 1.6:
                rejected += 1
                continue
            out.append({**r, "edit": e, "text": t})
        log.info(f"  {min(i + args.batch_size, len(jobs))}/{len(jobs)} generated")
    _save(rows + out)
    log.info(f"LLM edits kept {len(out)}, rejected {rejected} (empty / unchanged / length ratio outside 0.6-1.6)")


def cmd_eval(args):
    from ..eval.evaluate import build_scorer

    rows = _load()
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for m in args.models:
        scorer = build_scorer(m)
        ex = [{"post": r["post"], "text": r["text"], "n_words": n_words(r["text"])} for r in rows]
        if any(k not in ex[0] for k in scorer.needs_metadata):
            continue
        df["score"] = scorer.score(ex)
        orig = df[df.edit == "original"].set_index("item_id")["score"]
        sd = float(df[df.edit == "original"]["score"].std()) or 1.0
        res = {}
        for e, g in df[df.edit != "original"].groupby("edit"):
            d = g.set_index("item_id")["score"] - orig.loc[g.item_id].values
            res[e] = {
                "n": int(len(d)),
                "drop_rate": round(float((d < 0).mean()), 3),
                "mean_delta_sd": round(float(d.mean() / sd), 3),
                "expected": "drop" if e in EXPECT_DROP else "no change",
            }
        if "remove_evidence" in res and "remove_random" in res:
            ev = df[df.edit == "remove_evidence"].set_index("item_id")["score"]
            rd = df[df.edit == "remove_random"].set_index("item_id")["score"]
            common = ev.index.intersection(rd.index)
            res["evidence_vs_random"] = {
                "n": int(len(common)),
                "evidence_hurts_more_rate": round(float((ev[common] < rd[common]).mean()), 3),
            }
        summary[m] = res
        df[["item_id", "edit", "score"]].to_csv(RESULTS / f"scores_{m.replace(':', '_')}.csv", index=False)
        log.info(f"{m}: {json.dumps(res)}")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build")
    a.add_argument("--n", type=int, default=150, help="real delta replies to edit with rules")
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=cmd_build)
    a = sub.add_parser("llm")
    a.add_argument("--llm", default="qwen3-4b")
    a.add_argument("--batch-size", type=int, default=8)
    a.add_argument("--n-llm", type=int, default=60, help="items (by id) that also get LLM edits")
    a.set_defaults(func=cmd_llm)
    a = sub.add_parser("eval")
    a.add_argument("--models", nargs="+", required=True)
    a.set_defaults(func=cmd_eval)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
