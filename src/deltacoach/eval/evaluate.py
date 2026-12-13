"""Score every dataset with a model and save predictions + metrics.

    python -m deltacoach.eval.evaluate --models random length earliest upvotes_posthoc features_lr tfidf_lr
    python -m deltacoach.eval.evaluate --models ce:ce_base ce:ce_base_reply_only
    python -m deltacoach.eval.evaluate --report        # summary table with CIs + paired tests

Datasets
  val                 10% of the 2017-01..2024-05 pairs (model selection only)
  pools_<setting>     2026 crawled posts, 1 delta + 9 non-delta replies each
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..log import get_logger
from ..paths import POOLS_DIR, ROOT
from . import metrics as M
from .datasets import POOL_SETTINGS, load_pools, load_train_val, pairs_to_examples

RESULTS = ROOT / "results"
BASELINE_DIR = ROOT / "checkpoints" / "baselines"
log = get_logger("eval")


# ------------------------------------------------------------------ models
def build_scorer(name: str):
    from ..models import baselines as B

    if name == "random":
        return B.ConstantScorer()
    if name == "length":
        return B.length_scorer()
    if name == "earliest":
        return B.earliest_scorer()
    if name == "upvotes_posthoc":
        return B.upvote_scorer()
    if name in ("features_lr", "tfidf_lr"):
        path = BASELINE_DIR / f"{name}.pkl"
        if path.exists():
            return B._PairwiseLR.load(path)
        tr, va = load_train_val()
        model = (B.FeatureLR() if name == "features_lr" else B.TfidfLR()).fit(tr, va)
        log.info(f"{name}: val pair acc {model.val_acc:.4f} (C={model.C})")
        model.save(path)
        return model
    if name.startswith("ce:"):
        from ..models.cross_encoder import CHECKPOINTS, CrossEncoderScorer

        return CrossEncoderScorer(CHECKPOINTS / name[3:])
    if name.startswith("llm:"):
        from ..models.llm_zeroshot import LLMScorer

        return LLMScorer(name[4:])
    raise ValueError(f"unknown model {name}")


# ---------------------------------------------------------------- datasets
def pair_datasets():
    _, va = load_train_val()
    return {"val": va}


def run_pairs(scorer, name, df):
    pos, neg = pairs_to_examples(df)
    if any(k not in pos[0] for k in scorer.needs_metadata):
        return None
    s = scorer.score(pos + neg)
    sp, sn = s[: len(pos)], s[len(pos) :]
    pred = pd.DataFrame({"post_id": df.post_id.to_numpy(), "pos_score": sp, "neg_score": sn})
    for c in ("pos_id", "neg_id"):  # a post can give several pairs; these identify each one
        if c in df:
            pred[c] = df[c].to_numpy()
    per = M.per_pair_metrics(sp, sn)
    return pred, per


def run_pools(scorer, pools):
    if not pools or any(k not in pools[0]["examples"][0] for k in scorer.needs_metadata):
        return None
    flat = [e for p in pools for e in p["examples"]]
    s = scorer.score(flat)
    rows, groups, i = [], [], 0
    for p in pools:
        n = len(p["examples"])
        ss, yy = s[i : i + n], np.array([e["label"] for e in p["examples"]])
        groups.append((ss, yy))
        rows += [
            {"post_id": p["post_id"], "comment_id": e["comment_id"], "label": e["label"], "score": float(v)}
            for e, v in zip(p["examples"], ss)
        ]
        i += n
    return pd.DataFrame(rows), M.per_pool_metrics(groups)


def save(model, dataset, pred, per):
    pdir = RESULTS / "predictions" / model.replace(":", "_")
    pdir.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(pdir / f"{dataset}.parquet", index=False)
    np.savez(pdir / f"{dataset}_per_item.npz", **per)
    summary = {k: M.bootstrap(v).as_dict() for k, v in per.items()}
    summary["n"] = int(len(next(iter(per.values()))))
    mdir = RESULTS / "metrics" / model.replace(":", "_")
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / f"{dataset}.json").write_text(json.dumps(summary, indent=2))
    return summary


def evaluate(models: list[str], datasets: list[str] | None):
    pairs = pair_datasets()
    pools = {f"pools_{s}": load_pools(s) for s in POOL_SETTINGS if (POOLS_DIR / f"{s}.jsonl").exists()}
    for m in models:
        scorer = build_scorer(m)
        for name, df in pairs.items():
            if datasets and name not in datasets:
                continue
            out = run_pairs(scorer, name, df)
            if out:
                log.info(f"{m:28s} {name:22s} {save(m, name, *out)}")
        for name, ps in pools.items():
            if datasets and name not in datasets:
                continue
            out = run_pools(scorer, ps)
            if out:
                log.info(f"{m:28s} {name:22s} {save(m, name, *out)}")


# ------------------------------------------------------------------ report
MAIN_METRIC = {"val": "pair_acc"}


HEADLINE_ORDER = [
    "random",
    "length",
    "earliest",
    "upvotes_posthoc",
    "tfidf_lr",
    "features_lr",
    "llm_qwen3-4b",
    "ce_ce_small",
    "ce_ce_base_reply_only",
    "ce_ce_base",
    "ens_ce_ce_base+llm_qwen3-4b",
]


def _headline(table: dict, models: list[str], reference: str) -> list[str]:
    """One row per model: pairwise accuracy on the val pairs and Hit@3 on each 2026 pool setting."""
    cols = [("val", "pair_acc", "val pairs (model selection): pair acc")] + [
        (f"pools_{s}", "hit@3", f"2026 {s}: Hit@3") for s in POOL_SETTINGS
    ]
    order = [m for m in HEADLINE_ORDER if m in models] + [m for m in models if m not in HEADLINE_ORDER]
    rows = []
    for m in order:
        row = {"model": m}
        for ds, k, name in cols:
            v = table.get(ds, {}).get(m, {}).get(k)
            row[name] = f"{v['mean']:.3f}" if v else "–"
        rows.append(row)
    return [
        "## Headline",
        "",
        "Mean over posts (over pairs for val, which is used for model selection); CIs and paired tests below. `upvotes_posthoc` uses final upvotes,",
        "known only after the fact (reference, not a usable baseline).",
        "",
        pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True),
        "",
    ]


COMPARISONS = [  # (a, b): is a better than b on the same posts?
    ("ce_ce_base", "length"),
    ("ce_ce_base", "features_lr"),
    ("ce_ce_base", "tfidf_lr"),
    ("ce_ce_base", "llm_qwen3-4b"),
    ("ce_ce_base", "ce_ce_base_reply_only"),
    ("ce_ce_base", "ce_ce_small"),
    ("ens_ce_ce_base+llm_qwen3-4b", "ce_ce_base"),
]


def _comparisons(pdir, datasets: list[str]) -> list[str]:
    rows = []
    for a, b in COMPARISONS:
        row = {"comparison": f"{a} − {b}"}
        for ds in datasets[1:]:  # val is for model selection only
            fa, fb = pdir / a / f"{ds}_per_item.npz", pdir / b / f"{ds}_per_item.npz"
            key = MAIN_METRIC.get(ds, "hit@3")
            if not (fa.exists() and fb.exists()):
                row[f"{ds} ({key})"] = "–"
                continue
            d = M.paired_bootstrap(np.load(fa)[key], np.load(fb)[key])
            p = "p<0.001" if d["p_value"] < 0.001 else f"p={d['p_value']:.3f}"
            row[f"{ds} ({key})"] = f"{d['diff']:+.3f} [{d['ci95_lo']:+.3f}, {d['ci95_hi']:+.3f}] {p}"
        rows.append(row)
    return [
        "## Key paired comparisons",
        "",
        "Difference a − b on the same posts, 95% CI, paired bootstrap p.",
        "",
        pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True),
        "",
    ]


def report(reference: str = "length") -> str:
    pdir = RESULTS / "predictions"
    models = sorted(d.name for d in pdir.iterdir() if d.is_dir())
    datasets = ["val"] + [f"pools_{s}" for s in POOL_SETTINGS]
    lines = [
        "# Results",
        "",
        f"95% bootstrap CIs over posts; Δ = paired difference vs `{reference}` (p = paired bootstrap).",
        "",
    ]
    table = {}
    for ds in datasets:
        keys = ["pair_acc"] if ds in MAIN_METRIC else ["hit@1", "hit@3", "mrr", "auc"]
        rows = []
        ref_path = pdir / reference / f"{ds}_per_item.npz"
        ref = np.load(ref_path) if ref_path.exists() else None
        for m in models:
            f = pdir / m / f"{ds}_per_item.npz"
            if not f.exists():
                continue
            per = np.load(f)
            row = {"model": m, "n": len(per[keys[0]])}
            for k in keys:
                e = M.bootstrap(per[k])
                row[k] = f"{e.mean:.3f} [{e.lo:.3f}, {e.hi:.3f}]"
            main = keys[0] if ds in MAIN_METRIC else "hit@3"
            if ref is not None and m != reference:
                d = M.paired_bootstrap(per[main], ref[main])
                p = "p<0.001" if d["p_value"] < 0.001 else f"p={d['p_value']:.3f}"
                row[f"Δ{main} vs {reference}"] = f"{d['diff']:+.3f} ({p})"
            rows.append(row)
            table.setdefault(ds, {})[m] = {k: M.bootstrap(per[k]).as_dict() for k in keys}
        if rows:
            lines += [
                f"## {ds}",
                "",
                pd.DataFrame(rows).fillna("–").to_markdown(index=False, disable_numparse=True),
                "",
            ]
    lines[4:4] = _headline(table, models, reference) + _comparisons(pdir, datasets)
    md = "\n".join(lines)
    (RESULTS / "summary.md").write_text(md)
    (RESULTS / "summary.json").write_text(json.dumps(table, indent=2))
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.models:
        evaluate(a.models, a.datasets)
    if a.report:
        print(report())


if __name__ == "__main__":
    main()
