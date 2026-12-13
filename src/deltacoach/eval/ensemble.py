"""Late fusion of saved predictions: weighted sum of standardised model scores.

    python -m deltacoach.eval.ensemble --models ce_ce_base llm_qwen3-4b

Weights are fit on the validation pairs only (pairwise logistic regression on score
differences, no intercept), after standardising each model's scores with its validation
mean and SD. The fused scores are then written like any other model's predictions, so
`evaluate --report`, the figures and the rewrite summary pick them up. Requires every
member to have predictions on `val` (and on whatever test sets should be fused).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..data import rewrites as R
from ..log import get_logger
from . import metrics as M
from .datasets import POOL_SETTINGS
from .evaluate import RESULTS, save

log = get_logger("ensemble")
PRED = RESULTS / "predictions"


def _load(model: str, dataset: str) -> pd.DataFrame | None:
    f = PRED / model / f"{dataset}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def pair_key(frames: list[pd.DataFrame]) -> list[str]:
    """Columns that identify a pair: (post, Δ reply, non-Δ reply) when saved, else the post."""
    if all({"pos_id", "neg_id"} <= set(f.columns) for f in frames):
        return ["post_id", "pos_id", "neg_id"]
    return ["post_id"]


def fit(models: list[str]) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    vals = [_load(m, "val") for m in models]
    if any(v is None for v in vals):
        raise FileNotFoundError(f"every model needs val predictions: {models}")
    key = pair_key(vals)
    v = vals[0][key].copy()
    stats = {}
    for m, p in zip(models, vals):
        allv = np.r_[p.pos_score, p.neg_score]
        stats[m] = (float(allv.mean()), float(allv.std()) or 1.0)
        p = v[key].merge(p, on=key, how="left", validate="one_to_one")
        if p.pos_score.isna().any():
            raise ValueError(f"{m}: val predictions do not cover the same pairs as {models[0]}")
        v[m] = ((p.pos_score - p.neg_score) / stats[m][1]).to_numpy()
    d = v[models].to_numpy()
    x, y = np.r_[d, -d], np.r_[np.ones(len(d)), np.zeros(len(d))]
    w = LogisticRegression(fit_intercept=False).fit(x, y).coef_[0]
    weights = {m: round(float(x), 3) for m, x in zip(models, w)}
    log.info(f"weights on standardised scores: {weights}; val pair acc {(d @ w > 0).mean():.4f}")
    return w, stats


def fuse(models, w, stats, frames: list[pd.DataFrame], cols: list[str], key: list[str]) -> pd.DataFrame:
    out = None
    for m, wi, f in zip(models, w, frames):
        mu, sd = stats[m]
        z = f[key + [c for c in f.columns if c not in cols and c not in key]].copy()
        for c in cols:
            z[f"{c}__{m}"] = wi * (f[c] - mu) / sd
        out = z if out is None else out.merge(z[key + [f"{c}__{m}" for c in cols]], on=key)
    for c in cols:
        out[c] = out[[f"{c}__{m}" for m in models]].sum(axis=1)
    return out.drop(columns=[f"{c}__{m}" for c in cols for m in models])


def run(models: list[str], name: str | None = None) -> str:
    name = name or "ens_" + "+".join(models)
    w, stats = fit(models)
    for ds in ["val"]:
        frames = [_load(m, ds) for m in models]
        if all(f is not None for f in frames):
            pred = fuse(models, w, stats, frames, ["pos_score", "neg_score"], pair_key(frames))
            log.info(f"{name} {ds} {save(name, ds, pred, M.per_pair_metrics(pred.pos_score, pred.neg_score))}")
    for s in POOL_SETTINGS:
        ds = f"pools_{s}"
        frames = [_load(m, ds) for m in models]
        if all(f is not None for f in frames):
            pred = fuse(models, w, stats, frames, ["score"], ["post_id", "comment_id"])
            order = {p: i for i, p in enumerate(frames[0].post_id.unique())}  # keep the members' pool order
            pred = pred.sort_values("post_id", key=lambda c: c.map(order), kind="stable")
            groups = [(g.score.to_numpy(), g.label.to_numpy()) for _, g in pred.groupby("post_id", sort=False)]
            log.info(f"{name} {ds} {save(name, ds, pred, M.per_pool_metrics(groups))}")
    scores = [R.RESULTS / f"scores_{m}.csv" for m in models]  # written by `rewrites eval`
    if all(f.exists() for f in scores):
        frames = [pd.read_csv(f).drop(columns="model", errors="ignore") for f in scores]
        df = fuse(models, w, stats, frames, ["score"], ["item_id", "edit"])
        res = R.summarize_scores(df)
        R.save_summary(name, res)
        df.assign(model=name)[["model", "item_id", "edit", "score"]].to_csv(
            R.RESULTS / f"scores_{name}.csv", index=False
        )
        log.info(
            f"{name} rewrites {json.dumps({k: v.get('drop_rate', v.get('lower_than_control_rate')) for k, v in res.items()})}"
        )
    (PRED / name / "ensemble.json").write_text(
        json.dumps({"members": models, "weights": [float(x) for x in w], "standardisation": stats}, indent=2)
    )
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="prediction dir names, e.g. ce_ce_base llm_qwen3-4b")
    ap.add_argument("--name")
    a = ap.parse_args()
    run(a.models, a.name)


if __name__ == "__main__":
    main()
