"""Report figures (static PNG, light surface).

    python -m deltacoach.eval.figures

fig_pools_hit3.png      Hit@3 on the 2026 test pools, one panel per negative setting
fig_rewrites.png        Share of edits that lowered the score, per edit type and model
fig_training.png        Validation pairwise accuracy during training
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ..log import get_logger
from ..models.cross_encoder import CHECKPOINTS  # noqa: E402
from ..paths import ROOT  # noqa: E402
from . import metrics as M  # noqa: E402
from .datasets import POOL_SETTINGS  # noqa: E402

log = get_logger("figures")

FIG_DIR = ROOT / "docs" / "figures"
RESULTS = ROOT / "results"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (validated all-pairs)
NEUTRAL_BAR = "#b9b9b9"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1b64be", "#efefef", "#dc3c3d"])

LABELS = {
    "random": "Random",
    "length": "Length",
    "earliest": "Earliest reply",
    "upvotes_posthoc": "Upvotes (post-hoc)",
    "features_lr": "Features + LR",
    "tfidf_lr": "TF-IDF + LR",
    "llm_qwen3-4b": "LLM zero-shot (Qwen3-4B)",
    "ce_ce_small": "DeBERTa-small",
    "ce_ce_base": "DeBERTa-base",
    "ce_ce_base_reply_only": "DeBERTa-base, reply only",
}
SETTING_TITLES = {
    "random": "Random negatives",
    "op_engaged": "OP-engaged negatives",
    "length_matched": "Length-matched negatives",
}
MAIN = "ce_ce_base"


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_pools():
    pdir = RESULTS / "predictions"
    order = [
        "random",
        "length",
        "earliest",
        "tfidf_lr",
        "features_lr",
        "llm_qwen3-4b",
        "ce_ce_small",
        "ce_ce_base_reply_only",
        "ce_ce_base",
        "upvotes_posthoc",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, s in zip(axes, POOL_SETTINGS):
        rows = []
        for m in order:
            f = pdir / m / f"pools_{s}_per_item.npz"
            if f.exists():
                rows.append((m, M.bootstrap(np.load(f)["hit@3"])))
        y = np.arange(len(rows))[::-1]
        for yi, (m, e) in zip(y, rows):
            color = SERIES[0] if m == MAIN else NEUTRAL_BAR
            hatch = "////" if m == "upvotes_posthoc" else None
            ax.barh(
                yi,
                e.mean,
                height=0.55,
                color="white" if hatch else color,
                edgecolor=NEUTRAL_BAR if hatch else color,
                hatch=hatch,
                linewidth=0.8,
            )
            ax.plot([e.lo, e.hi], [yi, yi], color=INK2, linewidth=1.2)
            ax.text(
                e.hi + 0.015,
                yi,
                f"{e.mean:.2f}",
                va="center",
                fontsize=8.5,
                color=INK if m == MAIN else INK2,
                fontweight="bold" if m == MAIN else "normal",
            )
        ax.axvline(0.3, color=INK2, linestyle=(0, (3, 3)), linewidth=1)
        ax.text(0.305, y.max() + 0.6, "random = 0.30", fontsize=8, color=INK2)
        ax.set_yticks(y, [LABELS.get(m, m) for m, _ in rows])
        ax.set_xlim(0, 1)
        n = len(np.load(pdir / "length" / f"pools_{s}_per_item.npz")["hit@3"])
        ax.set_title(f"{SETTING_TITLES[s]} (n={n} posts)", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Hit@3 (95% CI)", fontsize=9, color=INK2)
        _style(ax)
    fig.suptitle(
        "Is the real delta reply in the top 3 of 10? (2026 test posts, unseen in training)",
        fontsize=11.5,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_pools_hit3.png", dpi=180, facecolor="white")
    plt.close(fig)


def fig_rewrites():
    f = RESULTS / "rewrites" / "summary.json"
    if not f.exists():
        return
    summ = json.loads(f.read_text())
    edits = ["post_swap", "remove_evidence", "rude", "generic", "remove_random", "paraphrase", "typos"]
    names = {
        "post_swap": "Paired with another post",
        "remove_evidence": "Evidence sentences removed",
        "rude": "Rude tone, same arguments",
        "generic": "Ignores OP's specific points",
        "remove_random": "Random sentences removed (control)",
        "paraphrase": "Paraphrased (control)",
        "typos": "Typos added (control)",
    }
    models = [
        m
        for m in (
            "length",
            "features_lr",
            "tfidf_lr",
            "llm:qwen3-4b",
            "ce:ce_small",
            "ce:ce_base_reply_only",
            "ce:ce_base",
        )
        if m in summ
    ]
    mat = np.array([[summ[m].get(e, {}).get("drop_rate", np.nan) for m in models] for e in edits])
    fig, ax = plt.subplots(figsize=(1.25 * len(models) + 3.5, 4.6))
    ax.imshow(mat, cmap=DIVERGING, vmin=0, vmax=1, aspect="auto")
    for i in range(len(edits)):
        for j in range(len(models)):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if abs(v - 0.5) > 0.32 else INK,
                )
    ax.set_xticks(
        range(len(models)),
        [LABELS.get(m.replace(":", "_"), m) for m in models],
        rotation=25,
        ha="right",
        fontsize=9,
        color=INK2,
    )
    ax.set_yticks(range(len(edits)), [names[e] for e in edits], fontsize=9, color=INK2)
    ax.axhline(3.5, color="white", linewidth=4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    n = summ[models[0]]["post_swap"]["n"] if "post_swap" in summ[models[0]] else "?"
    ax.set_title(
        f"Share of edited replies whose score dropped (n≈{n} real delta replies)\n"
        "Top four: should drop (red is good). Bottom three: controls, ~50% means unaffected.",
        fontsize=10,
        color=INK,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_rewrites.png", dpi=180, facecolor="white")
    plt.close(fig)


def fig_training():
    runs = [
        ("ce_base", "DeBERTa-base"),
        ("ce_base_reply_only", "DeBERTa-base, reply only"),
        ("ce_small", "DeBERTa-small"),
    ]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for (run, label), color in zip(runs, SERIES):
        log = CHECKPOINTS / run / "train_log.jsonl"
        if not log.exists():
            continue
        h = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        x, y = [r["epoch"] for r in h], [r["val_pair_acc"] for r in h]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=4, label=label)
        ax.text(x[-1] + 0.03, y[-1], label, color=INK2, fontsize=8.5, va="center")
    length = RESULTS / "metrics" / "length" / "val.json"
    if length.exists():
        v = json.loads(length.read_text())["pair_acc"]["mean"]
        ax.axhline(v, color=INK2, linestyle=(0, (3, 3)), linewidth=1)
        ax.text(0.02, v + 0.003, f"length baseline {v:.3f}", fontsize=8, color=INK2)
    ax.set_xlabel("epoch", fontsize=9, color=INK2)
    ax.set_ylabel("validation pairwise accuracy", fontsize=9, color=INK2)
    ax.set_xlim(0, 2.6)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_training.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig_pools()
    fig_rewrites()
    fig_training()
    log.info(f"figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
