"""DeltaCoach web app: paste a r/changemyview post and your draft reply.

python app/app.py                       # uses checkpoints/ce_base
DELTACOACH_MODEL=checkpoints/ce_small python app/app.py
"""

from __future__ import annotations

import html
import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np

from deltacoach.eval.datasets import join_post, load_train_val, pairs_to_examples
from deltacoach.explain import ScoreReference, explain
from deltacoach.models.cross_encoder import CHECKPOINTS, CrossEncoderScorer

MODEL_DIR = Path(os.environ.get("DELTACOACH_MODEL", CHECKPOINTS / "ce_base"))


@lru_cache(maxsize=1)
def load():
    scorer = CrossEncoderScorer(MODEL_DIR)
    ref_file = MODEL_DIR / "reference_scores.npz"
    weights_mtime = max(f.stat().st_mtime for f in MODEL_DIR.glob("*.safetensors"))
    if not ref_file.exists() or ref_file.stat().st_mtime < weights_mtime:
        # Score the validation replies once (~1 min on GPU, longer on CPU) and cache next to the weights.
        _, va = load_train_val()
        pos, neg = pairs_to_examples(va)
        if "pos_id" in va:  # a reply can appear in several pairs: count each real reply once
            pos = [e for e, dup in zip(pos, va.pos_id.duplicated()) if not dup]
            neg = [e for e, dup in zip(neg, va.neg_id.duplicated()) if not dup]
        s = scorer.score(pos + neg)
        np.savez(ref_file, pos=s[: len(pos)], neg=s[len(pos) :])
    ref = np.load(ref_file)
    return scorer, ScoreReference(ref["pos"], ref["neg"])


def _color(c: float, scale: float) -> str:
    a = min(abs(c) / scale, 1.0) * 0.55
    return f"rgba(22,163,74,{a:.2f})" if c > 0 else f"rgba(220,38,38,{a:.2f})"


def analyze(title: str, body: str, reply: str):
    if not title.strip() or not reply.strip():
        return "Please enter at least the post title and your reply.", ""
    scorer, ref = load()
    ex = explain(scorer, join_post(title, body), reply, ref)
    verdict = "strong" if ex.percentile >= 0.75 else "average" if ex.percentile >= 0.4 else "weak"
    summary = (
        f"### Persuasiveness: **{ex.percentile:.0%} percentile** ({verdict})\n"
        f"Chance of out-ranking a typical reply that did not earn a delta: **{ex.win_prob:.0%}**  \n"
        f"<small>Model score {ex.score:.2f}. Compared with replies to r/changemyview posts from 2017-2024.</small>"
    )
    scale = max((abs(c) for _, c in ex.sentences), default=1.0) or 1.0
    spans = []
    for sent, c in ex.sentences:
        text = html.escape(sent).replace("\n", "<br>")
        if not sent.strip():
            spans.append(text)
            continue
        spans.append(
            f'<span title="contribution {c:+.3f}" style="background:{_color(c, scale)};'
            f'border-radius:3px;padding:1px 0">{text}</span>'
        )
    legend = (
        '<p style="font-size:0.85em">Green sentences help the reply more than an average sentence, '
        "red ones help less or hurt. Hover a sentence to see its contribution.</p>"
    )
    return summary, legend + '<div style="line-height:1.7">' + "".join(spans) + "</div>"


EXAMPLE = [
    "CMV: Remote work is worse for junior employees than working in the office",
    "Junior people learn by overhearing and asking quick questions. Remote work removes that, so juniors grow slower.",
    "> Junior people learn by overhearing\n\nThat's true for some offices, but it assumes seniors actually have time "
    "to be interrupted. In my last two jobs the seniors wore headphones all day. What helped juniors most was written "
    "documentation and scheduled pairing, which remote teams are forced to do well. A Stanford-led experiment at a "
    "Chinese travel company (published in Nature in 2024) found employees who worked from home two days a week were "
    "promoted at the same rate. So the problem isn't remote work, it's teams that never set up mentoring on purpose.",
]

with gr.Blocks(title="DeltaCoach") as demo:
    gr.Markdown("# DeltaCoach\nWill your reply change their mind? Paste a r/changemyview post and your draft reply.")
    with gr.Row():
        with gr.Column():
            title = gr.Textbox(label="Post title", lines=1)
            body = gr.Textbox(label="Post body", lines=6)
            reply = gr.Textbox(label="Your draft reply", lines=10)
            btn = gr.Button("Analyze", variant="primary")
            gr.Examples([EXAMPLE], [title, body, reply])
        with gr.Column():
            out_summary = gr.Markdown()
            out_html = gr.HTML()
    btn.click(analyze, [title, body, reply], [out_summary, out_html])

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
