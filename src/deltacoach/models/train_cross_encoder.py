"""Train the DeBERTa cross-encoder on the HF 2017-2024 pairs.

python -m deltacoach.models.train_cross_encoder --run-name ce_small
python -m deltacoach.models.train_cross_encoder --run-name ce_small_reply_only --no-post
"""

import argparse

import transformers

from ..eval.datasets import load_train_val
from ..log import get_logger
from .cross_encoder import CEConfig, train


def main():
    d = CEConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default=d.run_name)
    ap.add_argument("--model", default=d.model_name)
    ap.add_argument("--no-post", action="store_true", help="reply-only ablation")
    ap.add_argument("--max-len", type=int, default=d.max_len)
    ap.add_argument("--max-post-tokens", type=int, default=d.max_post_tokens)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--batch-pairs", type=int, default=d.batch_pairs)
    ap.add_argument("--grad-accum", type=int, default=d.grad_accum)
    ap.add_argument("--epochs", type=float, default=d.epochs)
    ap.add_argument("--eval-every", type=int, default=d.eval_every)
    ap.add_argument("--max-train-pairs", type=int)
    ap.add_argument("--seed", type=int, default=d.seed)
    a = ap.parse_args()
    cfg = CEConfig(
        run_name=a.run_name,
        model_name=a.model,
        use_post=not a.no_post,
        max_len=a.max_len,
        max_post_tokens=a.max_post_tokens,
        lr=a.lr,
        batch_pairs=a.batch_pairs,
        grad_accum=a.grad_accum,
        epochs=a.epochs,
        eval_every=a.eval_every,
        max_train_pairs=a.max_train_pairs,
        seed=a.seed,
    )
    transformers.logging.set_verbosity_error()
    log = get_logger("train").info
    tr, va = load_train_val(seed=cfg.seed)
    log(f"config: {cfg}")
    log(f"train pairs {len(tr)}, val pairs {len(va)}")
    out = train(cfg, tr, va, log=log)
    log(f"best checkpoint: {out}")


if __name__ == "__main__":
    main()
