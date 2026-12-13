"""DeBERTa cross-encoder that reads the post and the reply together.

Trained pairwise: for a post with a delta reply (pos) and a non-delta reply
(neg) the loss is softplus(s_neg - s_pos) = -log sigmoid(s_pos - s_neg), i.e.
the model learns to rank the delta reply higher, matching Hit@k evaluation.

Input layout:  [CLS] title + post (<= max_post_tokens) [SEP] reply (head + tail) [SEP]
With use_post=False the post is dropped (reply-only ablation).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ..paths import ROOT
from .baselines import Scorer

CHECKPOINTS = ROOT / "checkpoints"


@dataclass
class CEConfig:
    run_name: str = "ce_small"
    model_name: str = "microsoft/deberta-v3-small"
    use_post: bool = True
    max_len: int = 512
    max_post_tokens: int = 160
    reply_tail_frac: float = 0.25
    lr: float = 3e-5
    weight_decay: float = 0.01
    batch_pairs: int = 16
    grad_accum: int = 1
    epochs: float = 2.0
    warmup_frac: float = 0.06
    eval_every: int = 300
    max_train_pairs: int | None = None
    seed: int = 0
    extra: dict = field(default_factory=dict)


class PairEncoder:
    def __init__(self, tokenizer, cfg: CEConfig):
        self.tok, self.cfg = tokenizer, cfg
        self.cls, self.sep = tokenizer.cls_token_id, tokenizer.sep_token_id
        self.pad = tokenizer.pad_token_id

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        out = []
        for i in range(0, len(texts), 2048):
            out += self.tok(texts[i : i + 2048], add_special_tokens=False)["input_ids"]
        return out

    def build(self, post_ids: list[int] | None, reply_ids: list[int]) -> tuple[list[int], list[int]]:
        cfg = self.cfg
        if cfg.use_post and post_ids is not None:
            p = post_ids[: cfg.max_post_tokens]
            budget = cfg.max_len - len(p) - 3
        else:
            p, budget = None, cfg.max_len - 2
        r = reply_ids
        if len(r) > budget:  # keep the opening and the conclusion of long replies
            tail = int(budget * cfg.reply_tail_frac)
            r = r[: budget - tail] + (r[-tail:] if tail else [])
        if p is None:
            ids = [self.cls] + r + [self.sep]
            types = [0] * len(ids)
        else:
            ids = [self.cls] + p + [self.sep] + r + [self.sep]
            types = [0] * (len(p) + 2) + [1] * (len(r) + 1)
        return ids, types

    def collate(self, seqs: list[tuple[list[int], list[int]]], device) -> dict[str, torch.Tensor]:
        n = max(len(s[0]) for s in seqs)
        ids = torch.full((len(seqs), n), self.pad, dtype=torch.long)
        types = torch.zeros((len(seqs), n), dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, (a, t) in enumerate(seqs):
            ids[i, : len(a)] = torch.tensor(a)
            types[i, : len(t)] = torch.tensor(t)
            mask[i, : len(a)] = 1
        return {"input_ids": ids.to(device), "token_type_ids": types.to(device), "attention_mask": mask.to(device)}


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _FP32(torch.nn.Module):
    """Run a module outside autocast so the scalar score is not rounded to bf16 (~3 significant digits)."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.inner(x.float())


class CrossEncoderScorer(Scorer):
    def __init__(self, ckpt_dir: Path | str, batch_size: int = 64):
        ckpt_dir = Path(ckpt_dir)
        self.cfg = CEConfig(**json.loads((ckpt_dir / "ce_config.json").read_text()))
        self.name = self.cfg.run_name
        self.device = _device()
        self.tok = AutoTokenizer.from_pretrained(ckpt_dir)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(ckpt_dir, dtype=torch.float32).to(self.device).eval()
        )
        if hasattr(self.model, "pooler") and hasattr(self.model, "classifier"):
            self.model.pooler = _FP32(self.model.pooler)
            self.model.classifier = _FP32(self.model.classifier)
        self.enc = PairEncoder(self.tok, self.cfg)
        self.batch_size = batch_size

    @torch.no_grad()
    def score(self, examples: list[dict]) -> np.ndarray:
        posts = list({e["post"] for e in examples})
        pid = dict(zip(posts, self.enc.tokenize(posts)))
        rids = self.enc.tokenize([e["text"] or " " for e in examples])
        seqs = [self.enc.build(pid[e["post"]], r) for e, r in zip(examples, rids)]
        order = np.argsort([len(s[0]) for s in seqs])
        out = np.zeros(len(seqs), dtype=np.float32)
        for i in range(0, len(order), self.batch_size):
            idx = order[i : i + self.batch_size]
            batch = self.enc.collate([seqs[j] for j in idx], self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.model(**batch).logits.squeeze(-1)
            out[idx] = logits.float().cpu().numpy()
        return out


@torch.no_grad()
def _pair_accuracy(model, enc, seqs_pos, seqs_neg, device, bs=64) -> float:
    model.eval()
    scores = []
    for seqs in (seqs_pos, seqs_neg):
        s = []
        for i in range(0, len(seqs), bs):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                s.append(model(**enc.collate(seqs[i : i + bs], device)).logits.squeeze(-1).float().cpu())
        scores.append(torch.cat(s))
    model.train()
    sp, sn = scores
    return float(((sp > sn).float() + 0.5 * (sp == sn).float()).mean())


def train(cfg: CEConfig, train_df, val_df, log=print) -> Path:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _device()
    out_dir = CHECKPOINTS / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    enc = PairEncoder(tok, cfg)

    if cfg.max_train_pairs:
        train_df = train_df.sample(n=min(cfg.max_train_pairs, len(train_df)), random_state=cfg.seed)

    def encode(df):
        posts = enc.tokenize(list(df.post))
        pos = enc.tokenize([t or " " for t in df.pos_text])
        neg = enc.tokenize([t or " " for t in df.neg_text])
        return [enc.build(p, r) for p, r in zip(posts, pos)], [enc.build(p, r) for p, r in zip(posts, neg)]

    t0 = time.time()
    tr_pos, tr_neg = encode(train_df)
    va_pos, va_neg = encode(val_df)
    log(f"tokenized {len(tr_pos)} train / {len(va_pos)} val pairs in {time.time() - t0:.0f}s")

    # transformers>=5 loads checkpoint dtype (fp16 for DeBERTa-v3) by default; AdamW needs fp32 master weights
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=1, dtype=torch.float32).to(
        device
    )
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "norm")
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
            "weight_decay": cfg.weight_decay,
        },
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    steps_per_epoch = math.ceil(len(tr_pos) / (cfg.batch_pairs * cfg.grad_accum))
    total = int(steps_per_epoch * cfg.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(total * cfg.warmup_frac), total)
    rng = np.random.default_rng(cfg.seed)

    best, step, history = -1.0, 0, []
    log_path = out_dir / "train_log.jsonl"
    log_path.write_text("")
    model.train()
    t0 = time.time()
    while step < total:
        perm = rng.permutation(len(tr_pos))
        for b in range(0, len(perm), cfg.batch_pairs * cfg.grad_accum):
            if step >= total:
                break
            chunk = perm[b : b + cfg.batch_pairs * cfg.grad_accum]
            loss_sum = 0.0
            for a in range(0, len(chunk), cfg.batch_pairs):
                idx = chunk[a : a + cfg.batch_pairs]
                batch = enc.collate([tr_pos[i] for i in idx] + [tr_neg[i] for i in idx], device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    s = model(**batch).logits.squeeze(-1).float()
                loss = softplus(s[len(idx) :] - s[: len(idx)]).mean() * len(idx) / len(chunk)
                loss.backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                log(
                    f"step {step}/{total} loss {loss_sum:.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"{(time.time() - t0) / step:.2f}s/step"
                )
            if step % cfg.eval_every == 0 or step == total:
                acc = _pair_accuracy(model, enc, va_pos, va_neg, device)
                rec = {
                    "step": step,
                    "epoch": round(step / steps_per_epoch, 3),
                    "val_pair_acc": round(acc, 4),
                    "loss": round(loss_sum, 4),
                    "elapsed_min": round((time.time() - t0) / 60, 1),
                }
                history.append(rec)
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                log(f"eval {rec}")
                if acc > best:
                    best = acc
                    model.save_pretrained(out_dir)
                    tok.save_pretrained(out_dir)
                    (out_dir / "ce_config.json").write_text(json.dumps(asdict(cfg), indent=2))
                    log(f"  saved best (val_pair_acc={acc:.4f})")
    (out_dir / "best.json").write_text(json.dumps({"best_val_pair_acc": best, "history": history}, indent=2))
    return out_dir
