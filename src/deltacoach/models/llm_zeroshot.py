"""Zero-shot LLM judge: score = logit("Yes") - logit("No") for
"Would this reply change the original poster's view?".

A local open-weights model is used so the comparison is reproducible and free.
Its training data predates 2026, so the crawled 2026 test posts are unseen.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .baselines import Scorer

MODELS = {
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",
}
SYSTEM = (
    "You are an expert judge of persuasion on the subreddit r/changemyview, where the original poster (OP) "
    "awards a delta to replies that changed their view."
)
QUESTION = (
    "Would this reply change the OP's view enough for the OP to award it a delta? Answer with a single word: Yes or No."
)


def load_llm(alias: str):
    name = MODELS.get(alias, alias)
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
    return tok, model


def truncate(tok, text: str, n: int) -> str:
    ids = tok(text or "", add_special_tokens=False)["input_ids"]
    return text if len(ids) <= n else tok.decode(ids[:n]) + " ..."


class LLMScorer(Scorer):
    def __init__(
        self, alias: str = "qwen3-4b", max_post_tokens: int = 400, max_reply_tokens: int = 700, batch_size: int = 8
    ):
        self.name = f"llm_{alias}"
        self.tok, self.model = load_llm(alias)
        self.max_post, self.max_reply, self.bs = max_post_tokens, max_reply_tokens, batch_size
        self.yes = self.tok("Yes", add_special_tokens=False)["input_ids"][0]
        self.no = self.tok("No", add_special_tokens=False)["input_ids"][0]

    def prompt(self, post: str, reply: str) -> str:
        msg = (
            f'Original post:\n"""\n{truncate(self.tok, post, self.max_post)}\n"""\n\n'
            f'Reply:\n"""\n{truncate(self.tok, reply, self.max_reply)}\n"""\n\n{QUESTION}'
        )
        return self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def score(self, examples: list[dict]) -> np.ndarray:
        if not hasattr(self, "_cache"):
            self._cache: dict[tuple[str, str], float] = {}  # pools share candidates across settings
        todo = list({(e["post"], e["text"]) for e in examples if (e["post"], e["text"]) not in self._cache})
        prompts = [self.prompt(p, t) for p, t in todo]
        order = np.argsort([len(p) for p in prompts])
        for i in range(0, len(order), self.bs):
            idx = order[i : i + self.bs]
            batch = self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True).to("cuda")
            # Project only the last position onto the two answer tokens, in fp32: cheaper than full-vocab
            # logits for every position, and avoids bf16 rounding (~0.1 at logit scale) that creates ties.
            h = self.model.model(**batch).last_hidden_state[:, -1, :].float()
            w = self.model.lm_head.weight[[self.yes, self.no]].float()
            logits = h @ w.T
            for j, v in zip(idx, (logits[:, 0] - logits[:, 1]).cpu().numpy()):
                self._cache[todo[j]] = float(v)
        return np.array([self._cache[(e["post"], e["text"])] for e in examples], dtype=np.float32)
