"""Interpretable hand-crafted features of a (post, reply) pair.

Inspired by Tan et al. (2016) "Winning Arguments": length, interplay with the
original post (word overlap), hedging, evidence markers and politeness.
"""

from __future__ import annotations

import re

import numpy as np

WORD_RE = re.compile(r"[a-z']+")
SENT_RE = re.compile(r"(?<=[.!?])\s+")
STOP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "then",
    "so",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "about",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "i",
    "you",
    "he",
    "she",
    "we",
    "they",
    "me",
    "him",
    "her",
    "us",
    "them",
    "my",
    "your",
    "his",
    "our",
    "their",
    "what",
    "which",
    "who",
    "whom",
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
    "not",
    "no",
    "yes",
    "can",
    "could",
    "would",
    "should",
    "will",
    "just",
    "than",
    "too",
    "very",
    "there",
    "here",
    "from",
    "up",
    "down",
    "out",
    "into",
    "over",
    "under",
    "again",
    "further",
    "once",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "only",
    "own",
    "same",
}
HEDGES = {
    "might",
    "maybe",
    "perhaps",
    "possibly",
    "probably",
    "likely",
    "seems",
    "seem",
    "suggest",
    "suggests",
    "generally",
    "often",
    "usually",
    "somewhat",
    "arguably",
    "could",
}
CERTAIN = {
    "definitely",
    "clearly",
    "obviously",
    "always",
    "never",
    "certainly",
    "undeniably",
    "absolutely",
    "everyone",
    "nobody",
    "literally",
}
CONCEDE = {"agree", "fair", "true", "granted", "admittedly", "understand", "right"}
CONTRAST = {"however", "but", "although", "though", "whereas", "yet", "nevertheless"}
RUDE = {
    "stupid",
    "idiot",
    "idiotic",
    "dumb",
    "ridiculous",
    "absurd",
    "nonsense",
    "moron",
    "pathetic",
    "ignorant",
    "lol",
    "lmao",
    "clown",
    "delusional",
}
EVIDENCE = {
    "study",
    "studies",
    "research",
    "data",
    "evidence",
    "source",
    "according",
    "percent",
    "statistics",
    "survey",
    "report",
    "paper",
    "published",
}

FEATURE_NAMES = [
    "log_words",
    "log_sentences",
    "avg_sentence_len",
    "n_paragraphs",
    "n_links",
    "n_quote_lines",
    "n_list_items",
    "question_rate",
    "exclaim_rate",
    "number_rate",
    "you_rate",
    "i_rate",
    "hedge_rate",
    "certain_rate",
    "concede_rate",
    "contrast_rate",
    "rude_rate",
    "evidence_rate",
    "bold",
    "jaccard_post",
    "frac_reply_in_post",
    "frac_post_in_reply",
    "log_len_ratio",
]


def _content(words):
    return {w for w in words if w not in STOP and len(w) > 2}


def featurize(post: str, reply: str) -> np.ndarray:
    words = WORD_RE.findall(reply.lower())
    n = max(len(words), 1)
    sents = [s for s in SENT_RE.split(reply) if s.strip()]
    lines = reply.splitlines()
    pw = WORD_RE.findall(post.lower())
    cr, cp = _content(words), _content(pw)
    inter = len(cr & cp)

    def rate(vocab):
        return sum(w in vocab for w in words) / n

    return np.array(
        [
            np.log1p(len(words)),
            np.log1p(len(sents)),
            len(words) / max(len(sents), 1),
            sum(1 for p in re.split(r"\n\s*\n", reply) if p.strip()),
            len(re.findall(r"https?://", reply)),
            sum(1 for line in lines if line.lstrip().startswith(">")),
            sum(1 for line in lines if re.match(r"^\s*([-*]|\d+[.)])\s+", line)),
            reply.count("?") / max(len(sents), 1),
            reply.count("!") / max(len(sents), 1),
            len(re.findall(r"\d+(?:[.,]\d+)?%?", reply)) / n,
            sum(w in ("you", "your", "you're", "yours") for w in words) / n,
            sum(w in ("i", "me", "my", "i'm", "i've") for w in words) / n,
            rate(HEDGES),
            rate(CERTAIN),
            rate(CONCEDE),
            rate(CONTRAST),
            rate(RUDE),
            rate(EVIDENCE),
            float("**" in reply),
            inter / max(len(cr | cp), 1),
            inter / max(len(cr), 1),
            inter / max(len(cp), 1),
            np.log1p(len(words)) - np.log1p(len(pw)),
        ],
        dtype=np.float32,
    )


def featurize_many(posts: list[str], replies: list[str]) -> np.ndarray:
    return np.stack([featurize(p, r) for p, r in zip(posts, replies)])
