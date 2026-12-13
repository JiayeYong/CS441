"""Text cleaning that removes label leakage from posts and comments."""

import re

# Δ (U+0394), ∆ (U+2206), HTML entity, !delta command, the word "delta(s)"
DELTA_RE = re.compile(r"(Δ|∆|&#8710;|&#916;|!delta\b|\bdeltas?\b)", re.I)
EDIT_LINE_RE = re.compile(r"^\W*(edit|update|eta)\b", re.I)
THANKS_RE = re.compile(r"\b(thank|thanks|awarded|changed my (view|mind))\b", re.I)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
# Old CMV posts carry a moderator footer starting with this sentence.
MOD_FOOTER_RE = re.compile(r"_{3,}\s*\n+\s*>\s*\*?Hello,? users of CMV!.*", re.S | re.I)

DELETED = {"[deleted]", "[removed]", ""}


def _drop_delta_sentences(line):
    if not DELTA_RE.search(line):
        return line
    keep = [s for s in SENT_SPLIT_RE.split(line) if not DELTA_RE.search(s)]
    return " ".join(keep)


def clean_comment(text):
    """Drop sentences mentioning deltas and 'Edit: thanks ...' lines added afterwards."""
    if text is None:
        return ""
    out = []
    for line in text.splitlines():
        if EDIT_LINE_RE.match(line) and (DELTA_RE.search(line) or THANKS_RE.search(line)):
            continue
        out.append(_drop_delta_sentences(line))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def clean_post(text):
    """Remove the mod footer, all edit/update lines (written after replies came in)
    and sentences mentioning deltas."""
    if text is None:
        return ""
    text = MOD_FOOTER_RE.sub("", text)
    out = [_drop_delta_sentences(line) for line in text.splitlines() if not EDIT_LINE_RE.match(line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def n_words(text):
    return len(text.split()) if text else 0
