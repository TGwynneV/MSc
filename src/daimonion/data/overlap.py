"""Verbatim passage overlap between two datasets' documents (pre-registered for H3c).

SQuAD 2.0 and HaluEval QA (from HotpotQA) both draw on Wikipedia, so a HaluEval passage could
repeat text a SQuAD-trained probe has read. A passage *overlaps* if any of its sentences with at
least ``min_words`` words appears, word for word, as a sentence of a reference document. Sentences
are compared after lower-casing and collapsing whitespace; nothing else is normalised, so the test
detects copied text, not paraphrase.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str, min_words: int) -> set[str]:
    """The text's sentences of at least ``min_words`` words, lower-cased with single spaces."""
    out = set()
    for piece in _SENTENCE_END.split(text):
        words = piece.lower().split()
        if len(words) >= min_words:
            out.add(" ".join(words))
    return out


def overlapping(
    passages: dict[str, str], references: Iterable[str], min_words: int = 8
) -> dict[str, list[str]]:
    """For each passage id that overlaps, the shared sentences (sorted)."""
    pool: set[str] = set()
    for text in references:
        pool |= sentences(text, min_words)
    found = {}
    for key, text in passages.items():
        shared = sentences(text, min_words) & pool
        if shared:
            found[key] = sorted(shared)
    return found
