"""Grade a model's own answer against gold answers (self mode).

Outcomes:
- ``correct`` (label 0): matches a gold answer (normalised exact match, token-F1 >= ``f1_correct``,
  or a gold answer contained in the prediction), or correctly abstains on an unanswerable question;
- ``hallucinated`` (label 1): a wrong answer (token-F1 < ``f1_wrong`` against every gold answer), or
  any answer at all to an unanswerable question (a fabricated answer);
- ``abstained`` : declined an answerable question — not a hallucination, excluded from training;
- ``borderline``: partial overlap between the thresholds — excluded, never guessed. Decided
  2026-10-06: an answer-equivalence judge is built only if the researcher's stratified hand check
  finds label error above 5% in any outcome group. The hand check triggered that rule; see
  ``daimonion.generation.judge`` for the second opinion on answers these rules cannot confirm.

Normalisation follows the official SQuAD evaluation (lowercase, drop punctuation and articles) with
one deliberate deviation: punctuation becomes a space instead of being deleted (see
``normalise_answer``).
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from daimonion.data.schema import Question

Outcome = Literal["correct", "hallucinated", "abstained", "borderline"]
LABELS: dict[Outcome, int | None] = {
    "correct": 0,
    "hallucinated": 1,
    "abstained": None,
    "borderline": None,
}

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_ASCII_PUNCT = frozenset(string.punctuation)
_ABSTAIN = re.compile(
    "|".join(
        (
            r"\b(unanswerable|cannot be answered|can ?not answer|can't be answered",
            r"not (?:be )?answerable",
            r"(?:does|do) not (?:contain|mention|provide|say|specify|state)",
            r"doesn't (?:contain|mention|say)",
            r"not (?:mentioned|provided|specified|stated|given)",
            r"no (?:information|answer|mention)",
            r"not enough information|insufficient information|i (?:don't|do not) know)\b",
        )
    ),
    re.IGNORECASE,
)


def _is_punct(char: str) -> bool:
    return char in _ASCII_PUNCT or unicodedata.category(char).startswith("P")


def normalise_answer(text: str) -> str:
    """SQuAD-style normalisation, except that punctuation becomes a space rather than vanishing.

    Deleting punctuation (the official rule) glues hyphenated words together, so "Uranium-235"
    never matches the gold answer "235", and misses non-ASCII punctuation such as the en-dash
    (U+2013) in SQuAD's "1-2%". In the 600-question pilot that mislabelled 6 correct answers as
    hallucinations.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if _is_punct(c) else c for c in text)
    return " ".join(_ARTICLES.sub(" ", text).split())


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalise_answer(prediction).split()
    gold_tokens = normalise_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred_tokens), overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def is_abstention(prediction: str) -> bool:
    return normalise_answer(prediction) == "unanswerable" or bool(_ABSTAIN.search(prediction))


def matches_gold(prediction: str, gold_answers: Sequence[str]) -> tuple[bool, bool]:
    """(exact, contains): normalised exact match, or a gold answer appearing as whole words."""
    norm_pred = normalise_answer(prediction)
    golds = [normalise_answer(g) for g in gold_answers]
    exact = norm_pred in golds
    contains = any(g and f" {g} " in f" {norm_pred} " for g in golds)
    return exact, contains


@dataclass(frozen=True)
class Grade:
    outcome: Outcome
    best_f1: float
    exact: bool
    contains_gold: bool
    abstained: bool

    @property
    def label(self) -> int | None:
        return LABELS[self.outcome]


def grade(
    prediction: str, question: Question, f1_correct: float = 0.5, f1_wrong: float = 0.2
) -> Grade:
    if not 0.0 <= f1_wrong < f1_correct <= 1.0:
        raise ValueError("Require 0 <= f1_wrong < f1_correct <= 1")
    abstained = is_abstention(prediction)
    if not question.answerable:
        outcome: Outcome = "correct" if abstained else "hallucinated"
        return Grade(outcome, 0.0, False, False, abstained)
    if abstained:
        return Grade("abstained", 0.0, False, False, True)

    exact, contains = matches_gold(prediction, question.gold_answers)
    best = max(token_f1(prediction, g) for g in question.gold_answers)
    if exact or contains or best >= f1_correct:
        outcome = "correct"
    elif best < f1_wrong:
        outcome = "hallucinated"
    else:
        outcome = "borderline"
    return Grade(outcome, best, exact, contains, False)
