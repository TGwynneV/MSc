"""Lenient re-grading for the H3c exploratory corrected-label check.

Specified on 2026-10-20 after the H3c hand check and BEFORE any detector was scored on HaluEval
(configs/preregistration/h3c_self_mode_transfer_halueval.yaml). The hand check found that the rule
grader marks correct answers wrong in four ways. This module fixes the three that rules can fix, and
nothing else:

- number words and digits: "two" = "2", "sixth" = "6th" = "6" (cardinals and ordinals 0-20, the
  tens, and "hundred");
- a nationality and its country, from a fixed list: "American" = "United States" = "USA";
- singular and plural: "musicians" = "musician", "mines" = "mine", "countries" = "country".

Paraphrase ("monarchs" for "King") is not fixable by rules and is left as it is. The thresholds,
the abstention test and the meaning of each outcome are unchanged from
``daimonion.generation.grade``.
Only answers the rules graded "hallucinated" or "borderline" can change; every rule makes matching
more lenient, so a "correct" answer stays correct.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from daimonion.generation.grade import Outcome, normalise_answer

_CARDINALS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
_ORDINALS = [
    "zeroth",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
]
_TENS = {
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "thirtieth": 30, "fortieth": 40, "fiftieth": 50, "sixtieth": 60,
    "seventieth": 70, "eightieth": 80, "ninetieth": 90, "hundred": 100, "hundredth": 100,
}  # fmt: skip
NUMBER_WORDS: dict[str, str] = {
    **{w: str(i) for i, w in enumerate(_CARDINALS)},
    **{w: str(i) for i, w in enumerate(_ORDINALS)},
    **{w: str(n) for w, n in _TENS.items()},
}
_DIGIT_ORDINAL = re.compile(r"^(\d+)(?:st|nd|rd|th)$")

# Nationality and country names, each group mapped to one key. Multi-word names are matched first.
_COUNTRIES: dict[str, tuple[str, ...]] = {
    "us": ("united states of america", "united states", "usa", "america", "american", "americans"),
    "uk": ("united kingdom", "great britain", "britain", "british", "uk"),
    "england": ("england", "english"),
    "scotland": ("scotland", "scottish", "scots"),
    "wales": ("wales", "welsh"),
    "ireland": ("ireland", "irish"),
    "australia": ("australia", "australian", "australians"),
    "new_zealand": ("new zealand", "new zealander"),
    "canada": ("canada", "canadian", "canadians"),
    "france": ("france", "french"),
    "germany": ("germany", "german", "germans"),
    "italy": ("italy", "italian", "italians"),
    "spain": ("spain", "spanish"),
    "portugal": ("portugal", "portuguese"),
    "netherlands": ("netherlands", "holland", "dutch"),
    "belgium": ("belgium", "belgian"),
    "switzerland": ("switzerland", "swiss"),
    "austria": ("austria", "austrian"),
    "sweden": ("sweden", "swedish"),
    "norway": ("norway", "norwegian"),
    "denmark": ("denmark", "danish"),
    "finland": ("finland", "finnish"),
    "poland": ("poland", "polish"),
    "russia": ("russia", "russian", "russians"),
    "ukraine": ("ukraine", "ukrainian"),
    "greece": ("greece", "greek"),
    "turkey": ("turkey", "turkish"),
    "china": ("china", "chinese"),
    "japan": ("japan", "japanese"),
    "south_korea": ("south korea", "south korean"),
    "north_korea": ("north korea", "north korean"),
    "india": ("india", "indian", "indians"),
    "pakistan": ("pakistan", "pakistani"),
    "mexico": ("mexico", "mexican"),
    "brazil": ("brazil", "brazilian"),
    "argentina": ("argentina", "argentine", "argentinian"),
    "egypt": ("egypt", "egyptian"),
    "south_africa": ("south africa", "south african"),
    "nigeria": ("nigeria", "nigerian"),
    "israel": ("israel", "israeli"),
    "iran": ("iran", "iranian"),
    "saudi_arabia": ("saudi arabia", "saudi"),
    "philippines": ("philippines", "filipino"),
}
_COUNTRY_PATTERN = re.compile(
    r"\b("
    + "|".join(
        re.escape(name)
        for name in sorted(
            {n for names in _COUNTRIES.values() for n in names}, key=len, reverse=True
        )
    )
    + r")\b"
)
_COUNTRY_KEY = {name: f"country_{key}" for key, names in _COUNTRIES.items() for name in names}


def _singular(token: str) -> str:
    if len(token) <= 3 or token.isdigit() or token.startswith("country_"):
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith("es") and token[:-2].endswith(("s", "x", "z", "ch", "sh")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def lenient_tokens(text: str) -> list[str]:
    """The grader's normalisation, then countries, number words and plurals mapped to one form."""
    norm = _COUNTRY_PATTERN.sub(lambda m: _COUNTRY_KEY[m.group(1)], normalise_answer(text))
    out = []
    for token in norm.split():
        digit = _DIGIT_ORDINAL.match(token)
        token = digit.group(1) if digit else NUMBER_WORDS.get(token, token)
        out.append(_singular(token))
    return out


def lenient_f1(prediction: str, gold: str) -> float:
    pred, ref = lenient_tokens(prediction), lenient_tokens(gold)
    if not pred or not ref:
        return float(pred == ref)
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def lenient_outcome(
    prediction: str,
    gold_answers: Sequence[str],
    rule_outcome: Outcome,
    f1_correct: float = 0.5,
    f1_wrong: float = 0.2,
) -> Outcome:
    """Re-grade one answer; only "hallucinated" and "borderline" rule outcomes can change."""
    if rule_outcome not in ("hallucinated", "borderline"):
        return rule_outcome
    pred = " ".join(lenient_tokens(prediction))
    golds = [" ".join(lenient_tokens(g)) for g in gold_answers]
    exact = pred in golds
    contains = any(g and f" {g} " in f" {pred} " for g in golds)
    best = max(lenient_f1(prediction, g) for g in gold_answers)
    if exact or contains or best >= f1_correct:
        return "correct"
    if best < f1_wrong:
        return "hallucinated"
    return "borderline"
