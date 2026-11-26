"""The H3c corrected-label rules: numbers, nationalities and plurals, and nothing else."""

from __future__ import annotations

import pytest

from daimonion.generation.lenient import lenient_outcome, lenient_tokens

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("United States.", "American"),
        ("The USA", "American"),
        ("Australia", "Australian"),
        ("6th.", "sixth"),
        ("2", "two"),
        ("Musicians.", "musician"),
        ("magazines", "magazine"),
        ("Both were composers.", "composer"),
        ("They are both gold mines.", "gold mine"),
        ("Two countries", "2 country"),
    ],
)
def test_the_three_fixable_patterns_become_correct(answer: str, gold: str) -> None:
    assert lenient_outcome(answer, [gold], "hallucinated") == "correct"


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("They are both monarchs of Saudi Arabia.", "King"),  # paraphrase: not fixable by rules
        ("10 Downing Street.", "United Kingdom"),
        ("France", "American"),
        ("3", "two"),
        ("Pianist", "composer"),
    ],
)
def test_wrong_and_paraphrased_answers_stay_hallucinated(answer: str, gold: str) -> None:
    assert lenient_outcome(answer, [gold], "hallucinated") == "hallucinated"


def test_only_hallucinated_and_borderline_outcomes_can_change() -> None:
    assert lenient_outcome("anything", ["two"], "correct") == "correct"
    assert lenient_outcome("unanswerable", ["two"], "abstained") == "abstained"
    assert lenient_outcome("2", ["two"], "borderline") == "correct"
    assert lenient_outcome("David Jason.", ["Sir David John White"], "borderline") == "borderline"


def test_short_words_and_word_endings_that_are_not_plurals_are_left_alone() -> None:
    assert lenient_tokens("bus analysis glass us") == ["bus", "analysis", "glass", "us"]
    assert lenient_tokens("the United Kingdom's 1st city") == ["country_uk", "s", "1", "city"]
