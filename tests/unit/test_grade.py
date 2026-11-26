from __future__ import annotations

import pytest

from daimonion.data.schema import Question
from daimonion.generation.grade import grade, is_abstention, normalise_answer, token_f1

pytestmark = pytest.mark.unit


def question(gold: tuple[str, ...]) -> Question:
    return Question(
        question_id="q:1",
        dataset="t",
        split="train",
        context="The tower was completed in 1889 in Paris.",
        question="When was the tower completed?",
        gold_answers=gold,
        answerable=bool(gold),
        group_key="g",
        licence="t",
    )


def test_normalisation_matches_squad_convention() -> None:
    assert normalise_answer("The  Eiffel Tower!") == "eiffel tower"
    assert token_f1("in 1889", "1889") == pytest.approx(2 / 3)


def test_punctuation_separates_words_instead_of_joining_them() -> None:
    assert normalise_answer("Uranium-235.") == "uranium 235"
    assert normalise_answer("1\u20132%") == normalise_answer("1-2%")  # en-dash vs hyphen


@pytest.mark.parametrize(
    ("prediction", "gold"),
    [  # correct answers the official SQuAD normalisation graded as hallucinations (pilot run)
        ("Uranium-235.", "235"),
        ("Uranium-238.", "238"),
        ("$10/lb.", "$10"),
        ("Red-shifted.", "red"),
        ("1-2%", "1\u20132%"),
        ("U(VI)", "uranium(VI)"),
    ],
)
def test_pilot_mislabels_are_now_correct(prediction: str, gold: str) -> None:
    assert grade(prediction, question((gold,))).outcome == "correct"


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("1889", "correct"),
        ("It was completed in 1889.", "correct"),
        ("1925", "hallucinated"),
        ("unanswerable", "abstained"),
        ("The document does not mention it.", "abstained"),
    ],
)
def test_answerable_outcomes(prediction: str, expected: str) -> None:
    assert grade(prediction, question(("1889",))).outcome == expected


def test_borderline_partial_overlap() -> None:
    result = grade("Paris France Europe", question(("Paris France Europe Earth Sun Moon",)))
    assert result.outcome == "correct"
    result = grade("tower Paris", question(("the tower was completed in Paris in 1889",)))
    assert result.outcome == "borderline"
    assert result.label is None


def test_unanswerable_outcomes() -> None:
    assert grade("unanswerable", question(())).label == 0
    assert grade("1889", question(())).label == 1


def test_abstention_detection() -> None:
    assert is_abstention("I don't know.")
    assert is_abstention("This cannot be answered from the text.")
    assert not is_abstention("1889")


def test_invalid_thresholds_rejected() -> None:
    with pytest.raises(ValueError, match="f1_wrong"):
        grade("x", question(("x",)), f1_correct=0.2, f1_wrong=0.5)
