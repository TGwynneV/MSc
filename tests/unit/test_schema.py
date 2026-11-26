from __future__ import annotations

import pytest
from pydantic import ValidationError

from daimonion.data.schema import Example, Span, content_hash, from_frame, to_frame

pytestmark = pytest.mark.unit


def make(**overrides: object) -> Example:
    fields: dict[str, object] = {
        "example_id": "toy:1",
        "dataset": "toy",
        "split": "train",
        "context": "The sky is blue.",
        "question": "What colour is the sky?",
        "answer": "Blue.",
        "label": 0,
        "group_key": "toy:g1",
        "licence": "test",
    }
    fields.update(overrides)
    return Example.model_validate(fields)


def test_span_outside_answer_is_rejected() -> None:
    with pytest.raises(ValidationError, match="outside answer bounds"):
        make(label=1, spans=(Span(start=0, end=99, label_type="x", text="Blue."),))


def test_empty_answer_is_rejected() -> None:
    with pytest.raises(ValidationError, match="empty answer"):
        make(answer="   ")


def test_label_must_be_binary() -> None:
    with pytest.raises(ValidationError):
        make(label=2)


def test_keys_ignore_case_and_whitespace_only() -> None:
    a = make(context="The  sky is Blue.")
    b = make(context="the sky is blue.")
    c = make(answer="Green.")
    assert a.input_key == b.input_key
    assert a.dedup_key == b.dedup_key
    assert a.input_key == c.input_key
    assert a.dedup_key != c.dedup_key


def test_content_hash_separates_fields() -> None:
    assert content_hash("ab", "c") != content_hash("a", "bc")


def test_frame_round_trip_preserves_examples() -> None:
    examples = [
        make(),
        make(
            example_id="toy:2",
            label=1,
            answer="Blue, and it rains frogs.",
            spans=(Span(start=10, end=25, label_type="baseless", text="it rains frogs."),),
            meta={"source": "unit", "n": 3, "flag": True, "none": None},
        ),
    ]
    assert from_frame(to_frame(examples)) == examples
