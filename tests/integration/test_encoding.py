from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from daimonion.models.encoding import (
    AlignmentError,
    EncodedInput,
    encode_reader,
    encode_self_prompt,
)
from daimonion.models.positions import resolve
from daimonion.models.prompts import READER_EVALUATIVE_V1, SELF_ANSWER_V1

from .conftest import Tiny

pytestmark = pytest.mark.integration

CONTEXT = "The Eiffel Tower is in Paris. It was completed in 1889."
QUESTION = "When was the Eiffel Tower completed?"


def test_reader_answer_tokens_decode_to_answer(tiny: Tiny) -> None:
    tok = tiny.loaded.tokeniser
    enc = encode_reader(
        tok, tiny.spec, READER_EVALUATIVE_V1, CONTEXT, QUESTION, "It was completed in 1889."
    )
    decoded = tok.decode(enc.input_ids[enc.answer_start : enc.answer_end])
    assert "It was completed in 1889." in decoded
    assert 0 < enc.answer_start < enc.answer_end < enc.n_tokens


def test_bos_policy(tiny: Tiny) -> None:
    tok = tiny.loaded.tokeniser
    enc = encode_reader(tok, tiny.spec, READER_EVALUATIVE_V1, CONTEXT, QUESTION, "1889")
    bos = tok.bos_token_id
    expected = 0 if tiny.spec.family == "qwen2" else 1
    assert (0 if bos is None else list(enc.input_ids).count(bos)) == expected


def test_whitespace_around_answer_is_excluded_from_span(tiny: Tiny) -> None:
    tok = tiny.loaded.tokeniser
    enc = encode_reader(tok, tiny.spec, READER_EVALUATIVE_V1, CONTEXT, QUESTION, "\n  1889  \n")
    decoded = tok.decode(enc.input_ids[enc.answer_start : enc.answer_end])
    assert decoded.strip() == "1889"


def test_blank_answer_is_rejected(tiny: Tiny) -> None:
    with pytest.raises(AlignmentError):
        encode_reader(
            tiny.loaded.tokeniser, tiny.spec, READER_EVALUATIVE_V1, CONTEXT, QUESTION, "   "
        )


def test_self_prompt_positions_after_generation(tiny: Tiny) -> None:
    tok = tiny.loaded.tokeniser
    prompt = encode_self_prompt(tok, tiny.spec, SELF_ANSWER_V1, CONTEXT, QUESTION)
    assert prompt.answer_start == prompt.answer_end == prompt.n_tokens
    answered = prompt.with_generated((11, 12, 13))
    pos = resolve(answered)
    assert pos.pre_answer == prompt.n_tokens - 1
    assert (pos.mean_start, pos.mean_end) == (prompt.n_tokens, prompt.n_tokens + 3)
    assert pos.answer_last == answered.n_tokens - 1
    with pytest.raises(AlignmentError):
        answered.with_generated((1,))


def test_encoded_input_rejects_bad_spans() -> None:
    with pytest.raises(AlignmentError):
        EncodedInput((1, 2, 3), answer_start=0, answer_end=2)
    with pytest.raises(AlignmentError):
        EncodedInput((1, 2, 3), answer_start=2, answer_end=5)


_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc"), min_codepoint=32),
    min_size=1,
    max_size=40,
).filter(lambda s: s.strip() != "")


@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(answer=_TEXT, context=_TEXT)
def test_alignment_property_llama(tiny_llama: Tiny, answer: str, context: str) -> None:
    """For arbitrary Unicode (incl. emoji/CJK), the answer tokens always cover the answer."""
    tok = tiny_llama.loaded.tokeniser
    enc = encode_reader(tok, tiny_llama.spec, READER_EVALUATIVE_V1, context, None, answer)
    decoded = tok.decode(enc.input_ids[enc.answer_start : enc.answer_end])
    assert " ".join(answer.split()) in " ".join(decoded.split())
