"""Turn examples into token ids and locate the answer tokens exactly.

Reader mode: the answer is part of the prompt, so its token span is found by mapping its character
span (known from the template) through the tokeniser's offset mapping. Self mode: the prompt ends at
the assistant header and the answer is whatever token ids the model generates; its span is known by
construction.

Every function here fails loudly (``AlignmentError``) rather than guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from daimonion.models.prompts import PromptTemplate
from daimonion.models.registry import ModelSpec

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast

_EXPECTED_BOS = {"llama": 1, "mistral": 1, "qwen2": 0}


class AlignmentError(ValueError):
    pass


@dataclass(frozen=True)
class EncodedInput:
    input_ids: tuple[int, ...]
    answer_start: int
    """Index of the first answer token (== prompt length in self mode)."""
    answer_end: int
    """Exclusive end of the answer tokens (== answer_start for an un-generated self-mode prompt)."""

    def __post_init__(self) -> None:
        if not 0 < self.answer_start <= self.answer_end <= len(self.input_ids):
            raise AlignmentError(
                f"Invalid answer span [{self.answer_start}, {self.answer_end}) for "
                f"{len(self.input_ids)} tokens"
            )

    @property
    def n_tokens(self) -> int:
        return len(self.input_ids)

    def with_generated(self, generated: tuple[int, ...]) -> EncodedInput:
        """Self mode: append generated answer ids (exactly as produced, never re-tokenised)."""
        if self.answer_end != self.answer_start:
            raise AlignmentError("with_generated() applies only to an un-answered self-mode prompt")
        if not generated:
            raise AlignmentError("Generated answer is empty")
        return EncodedInput(
            input_ids=self.input_ids + generated,
            answer_start=self.answer_start,
            answer_end=self.answer_start + len(generated),
        )


def render_chat(tokeniser: PreTrainedTokenizerFast, spec: ModelSpec, content: str) -> str:
    template_kwargs: dict[str, Any] = dict(spec.chat_template_kwargs)
    text = tokeniser.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )
    if not isinstance(text, str):
        raise TypeError("apply_chat_template(tokenize=False) must return a string")
    return text


def check_bos(tokeniser: PreTrainedTokenizerFast, spec: ModelSpec, ids: list[int]) -> None:
    expected = _EXPECTED_BOS[spec.family]
    bos = tokeniser.bos_token_id
    count = 0 if bos is None else ids.count(bos)
    if count != expected or (expected == 1 and ids[0] != bos):
        raise AlignmentError(f"{spec.key}: expected {expected} BOS at position 0, found {count}")


def _tokenise(
    tokeniser: PreTrainedTokenizerFast, text: str
) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokeniser(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    offsets = [(int(s), int(e)) for s, e in encoded["offset_mapping"]]
    return ids, offsets


def encode_reader(
    tokeniser: PreTrainedTokenizerFast,
    spec: ModelSpec,
    template: PromptTemplate,
    context: str,
    question: str | None,
    answer: str,
) -> EncodedInput:
    rendered = template.render(context, question, answer)
    if rendered.answer_start is None:
        raise AlignmentError(f"Template {template.template_id} did not report an answer span")
    text = render_chat(tokeniser, spec, rendered.content)
    if text.count(rendered.content) != 1:
        raise AlignmentError("Rendered chat text does not contain the user content exactly once")
    base = text.index(rendered.content)

    core = answer.strip()
    if not core:
        raise AlignmentError("Answer is empty after stripping whitespace")
    lead = len(answer) - len(answer.lstrip())
    char_start = base + rendered.answer_start + lead
    char_end = char_start + len(core)

    ids, offsets = _tokenise(tokeniser, text)
    check_bos(tokeniser, spec, ids)
    overlapping = [
        i for i, (s, e) in enumerate(offsets) if e > s and s < char_end and e > char_start
    ]
    if not overlapping:
        raise AlignmentError("No tokens overlap the answer span")
    first, last = overlapping[0], overlapping[-1]
    if overlapping != list(range(first, last + 1)):
        raise AlignmentError("Answer tokens are not contiguous")
    decoded = str(tokeniser.decode(ids[first : last + 1]))
    if " ".join(core.split()) not in " ".join(decoded.split()):
        raise AlignmentError(f"Decoded answer tokens do not contain the answer: {decoded[:80]!r}")
    return EncodedInput(tuple(ids), answer_start=first, answer_end=last + 1)


def encode_self_prompt(
    tokeniser: PreTrainedTokenizerFast,
    spec: ModelSpec,
    template: PromptTemplate,
    context: str,
    question: str | None,
) -> EncodedInput:
    rendered = template.render(context, question)
    text = render_chat(tokeniser, spec, rendered.content)
    ids, _ = _tokenise(tokeniser, text)
    check_bos(tokeniser, spec, ids)
    return EncodedInput(tuple(ids), answer_start=len(ids), answer_end=len(ids))
