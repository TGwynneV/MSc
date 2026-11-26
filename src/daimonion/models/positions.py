"""Named token positions at which hidden states are read.

Positions are always explicit indices into the unpadded sequence — never ``-1`` — so padding,
special end-of-turn tokens and batching can never shift what is being read.

- ``pre_answer``: the last token before the answer. In self mode this is the moment the model
  chooses its first answer token ("knows before it speaks"); in reader mode it has seen only the
  document and question, so it acts as an answer-blind control.
- ``answer_last``: the last answer token.
- ``answer_mean``: mean over all answer tokens (computed in fp32).
- ``final``: the last token of the full reader prompt, after the evaluative question (reader only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from daimonion.models.encoding import EncodedInput

PositionName = Literal["pre_answer", "answer_last", "answer_mean", "final"]
SINGLE_POSITIONS: tuple[PositionName, ...] = ("pre_answer", "answer_last", "final")
ALL_POSITIONS: tuple[PositionName, ...] = ("pre_answer", "answer_last", "answer_mean", "final")


@dataclass(frozen=True)
class ResolvedPositions:
    pre_answer: int
    answer_last: int
    final: int
    mean_start: int
    mean_end: int

    def single(self, name: PositionName) -> int:
        if name == "answer_mean":
            raise ValueError("answer_mean is a range, not a single index")
        index: int = getattr(self, name)
        return index


def resolve(encoded: EncodedInput) -> ResolvedPositions:
    if encoded.answer_end <= encoded.answer_start:
        raise ValueError("Positions require an encoded input that includes the answer")
    return ResolvedPositions(
        pre_answer=encoded.answer_start - 1,
        answer_last=encoded.answer_end - 1,
        final=encoded.n_tokens - 1,
        mean_start=encoded.answer_start,
        mean_end=encoded.answer_end,
    )
