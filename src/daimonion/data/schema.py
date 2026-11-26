"""Canonical example schema shared by every dataset adapter and both study modes.

Every adapter converts its source format into ``Example`` rows so that prompting, extraction,
splitting and evaluation never depend on dataset-specific field names.

Label convention (enforced everywhere): 1 = hallucinated, 0 = faithful.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1
Split = Literal["train", "test", "none"]
_SEP = "\x1f"


class Span(BaseModel):
    """A character range [start, end) inside ``Example.answer``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    label_type: str
    text: str


class Example(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    example_id: str = Field(description="Globally unique: '<dataset>:<native id>'")
    dataset: str
    subset: str | None = None
    split: Split
    context: str = Field(description="The document the answer must be supported by (verbatim)")
    question: str | None = None
    answer: str
    label: Literal[0, 1]
    spans: tuple[Span, ...] = ()
    generator: str | None = None
    group_key: str = Field(description="Examples sharing a group never straddle a split")
    licence: str
    meta: dict[str, str | int | float | bool | None] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Example:
        if not self.answer.strip():
            raise ValueError(f"{self.example_id}: empty answer")
        if not self.context.strip():
            raise ValueError(f"{self.example_id}: empty context")
        for span in self.spans:
            if span.end > len(self.answer) or span.start >= span.end:
                raise ValueError(f"{self.example_id}: span {span} outside answer bounds")
        return self

    @property
    def input_key(self) -> str:
        """Identity of the *input* (document + question), used to detect cross-dataset overlap."""
        return content_hash(self.context, self.question or "")

    @property
    def dedup_key(self) -> str:
        """Identity of the full (document, question, answer) triple."""
        return content_hash(self.context, self.question or "", self.answer)


class Question(BaseModel):
    """A self-mode item: a question with known gold answers, before any model has answered it.

    After the model generates an answer and it is graded, it becomes an ``Example`` whose answer is
    the generated text and whose label comes from the grading.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: str = Field(description="Globally unique: '<dataset>:<native id>'")
    dataset: str
    split: Split
    context: str
    question: str
    gold_answers: tuple[str, ...] = Field(description="Empty when the question is unanswerable")
    answerable: bool
    group_key: str
    licence: str
    meta: dict[str, str | int | float | bool | None] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Question:
        if self.answerable != bool(self.gold_answers):
            raise ValueError(f"{self.question_id}: answerable must match presence of gold answers")
        if not self.context.strip() or not self.question.strip():
            raise ValueError(f"{self.question_id}: empty context or question")
        return self

    @property
    def input_key(self) -> str:
        return content_hash(self.context, self.question)


def questions_to_frame(questions: list[Question]) -> pd.DataFrame:
    rows = []
    for q in questions:
        row = q.model_dump(exclude={"gold_answers", "meta"})
        row["gold_answers"] = json.dumps(list(q.gold_answers), ensure_ascii=False)
        row["meta"] = json.dumps(q.meta, ensure_ascii=False, sort_keys=True)
        row["input_key"] = q.input_key
        rows.append(row)
    return pd.DataFrame(rows)


def questions_from_frame(frame: pd.DataFrame) -> list[Question]:
    questions = []
    for record in frame.to_dict(orient="records"):
        record.pop("input_key", None)
        record["gold_answers"] = tuple(json.loads(record["gold_answers"]))
        record["meta"] = json.loads(record["meta"])
        questions.append(Question.model_validate(record))
    return questions


def normalise_for_key(text: str) -> str:
    """Normalisation used ONLY for identity keys — never for text a model sees."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def content_hash(*parts: str) -> str:
    joined = _SEP.join(normalise_for_key(p) for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def to_frame(examples: list[Example]) -> pd.DataFrame:
    """Flatten examples to a DataFrame suitable for parquet (spans/meta stored as JSON)."""
    rows = []
    for ex in examples:
        row = ex.model_dump(exclude={"spans", "meta"})
        row["spans"] = json.dumps([s.model_dump() for s in ex.spans], ensure_ascii=False)
        row["meta"] = json.dumps(ex.meta, ensure_ascii=False, sort_keys=True)
        row["input_key"] = ex.input_key
        row["dedup_key"] = ex.dedup_key
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.attrs["schema_version"] = SCHEMA_VERSION
    return frame


def from_frame(frame: pd.DataFrame) -> list[Example]:
    examples = []
    for record in frame.to_dict(orient="records"):
        record.pop("input_key", None)
        record.pop("dedup_key", None)
        record["spans"] = tuple(Span(**s) for s in json.loads(record["spans"]))
        record["meta"] = json.loads(record["meta"])
        examples.append(Example.model_validate(record))
    return examples
