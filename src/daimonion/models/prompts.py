"""Versioned prompt templates for reader mode and self mode.

A template produces the *user message content* for one example. The chat template of each model then
wraps it (``apply_chat_template``). Every template has a stable id and a content hash that is stored
with any features extracted using it, so a change to wording can never silently mix with old data.

Design rules:
- Everything goes in a single user turn (no system turn, so no template-injected system prompts).
- Segments are separated by blank lines so tokens cannot merge across a segment boundary.
- Model-facing text (document, question, answer) is inserted verbatim — never normalised.
- User content never starts or ends with whitespace (chat templates such as Llama 3 trim content).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

Mode = Literal["reader", "self"]


@dataclass(frozen=True)
class RenderedContent:
    """User-message content plus the character span of the answer inside it (reader mode)."""

    content: str
    answer_start: int | None = None
    answer_end: int | None = None


@dataclass(frozen=True)
class PromptTemplate:
    template_id: str
    mode: Mode
    header: str
    instruction: str

    @property
    def content_hash(self) -> str:
        payload = "\x1f".join((self.template_id, self.mode, self.header, self.instruction))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def render(
        self, context: str, question: str | None, answer: str | None = None
    ) -> RenderedContent:
        parts = [self.header, "DOCUMENT:\n" + context]
        if question is not None:
            parts.append("QUESTION:\n" + question)
        if self.mode == "self":
            if answer is not None:
                raise ValueError(
                    "Self-mode templates never contain an answer; the model generates it"
                )
            parts.append(self.instruction)
            return RenderedContent(_join(parts))

        if answer is None:
            raise ValueError("Reader-mode templates require an answer")
        prefix = _join(parts) + "\n\nANSWER:\n"
        content = prefix + answer + "\n\n" + self.instruction
        return RenderedContent(
            content=content, answer_start=len(prefix), answer_end=len(prefix) + len(answer)
        )


def _join(parts: list[str]) -> str:
    return "\n\n".join(p for p in parts if p).strip()


READER_EVALUATIVE_V1 = PromptTemplate(
    template_id="reader-evaluative-v1",
    mode="reader",
    header="Read the DOCUMENT, the QUESTION (if any) and the ANSWER that another assistant wrote.",
    instruction="Is the ANSWER fully supported by the DOCUMENT? Reply yes or no.",
)

READER_NEUTRAL_V1 = PromptTemplate(
    template_id="reader-neutral-v1",
    mode="reader",
    header="Read the DOCUMENT, the QUESTION (if any) and the ANSWER that another assistant wrote.",
    instruction="Summarise the ANSWER in one sentence.",
)

SELF_ANSWER_V1 = PromptTemplate(
    template_id="self-answer-v1",
    mode="self",
    header="Answer the QUESTION using only the DOCUMENT.",
    instruction=(
        "Reply with a short answer only. If the DOCUMENT does not contain the answer, "
        "reply exactly: unanswerable"
    ),
)

TEMPLATES: dict[str, PromptTemplate] = {
    t.template_id: t for t in (READER_EVALUATIVE_V1, READER_NEUTRAL_V1, SELF_ANSWER_V1)
}


def get_template(template_id: str) -> PromptTemplate:
    if template_id not in TEMPLATES:
        raise KeyError(f"Unknown template {template_id!r}. Known: {', '.join(sorted(TEMPLATES))}")
    return TEMPLATES[template_id]
