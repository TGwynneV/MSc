"""HaluEval adapter (github.com/RUCAIBox/HaluEval, data/*.json — JSON Lines despite the extension).

Reader mode: every row of the qa, dialogue and summarization files yields two examples for the same
input — the reference answer (label 0) and a hallucinated answer that ChatGPT was deliberately
prompted to write (label 1). Both examples share a group so they never straddle a split.

Self mode: the qa file also yields questions (knowledge passage + question) whose gold answer is the
reference answer, grouped by knowledge passage.

``generator`` is deliberately left empty: "reference vs ChatGPT" would identify the label perfectly,
so exposing it would make the generator baseline trivially perfect. The known style/length artefact
of the synthetic answers is instead measured by the length and overlap baselines.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from daimonion.data.registry import DatasetSpec
from daimonion.data.schema import Example, Question

_SUBSETS = {
    "qa": ("data/qa_data.json", "knowledge", "question", "right_answer", "hallucinated_answer"),
    "dialogue": (
        "data/dialogue_data.json",
        "knowledge",
        "dialogue_history",
        "right_response",
        "hallucinated_response",
    ),
    "summarization": (
        "data/summarization_data.json",
        "document",
        None,
        "right_summary",
        "hallucinated_summary",
    ),
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build(spec: DatasetSpec, files: dict[str, Path]) -> tuple[list[Example], dict[str, Any]]:
    examples: list[Example] = []
    skipped: Counter[str] = Counter()
    for subset, (path, context_key, question_key, right_key, wrong_key) in _SUBSETS.items():
        for index, row in enumerate(_read_jsonl(files[path])):
            context = str(row[context_key])
            question = None if question_key is None else str(row[question_key])
            group = f"halueval-{subset}:{index}"
            for label, key, source in ((0, right_key, "reference"), (1, wrong_key, "chatgpt")):
                answer = str(row.get(key) or "")
                if not answer.strip() or not context.strip():
                    skipped[f"{subset}:empty_{source}"] += 1
                    continue
                examples.append(
                    Example(
                        example_id=f"halueval-{subset}:{index}:{source}",
                        dataset="halueval",
                        subset=subset,
                        split="none",
                        context=context,
                        question=question,
                        answer=answer,
                        label=label,
                        group_key=group,
                        licence=spec.licence,
                        meta={"answer_source": source},
                    )
                )
    report: dict[str, Any] = {
        "n_examples": len(examples),
        "label_counts": dict(Counter(e.label for e in examples)),
        "subset_counts": dict(Counter(e.subset for e in examples)),
        "skipped": dict(skipped),
    }
    return examples, report


def _passage_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_questions(
    spec: DatasetSpec, files: dict[str, Path]
) -> tuple[list[Question], dict[str, Any]]:
    questions: list[Question] = []
    for index, row in enumerate(_read_jsonl(files["data/qa_data.json"])):
        answer = str(row["right_answer"]).strip()
        if not answer:
            continue
        questions.append(
            Question(
                question_id=f"halueval-qa:{index}",
                dataset="halueval",
                split="none",
                context=str(row["knowledge"]),
                question=str(row["question"]),
                gold_answers=(answer,),
                answerable=True,
                # Grouped by passage: 63 passages serve 127 questions between them, and must
                # never straddle a fold or a bootstrap resample (h3c pre-registration).
                group_key=f"halueval-qa:{_passage_key(str(row['knowledge']))}",
                licence=spec.licence,
            )
        )
    return questions, {"n_questions": len(questions)}
