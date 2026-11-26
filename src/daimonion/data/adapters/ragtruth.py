"""RAGTruth adapter (github.com/ParticleMedia/RAGTruth).

Source format: ``response.jsonl`` (one row per generated response, with span annotations) joined to
``source_info.jsonl`` (one row per input) on ``source_id``. Six generators answered every input.

Decisions (configured in ``configs/datasets/ragtruth.yaml`` and reported, never silent):
- context = the ``prompt`` field verbatim: exactly what the generator saw and annotators judged.
- label = 1 if any *counted* span exists. By default every span counts, matching the official
  evaluation script.
- span offsets are verified against the response text; mismatches are repaired only when the span
  text occurs exactly once in the response, otherwise the span is dropped from ``spans`` (the
  response-level label is unaffected) and counted in the report.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from daimonion.data.registry import DatasetSpec
from daimonion.data.schema import Example, Span


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _counted(label: dict[str, Any], options: dict[str, Any]) -> bool:
    if label.get("implicit_true") and not options.get("count_implicit_true", True):
        return False
    return not (label.get("due_to_null") and not options.get("count_due_to_null", True))


def _resolve_span(response: str, label: dict[str, Any], stats: Counter[str]) -> Span | None:
    start, end, text = int(label["start"]), int(label["end"]), str(label["text"])
    label_type = str(label["label_type"])
    if 0 <= start < end <= len(response) and response[start:end] == text:
        stats["span_exact"] += 1
        return Span(start=start, end=end, label_type=label_type, text=text)
    if text and response.count(text) == 1:
        stats["span_repaired"] += 1
        found = response.index(text)
        return Span(start=found, end=found + len(text), label_type=label_type, text=text)
    stats["span_dropped"] += 1
    return None


def judge_fields(source: dict[str, Any]) -> tuple[str, str]:
    """(QUESTION, DOCUMENT) for question-and-document judges such as Lynx.

    QA uses the real question and passages (identical to HaluBench's RAGTruth format). Summary uses
    the instruction line and the article. Data2txt uses the instruction and the structured data. All
    parts are taken verbatim from the generation prompt; failure to split cleanly is an error.
    """
    prompt, info, task = str(source["prompt"]), source["source_info"], source["task_type"]
    if task == "QA":
        question, document = str(info["question"]), str(info["passages"])
        if question not in prompt or document not in prompt:
            raise ValueError(f"RAGTruth source {source['source_id']}: QA fields not in prompt")
        return question, document
    if task == "Summary":
        article = str(info)
        start = prompt.find(article)
        if start <= 0:
            raise ValueError(f"RAGTruth source {source['source_id']}: article not in prompt")
        return prompt[:start].strip(), article
    if task == "Data2txt":
        start, end = prompt.find("{"), prompt.rfind("}")
        if start <= 0 or end <= start:
            raise ValueError(f"RAGTruth source {source['source_id']}: structured data not found")
        return prompt[:start].strip(), prompt[start : end + 1]
    raise ValueError(f"Unknown RAGTruth task type {task!r}")


def build(spec: DatasetSpec, files: dict[str, Path]) -> tuple[list[Example], dict[str, Any]]:
    options = spec.options
    sources = {row["source_id"]: row for row in _read_jsonl(files["dataset/source_info.jsonl"])}
    responses = _read_jsonl(files["dataset/response.jsonl"])

    excluded_quality = set(options.get("exclude_quality", []))
    stats: Counter[str] = Counter()
    splits_per_source: dict[str, set[str]] = defaultdict(set)
    examples: list[Example] = []

    for row in responses:
        source = sources.get(row["source_id"])
        if source is None:
            raise ValueError(
                f"RAGTruth response {row['id']} references unknown source {row['source_id']}"
            )
        splits_per_source[row["source_id"]].add(row["split"])
        if row.get("quality") in excluded_quality:
            stats[f"excluded_quality:{row['quality']}"] += 1
            continue

        response = str(row["response"])
        all_labels = row.get("labels") or []
        counted = [lab for lab in all_labels if _counted(lab, options)]
        spans = tuple(
            s for lab in counted if (s := _resolve_span(response, lab, stats)) is not None
        )
        stats["implicit_true_spans"] += sum(bool(lab.get("implicit_true")) for lab in all_labels)
        stats["due_to_null_spans"] += sum(bool(lab.get("due_to_null")) for lab in all_labels)
        judge_question, judge_document = judge_fields(source)

        examples.append(
            Example(
                example_id=f"ragtruth:{row['id']}",
                dataset="ragtruth",
                subset=source["task_type"],
                split=row["split"],
                context=source["prompt"],
                question=None,
                answer=response,
                label=1 if counted else 0,
                spans=spans,
                generator=row["model"],
                group_key=f"ragtruth:{row['source_id']}",
                licence=spec.licence,
                meta={
                    "source_id": str(row["source_id"]),
                    "source": source.get("source"),
                    "quality": row.get("quality"),
                    "temperature": row.get("temperature"),
                    "n_spans_annotated": len(all_labels),
                    "n_spans_counted": len(counted),
                    "judge_question": judge_question,
                    "judge_document": judge_document,
                },
            )
        )

    straddling = sorted(sid for sid, splits in splits_per_source.items() if len(splits) > 1)
    report: dict[str, Any] = {
        "n_sources": len(sources),
        "n_responses": len(responses),
        "n_examples": len(examples),
        "label_counts": dict(Counter(e.label for e in examples)),
        "split_counts": dict(Counter(e.split for e in examples)),
        "task_counts": dict(Counter(e.subset for e in examples)),
        "generator_counts": dict(Counter(e.generator for e in examples)),
        "hallucination_rate_by_generator": {
            gen: round(sum(e.label for e in examples if e.generator == gen) / n, 4)
            for gen, n in Counter(e.generator for e in examples).items()
            if gen is not None
        },
        "sources_straddling_official_split": len(straddling),
        "span_stats": dict(stats),
        "options": options,
    }
    if straddling:
        report["warning"] = (
            f"{len(straddling)} sources have responses in both official splits; the official split "
            "is not grouped by source; grouped re-splitting is required to avoid leakage."
        )
    return examples, report
