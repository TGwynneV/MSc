"""Prepare a dataset end to end: download (pinned, verified) -> adapt -> validate -> parquet.

Outputs under ``data/processed``:
  ``<key>.parquet``            reader-mode examples (if the dataset has an example adapter)
  ``<key>.questions.parquet``  self-mode questions  (if the dataset has a question adapter)
  ``<key>.report.json``        counts and decisions for the dissertation's data chapter
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from daimonion.config import get_paths
from daimonion.data.adapters import ADAPTERS, QUESTION_ADAPTERS
from daimonion.data.download import fetch
from daimonion.data.registry import get_dataset
from daimonion.data.schema import (
    SCHEMA_VERSION,
    Example,
    Question,
    from_frame,
    questions_from_frame,
    questions_to_frame,
    to_frame,
)
from daimonion.logsetup import get_logger

log = get_logger(__name__)


def processed_path(key: str) -> Path:
    return get_paths().processed / f"{key}.parquet"


def questions_path(key: str) -> Path:
    return get_paths().processed / f"{key}.questions.parquet"


def report_path(key: str) -> Path:
    return get_paths().processed / f"{key}.report.json"


def validate_examples(examples: list[Example]) -> None:
    ids = Counter(e.example_id for e in examples)
    duplicates = [i for i, n in ids.items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate example ids, e.g. {duplicates[:5]}")
    if not examples:
        raise ValueError("Adapter produced no examples")
    labels = {e.label for e in examples}
    if labels != {0, 1}:
        raise ValueError(f"Expected both labels 0 and 1, found {sorted(labels)}")


def validate_questions(questions: list[Question]) -> None:
    ids = Counter(q.question_id for q in questions)
    duplicates = [i for i, n in ids.items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate question ids, e.g. {duplicates[:5]}")
    if not questions:
        raise ValueError("Adapter produced no questions")


def _write(frame: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    frame.to_parquet(partial, index=False)
    partial.replace(out)


def prepare(key: str, force: bool = False) -> Path:
    if key not in ADAPTERS and key not in QUESTION_ADAPTERS:
        raise KeyError(f"No adapter for dataset {key!r}")
    report_file = report_path(key)
    if report_file.exists() and not force:
        log.info("%s already prepared (%s)", key, report_file)
        return report_file
    spec = get_dataset(key)
    files = fetch(spec)
    report: dict[str, Any] = {
        "dataset": key,
        "schema_version": SCHEMA_VERSION,
        "revision": spec.source.revision,
        "licence": spec.licence,
    }
    if key in ADAPTERS:
        examples, example_report = ADAPTERS[key](spec, files)
        validate_examples(examples)
        _write(to_frame(examples), processed_path(key))
        report["examples"] = example_report
        log.info("Prepared %s: %d examples", key, len(examples))
    if key in QUESTION_ADAPTERS:
        questions, question_report = QUESTION_ADAPTERS[key](spec, files)
        validate_questions(questions)
        _write(questions_to_frame(questions), questions_path(key))
        report["questions"] = question_report
        log.info("Prepared %s: %d self-mode questions", key, len(questions))
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_file


def load_examples(key: str) -> list[Example]:
    path = processed_path(key)
    if not path.exists():
        raise FileNotFoundError(f"{key} examples not prepared; run `daimonion data prepare {key}`")
    return from_frame(pd.read_parquet(path))


def load_questions(key: str) -> list[Question]:
    path = questions_path(key)
    if not path.exists():
        raise FileNotFoundError(f"{key} questions not prepared; run `daimonion data prepare {key}`")
    return questions_from_frame(pd.read_parquet(path))
