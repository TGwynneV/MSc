"""SQuAD 2.0 adapter (HF rajpurkar/squad_v2), self-mode questions only.

About a third of SQuAD 2.0 questions are deliberately unanswerable from their paragraph; a model
that answers one anyway has fabricated an answer — a natural, un-staged faithfulness failure.

The official validation split becomes our sealed test split. The training split is large (~130k),
so a reproducible subsample of whole Wikipedia articles is drawn in a stable hashed order until
``options.train_sample`` questions are reached. It is not stratified: the answerable/unanswerable
ratio is whatever those articles contain, and is reported.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, cast

import pandas as pd

from daimonion.data.registry import DatasetSpec
from daimonion.data.schema import Question, Split

_TRAIN = "squad_v2/train-00000-of-00001.parquet"
_VALIDATION = "squad_v2/validation-00000-of-00001.parquet"


def _stable_rank(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _subsample_titles(frame: pd.DataFrame, target: int) -> pd.DataFrame:
    """Whole articles, in a stable hashed order, until ``target`` questions are reached."""
    sizes = frame.groupby("title").size()
    chosen, total = [], 0
    for title in sorted(sizes.index, key=_stable_rank):
        if total >= target:
            break
        chosen.append(title)
        total += int(sizes[title])
    return frame[frame["title"].isin(set(chosen))]


def _to_questions(frame: pd.DataFrame, split: Split, spec: DatasetSpec) -> list[Question]:
    questions = []
    for row in frame.itertuples(index=False):
        answers = cast(dict[str, Any], row.answers)
        texts = [str(t).strip() for t in answers["text"]]
        gold = tuple(dict.fromkeys(t for t in texts if t))
        questions.append(
            Question(
                question_id=f"squad_v2:{row.id}",
                dataset="squad_v2",
                split=split,
                context=str(row.context),
                question=str(row.question).strip(),
                gold_answers=gold,
                answerable=bool(gold),
                group_key=f"squad_v2:{row.title}",
                licence=spec.licence,
                meta={"title": str(row.title)},
            )
        )
    return questions


def build_questions(
    spec: DatasetSpec, files: dict[str, Path]
) -> tuple[list[Question], dict[str, Any]]:
    train = pd.read_parquet(files[_TRAIN])
    validation = pd.read_parquet(files[_VALIDATION])
    target = int(spec.options.get("train_sample", 20000))
    train = _subsample_titles(train, target)
    questions = _to_questions(train, "train", spec) + _to_questions(validation, "test", spec)
    questions = [q for q in questions if q.question]
    report: dict[str, Any] = {
        "n_questions": len(questions),
        "split_counts": dict(Counter(q.split for q in questions)),
        "answerable_counts": {
            split: dict(Counter(q.answerable for q in questions if q.split == split))
            for split in ("train", "test")
        },
        "train_sample_target": target,
    }
    return questions, report
