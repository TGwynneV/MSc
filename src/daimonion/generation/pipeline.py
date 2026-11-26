"""Self-mode pipeline: questions -> generated answers -> graded labels -> extraction items.

Artefacts (all under ``data/``):
  generations/<model>-<precision>/<dataset>/   resumable generation chunks + manifest
  self/<model>-<precision>/<dataset>.parquet   graded answers (one row per question)
  self/<model>-<precision>/<dataset>.labels.json  outcome counts
  self/<model>-<precision>/<dataset>.handcheck.csv  stratified sample for manual label audit
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from daimonion.config import get_paths
from daimonion.data.schema import Question, content_hash
from daimonion.extraction.extract import ExtractionItem
from daimonion.generation.grade import grade
from daimonion.models.encoding import EncodedInput

NO_LABEL = -1


def run_dir(model_key: str, precision: str) -> str:
    return f"{model_key}-{precision}"


def generations_dir(model_key: str, precision: str, dataset: str) -> Path:
    return get_paths().data / "generations" / run_dir(model_key, precision) / dataset


def labelled_path(model_key: str, precision: str, dataset: str) -> Path:
    return get_paths().data / "self" / run_dir(model_key, precision) / f"{dataset}.parquet"


def answers_dataset_key(dataset: str, model_key: str) -> str:
    """Key of the reader-mode dataset built from a generator's self-mode answers (H5)."""
    return f"{dataset}-answers-{model_key}"


def reader_examples_from_answers(labelled: pd.DataFrame, key: str) -> pd.DataFrame:
    """Labelled self-mode answers as reader-mode examples (processed-dataset schema).

    Example ids, splits, groups and labels are kept, so a reader probe or a judge scores exactly
    the items the self-probe was scored on. Unlabelled answers (NO_LABEL) are dropped.
    """
    rows = labelled[labelled["label"] != NO_LABEL]
    return pd.DataFrame(
        {
            "example_id": rows["example_id"].to_numpy(),
            "dataset": key,
            "subset": None,
            "split": rows["split"].to_numpy(),
            "context": rows["context"].to_numpy(),
            "question": rows["question"].to_numpy(),
            "answer": rows["answer"].to_numpy(),
            "label": rows["label"].to_numpy(dtype=np.int64),
            "generator": rows["generator"].to_numpy(),
            "group_key": rows["group_key"].to_numpy(),
            "licence": rows["licence"].to_numpy(),
            "spans": "[]",
            "meta": "{}",
            "input_key": rows["input_key"].to_numpy(),
            "dedup_key": rows["dedup_key"].to_numpy(),
            "answerable": rows["answerable"].to_numpy(dtype=bool),
        }
    )


def repaired_path(model_key: str, precision: str, dataset: str) -> Path:
    """Exploratory judge-repaired labels (H4 pre-registration, 2026-10-12), beside the primary."""
    return labelled_path(model_key, precision, dataset).with_suffix(".repaired.parquet")


# Outcomes that absorb a quota shortfall: the two whose labels every test uses.
REFILL_OUTCOMES = ("correct", "hallucinated")


def label_generations(
    questions: list[Question],
    generations: pd.DataFrame,
    model_key: str,
    precision: str,
    dataset: str,
    f1_correct: float = 0.5,
    f1_wrong: float = 0.2,
    handcheck_n: int = 200,
    seed: int = 0,
    handcheck_quotas: dict[str, int] | None = None,
) -> Path:
    """Grade every generated answer and write the labelled table used by extraction and probes.

    ``handcheck_quotas`` (outcome -> count) replaces the equal split of ``handcheck_n``.
    """
    by_id = {q.question_id: q for q in questions}
    records: list[dict[str, Any]] = []
    for row in generations.itertuples(index=False):
        question = by_id[str(row.question_id)]
        text = str(row.text)
        n_answer_tokens = len(cast(Sequence[int], row.answer_ids))
        empty = n_answer_tokens == 0 or not text
        result = None if empty else grade(text, question, f1_correct, f1_wrong)
        outcome = "empty" if result is None else result.outcome
        label = NO_LABEL if result is None or result.label is None else result.label
        records.append(
            {
                "example_id": question.question_id,
                "dataset": dataset,
                "split": question.split,
                "context": question.context,
                "question": question.question,
                "answer": text,
                "gold_answers": json.dumps(list(question.gold_answers), ensure_ascii=False),
                "answerable": question.answerable,
                "label": label,
                "outcome": outcome,
                "best_f1": None if result is None else result.best_f1,
                "stopped": bool(row.stopped),
                "n_answer_tokens": n_answer_tokens,
                "generator": model_key,
                "group_key": question.group_key,
                "input_key": question.input_key,
                "dedup_key": content_hash(question.context, question.question, text),
                "licence": question.licence,
            }
        )
    frame = pd.DataFrame.from_records(records)
    out = labelled_path(model_key, precision, dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)

    counts = {
        split: dict(Counter(zip(part["answerable"], part["outcome"], strict=True)))
        for split, part in frame.groupby("split")
    }
    summary = {
        "n": len(frame),
        "outcomes": dict(Counter(frame["outcome"])),
        "by_split_answerable_outcome": {
            s: {f"{a}/{o}": n for (a, o), n in c.items()} for s, c in counts.items()
        },
        "labelled_prevalence": float((frame.loc[frame.label != NO_LABEL, "label"]).mean()),
        "not_stopped": int((~frame["stopped"]).sum()),
        "thresholds": {"f1_correct": f1_correct, "f1_wrong": f1_wrong},
    }
    out.with_suffix(".labels.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_handcheck(frame, out.with_suffix(".handcheck.csv"), handcheck_n, seed, handcheck_quotas)
    return out


def handcheck_allocation(
    available: dict[str, int], quotas: dict[str, int], refill: tuple[str, ...] = REFILL_OUTCOMES
) -> dict[str, int]:
    """How many answers to draw per outcome under fixed quotas.

    An outcome with fewer answers than its quota gives all it has; the shortfall goes, one at a time
    in turn, to the ``refill`` outcomes that still have answers to spare (pre-registered in
    configs/preregistration/h3c_self_mode_transfer_halueval.yaml).
    """
    take = {o: min(q, available.get(o, 0)) for o, q in quotas.items()}
    shortfall = sum(quotas.values()) - sum(take.values())
    while shortfall > 0:
        spare = [o for o in refill if available.get(o, 0) > take.get(o, 0)]
        if not spare:
            break
        for outcome in spare:
            if shortfall == 0:
                break
            take[outcome] = take.get(outcome, 0) + 1
            shortfall -= 1
    return {o: n for o, n in take.items() if n > 0}


def _write_handcheck(
    frame: pd.DataFrame,
    path: Path,
    n: int,
    seed: int,
    quotas: dict[str, int] | None = None,
) -> None:
    """A stratified sample (by outcome) for the researcher to verify labels by hand.

    Drawn from the training pool only, so the researcher never sees sealed-test answers before the
    test (pre-registered in configs/preregistration/h4_self_mode.yaml).
    """
    if path.exists():
        existing = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        if "human_verdict" in existing and (existing["human_verdict"].str.strip() != "").any():
            raise ValueError(f"{path} already holds hand-check verdicts; refusing to overwrite it")
    frame = frame[frame["split"].isin(["train", "none"])]
    if frame.empty:
        raise ValueError("No training-pool answers to sample for the hand check")
    rng = np.random.default_rng(seed)
    parts = []
    outcomes = sorted(frame["outcome"].unique())
    if quotas is None:
        per = max(1, n // max(1, len(outcomes)))
        sizes = {o: min(per, int((frame["outcome"] == o).sum())) for o in outcomes}
    else:
        available = {o: int((frame["outcome"] == o).sum()) for o in outcomes}
        sizes = handcheck_allocation(available, quotas)
    for outcome in outcomes:
        if outcome not in sizes:
            continue
        subset = frame[frame["outcome"] == outcome]
        parts.append(subset.iloc[rng.choice(len(subset), size=sizes[outcome], replace=False)])
    sample = pd.concat(parts).sample(frac=1.0, random_state=seed)
    sample = sample.assign(human_verdict="", notes="")[
        [
            "example_id",
            "question",
            "context",
            "gold_answers",
            "answer",
            "outcome",
            "human_verdict",
            "notes",
        ]
    ]
    sample.to_csv(path, index=False, encoding="utf-8-sig")


def self_items(generations: pd.DataFrame) -> list[ExtractionItem]:
    """Extraction inputs built from the exact prompt and answer token ids (never re-tokenised)."""
    items = []
    for question_id, prompt_col, answer_col in zip(
        generations["question_id"],
        generations["prompt_ids"],
        generations["answer_ids"],
        strict=True,
    ):
        answer_ids = tuple(int(t) for t in cast(Sequence[int], answer_col))
        if not answer_ids:
            continue
        prompt_ids = tuple(int(t) for t in cast(Sequence[int], prompt_col))
        prompt = EncodedInput(prompt_ids, answer_start=len(prompt_ids), answer_end=len(prompt_ids))
        items.append(ExtractionItem(str(question_id), prompt.with_generated(answer_ids)))
    return items
