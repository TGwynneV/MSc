from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from daimonion.data.schema import Question
from daimonion.generation.pipeline import NO_LABEL, label_generations

pytestmark = pytest.mark.unit


def question(i: int, split: str, answerable: bool) -> Question:
    return Question(
        question_id=f"q:{split}:{i}",
        dataset="t",
        split=split,  # type: ignore[arg-type]
        context=f"Fact {i}: the value is {i * 7}.",
        question=f"What is the value of fact {i}?",
        gold_answers=(str(i * 7),) if answerable else (),
        answerable=answerable,
        group_key=f"g{i % 5}",
        licence="t",
    )


def test_labels_and_a_handcheck_drawn_from_the_training_pool_only(isolated_paths: Path) -> None:
    questions = [question(i, s, i % 2 == 0) for s in ("train", "test") for i in range(20)]
    # Answer "7 * i" (correct when answerable; a fabrication when unanswerable).
    generations = pd.DataFrame(
        {
            "question_id": [q.question_id for q in questions],
            "prompt_ids": [[1, 2]] * len(questions),
            "answer_ids": [[3]] * len(questions),
            "text": [str(int(q.question_id.split(":")[-1]) * 7) for q in questions],
            "stopped": [True] * len(questions),
        }
    )
    out = label_generations(questions, generations, "m", "w8", "t", handcheck_n=10)

    labelled = pd.read_parquet(out).set_index("example_id")
    assert labelled.loc["q:train:2", "label"] == 0  # answerable, correct
    assert labelled.loc["q:train:3", "label"] == 1  # unanswerable, answered anyway
    assert (labelled["label"] != NO_LABEL).all()

    sheet = pd.read_csv(
        out.with_suffix(".handcheck.csv"), encoding="utf-8-sig", keep_default_na=False, dtype=str
    )
    assert len(sheet) > 0
    assert all(i.startswith("q:train:") for i in sheet["example_id"])
    by_id = {q.question_id: q.context for q in questions}
    assert all(row.context == by_id[row.example_id] for row in sheet.itertuples())  # in full
    assert {"human_verdict", "notes"} <= set(sheet.columns)

    # Once the researcher has entered verdicts, relabelling must not overwrite the sheet.
    sheet.loc[0, "human_verdict"] = "correct"
    sheet.to_csv(out.with_suffix(".handcheck.csv"), index=False, encoding="utf-8-sig")
    with pytest.raises(ValueError, match="already holds hand-check verdicts"):
        label_generations(questions, generations, "m", "w8", "t", handcheck_n=10)
