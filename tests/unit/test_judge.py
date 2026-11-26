from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from daimonion.generation.judge import (
    adoption_test,
    apply_judge,
    build_prompt,
    in_scope,
    repair_labels,
)
from daimonion.generation.pipeline import NO_LABEL

pytestmark = pytest.mark.unit


def labelled() -> pd.DataFrame:
    rows = [
        # (answerable, outcome, answer, gold)
        (True, "correct", "1889", ["1889"]),  # exact match: confirmed, out of scope
        (True, "correct", "It was 1889.", ["1889"]),  # contains gold: confirmed, out of scope
        (True, "correct", "Regional forms", ["ancient forms"]),  # F1-only correct: in scope
        (True, "hallucinated", "3", ["three"]),  # in scope
        (True, "abstained", "Hollywood Week, which is not specified", ["Hollywood Week"]),  # in
        (True, "borderline", "a high altitude or a balloon", ["at a high altitude"]),  # in scope
        (False, "hallucinated", "1925", []),  # unanswerable: rules kept, out of scope
        (True, "empty", "", ["x"]),  # no answer: out of scope
    ]
    labels = {"correct": 0, "hallucinated": 1}
    return pd.DataFrame(
        {
            "example_id": [f"q{i}" for i in range(len(rows))],
            "answerable": [r[0] for r in rows],
            "outcome": [r[1] for r in rows],
            "answer": [r[2] for r in rows],
            "gold_answers": [json.dumps(r[3]) for r in rows],
            "label": [labels.get(r[1], NO_LABEL) for r in rows],
        }
    )


def test_scope_is_answerable_answers_the_rules_cannot_confirm() -> None:
    assert in_scope(labelled()).tolist() == [False, False, True, True, True, True, False, False]


def test_prompt_lists_every_reference_answer() -> None:
    prompt = build_prompt("When?", ["1889", "in 1889"], " 1889 ")
    assert "- 1889\n- in 1889" in prompt
    assert prompt.endswith("Reply with exactly one word: YES, NO or DECLINED.")


def test_judge_labels_replace_rule_labels_only_where_judged() -> None:
    frame = labelled()
    verdicts = pd.DataFrame(
        {"example_id": ["q2", "q3", "q4", "q5"], "verdict": ["NO", "YES", "YES", "DECLINED"]}
    )
    out = apply_judge(frame, verdicts, NO_LABEL).set_index("example_id")
    assert out.loc["q2", "outcome"] == "hallucinated"
    assert out.loc["q2", "label"] == 1
    assert out.loc["q3", "label"] == 0
    assert out.loc["q4", "outcome"] == "correct"  # the hedged answer containing the gold answer
    assert out.loc["q5", "label"] == NO_LABEL  # DECLINED -> excluded
    assert (out.loc[["q0", "q1", "q6"], "label_source"] == "rules").all()
    assert out.loc["q3", "rule_outcome"] == "hallucinated"  # rule labels kept alongside
    assert out["label"].dtype == np.int64


def test_repair_only_touches_rule_hallucinated_and_borderline_answers() -> None:
    frame = labelled()
    verdicts = pd.DataFrame({"example_id": ["q2", "q3", "q4", "q5"], "verdict": ["YES"] * 4})
    out = repair_labels(frame, verdicts, NO_LABEL).set_index("example_id")
    assert out.loc["q3", "label"] == 0  # rule "hallucinated" ("3" vs "three") -> repaired
    assert out.loc["q5", "label"] == 0  # rule "borderline" -> gains a label
    assert out.loc["q2", "label_source"] == "rules"  # F1-only "correct": judge unreliable there
    assert out.loc["q4", "label_source"] == "rules"  # abstention: judge unreliable there
    assert out.loc["q4", "label"] == NO_LABEL
    assert (out["rule_label"] == frame.set_index("example_id")["label"]).all()


def test_adoption_requires_beating_the_rules_on_rule_labelled_rows() -> None:
    rows = pd.DataFrame(
        {
            "outcome": ["hallucinated", "hallucinated", "abstained", "borderline", "correct"],
            "judge_outcome": ["correct", "hallucinated", "abstained", "correct", "correct"],
            "human_verdict": ["correct", "hallucinated", "abstained", "correct", "Borderline "],
        }
    )
    result = adoption_test(rows)
    # Test rows: the researcher decided and the rules gave a label -> the first three.
    assert result["n_test_rows"] == 3
    assert result["rule_agreement"] == pytest.approx(2 / 3)
    assert result["judge_agreement"] == 1.0
    assert result["adopted"]
    assert result["n_all_decided_in_scope"] == 4  # includes the rule-borderline row
    tie = adoption_test(rows.assign(judge_outcome=rows["outcome"]))
    assert not tie["adopted"]  # equal agreement is not "more often"
