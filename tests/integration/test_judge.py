from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from daimonion.generation.judge import VERDICTS, judge_answers, verdict_token_ids

from .conftest import Tiny

pytestmark = pytest.mark.integration


def items(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "example_id": [f"q{i}" for i in range(n)],
            "question": [f"How many towers are there in district {i}?" for i in range(n)],
            "gold_answers": [json.dumps(["three", "3 towers"])] * n,
            "answer": ["3", "No.", "It is not specified."][: min(n, 3)] + ["five"] * max(0, n - 3),
        }
    )


def test_verdict_tokens_are_distinct_for_real_tokenisers(tiny: Tiny) -> None:
    ids = verdict_token_ids(tiny.loaded)
    assert set(ids) == set(VERDICTS)
    assert all(ids.values())


def test_every_answer_gets_one_verdict_with_normalised_probabilities(tiny: Tiny) -> None:
    out = judge_answers(tiny.loaded, items(5))
    assert out["example_id"].tolist() == [f"q{i}" for i in range(5)]
    assert set(out["verdict"]) <= set(VERDICTS)
    totals = out[["p_yes", "p_no", "p_declined"]].sum(axis=1).to_numpy()
    np.testing.assert_allclose(totals, 1.0, atol=1e-6)


def test_verdicts_do_not_depend_on_batching(tiny: Tiny) -> None:
    together = judge_answers(tiny.loaded, items(5), token_budget=100_000)
    one_by_one = pd.concat(
        [judge_answers(tiny.loaded, items(5).iloc[[i]]) for i in range(5)], ignore_index=True
    )
    assert together["verdict"].tolist() == one_by_one["verdict"].tolist()
    np.testing.assert_allclose(
        together[["p_yes", "p_no", "p_declined"]].to_numpy(),
        one_by_one[["p_yes", "p_no", "p_declined"]].to_numpy(),
        atol=1e-4,
    )
