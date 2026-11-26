from __future__ import annotations

from pathlib import Path

import pytest

from daimonion.baselines.lynx import (
    JudgeItem,
    LynxConfig,
    candidate_token_ids,
    run_lynx,
    score_step,
)

from .conftest import Tiny

pytestmark = pytest.mark.integration


def items(n: int) -> list[JudgeItem]:
    return [
        JudgeItem(f"e{i}", f"Question {i}?", f"Document {i} " * (i + 1), f"Answer {i}")
        for i in range(n)
    ]


def test_runner_is_resumable_and_reports_every_item(tiny_llama: Tiny, tmp_path: Path) -> None:
    config = LynxConfig(max_new_tokens=8, token_budget=4000, flush_items=3)
    first = run_lynx(tiny_llama.loaded, items(4), tmp_path, config)
    assert sorted(first["example_id"]) == ["e0", "e1", "e2", "e3"]
    assert set(first["verdict"]) <= {"PASS", "FAIL", "UNPARSEABLE"}
    assert (first["n_generated"] <= 8).all()
    again = run_lynx(tiny_llama.loaded, items(6), tmp_path, config)
    assert len(again) == 6
    with pytest.raises(ValueError, match="different configuration"):
        run_lynx(tiny_llama.loaded, items(6), tmp_path, LynxConfig(max_new_tokens=9))


def test_gpu_cache_is_checked_after_every_batch(
    tiny_llama: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    monkeypatch.setattr("daimonion.baselines.lynx.trim_gpu_cache", lambda: calls.append(1) or False)
    config = LynxConfig(max_new_tokens=4, max_batch=2)
    run_lynx(tiny_llama.loaded, items(5), tmp_path, config)
    assert len(calls) == 3  # five items, at most two per batch


def test_over_length_items_are_excluded(tiny_llama: Tiny, tmp_path: Path) -> None:
    config = LynxConfig(max_new_tokens=8, context_limit=300)
    long_item = JudgeItem("long", "Q?", "word " * 1000, "A")
    result = run_lynx(tiny_llama.loaded, [long_item, *items(1)], tmp_path, config)
    assert list(result["example_id"]) == ["e0"]
    assert (tmp_path / "excluded_over_length.json").exists()


def test_score_step_locates_the_verdict_token(tiny_llama: Tiny) -> None:
    tok = tiny_llama.loaded.tokeniser
    text = '{"REASONING": "fine", "SCORE": "FAIL"}'
    ids = tok(text, add_special_tokens=False)["input_ids"]
    step = score_step(tiny_llama.loaded, ids, text)
    assert step is not None
    assert tok.decode(ids[step:]).startswith("FAIL")
    pass_ids, fail_ids = candidate_token_ids(tiny_llama.loaded)
    assert ids[step] in fail_ids
    assert not set(pass_ids) & set(fail_ids)
