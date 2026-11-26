from __future__ import annotations

from pathlib import Path

import pytest

from daimonion.data.schema import Question
from daimonion.generation.generate import GenerationConfig, generate_answers, stop_token_ids
from daimonion.generation.parity import generation_reread_parity
from daimonion.models.encoding import encode_self_prompt
from daimonion.models.prompts import SELF_ANSWER_V1

from .conftest import Tiny

pytestmark = pytest.mark.integration


def questions(n: int) -> list[Question]:
    return [
        Question(
            question_id=f"q:{i}",
            dataset="t",
            split="train",
            context=f"Fact number {i}: the value is {i * 7}.",
            question=f"What is the value of fact {i}?",
            gold_answers=(str(i * 7),),
            answerable=True,
            group_key=f"g{i}",
            licence="t",
        )
        for i in range(n)
    ]


def test_generation_is_resumable_and_excludes_stop_tokens(tiny: Tiny, tmp_path: Path) -> None:
    config = GenerationConfig(max_new_tokens=6, batch_size=3, chunk_size=4)
    first = generate_answers(tiny.loaded, SELF_ANSWER_V1, questions(5), tmp_path, config)
    assert sorted(first["question_id"]) == [f"q:{i}" for i in range(5)]
    stops = set(stop_token_ids(tiny.loaded))
    for answer_ids in first["answer_ids"]:
        assert len(answer_ids) <= 6
        assert not stops & set(answer_ids)
    again = generate_answers(tiny.loaded, SELF_ANSWER_V1, questions(7), tmp_path, config)
    assert len(again) == 7
    merged = again.set_index("question_id").loc[first["question_id"], "answer_ids"]
    assert [list(a) for a in merged] == [list(a) for a in first["answer_ids"]]


def test_gpu_cache_is_checked_after_every_batch(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(
        "daimonion.generation.generate.trim_gpu_cache", lambda: calls.append(1) or False
    )
    config = GenerationConfig(max_new_tokens=4, batch_size=2, chunk_size=4)
    generate_answers(tiny.loaded, SELF_ANSWER_V1, questions(5), tmp_path, config)
    assert len(calls) == 3  # chunks of 4 + 1 questions, batches of 2 -> 2 + 1 batches


def test_batched_left_padding_matches_single_generation(tiny: Tiny, tmp_path: Path) -> None:
    config_batch = GenerationConfig(max_new_tokens=5, batch_size=4, chunk_size=8)
    config_single = GenerationConfig(max_new_tokens=5, batch_size=1, chunk_size=8)
    batched = generate_answers(
        tiny.loaded, SELF_ANSWER_V1, questions(4), tmp_path / "b", config_batch
    )
    single = generate_answers(
        tiny.loaded, SELF_ANSWER_V1, questions(4), tmp_path / "s", config_single
    )
    a = batched.set_index("question_id")["answer_ids"].sort_index()
    b = single.set_index("question_id")["answer_ids"].sort_index()
    assert [list(x) for x in a] == [list(x) for x in b]


def test_reread_reproduces_generation_time_states(tiny: Tiny) -> None:
    (q,) = questions(1)
    prompt = encode_self_prompt(
        tiny.loaded.tokeniser, tiny.spec, SELF_ANSWER_V1, q.context, q.question
    )
    result = generation_reread_parity(tiny.loaded, prompt, max_new_tokens=6)
    assert result.n_compared == 6
    assert result.min_cosine > 0.9999
