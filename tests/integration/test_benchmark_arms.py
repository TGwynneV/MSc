"""H2 arms on a tiny model (CPU): the endogenous hook scores exactly what re-reading would, and
stopping the exogenous pass early does not change the probe's input."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from daimonion.evaluation.benchmark import (
    EndogenousArm,
    ExogenousArm,
    LynxArm,
    _probe_scores,
    generate_with_probe,
)
from daimonion.generation.generate import GenerationConfig, generate_batch
from daimonion.models.capture import HiddenStateCapture, build_position_tensors
from daimonion.models.encoding import encode_self_prompt
from daimonion.models.prompts import SELF_ANSWER_V1
from daimonion.probes.linear import ProbeState

from .conftest import Tiny

pytestmark = pytest.mark.integration


def fake_probe(dim: int, position: str, layer: str, seed: int = 0) -> Any:
    rng = np.random.default_rng(seed)
    state = ProbeState(
        mean=rng.normal(size=dim) * 0.1, scale=np.abs(rng.normal(size=dim)) + 0.5,
        weight=rng.normal(size=dim), bias=0.1, C=0.01, converged=True, iterations=1,
    )  # fmt: skip
    candidate = SimpleNamespace(position=position, layer=layer, C=0.01)
    return SimpleNamespace(state=state, candidate=candidate)


def contexts(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "example_id": [f"q{i}" for i in range(n)],
            "context": [f"Fact number {i}: the value is {i * 7}." for i in range(n)],
            "question": [f"What is the value of fact {i}?" for i in range(n)],
            "answer": [f"The value is {i * 7}." for i in range(n)],
        }
    )


def test_hook_scores_equal_reread_scores_and_answers_equal_plain_generation(
    tiny_llama: Tiny,
) -> None:
    loaded = tiny_llama.loaded
    layer = loaded.spec.num_layers - 1
    probe = fake_probe(loaded.spec.hidden_size, "answer_mean", f"L{layer + 1:02d}")
    frame = contexts(3)
    prompts = [
        encode_self_prompt(loaded.tokeniser, loaded.spec, SELF_ANSWER_V1, c, q)
        for c, q in zip(frame["context"], frame["question"], strict=True)
    ]
    max_new = 6
    probed = generate_with_probe(loaded, prompts, max_new, layer, probe)
    plain = generate_batch(loaded, prompts, GenerationConfig(max_new_tokens=max_new, batch_size=3))
    assert [p[:2] for p in probed] == plain  # probing does not change what is generated

    for prompt, (answer, _, score) in zip(prompts, probed, strict=True):
        if not answer:
            assert np.isnan(score)
            continue
        answered = prompt.with_generated(answer)
        ids = torch.tensor([answered.input_ids])
        with HiddenStateCapture(loaded.model, [layer]) as capture, torch.inference_mode():
            index, weights = build_position_tensors(
                [[answered.n_tokens - 1]], [(answered.answer_start, answered.answer_end)],
                ids.shape[1], ids.device,
            )  # fmt: skip
            capture.set_batch(index, weights)
            loaded.model.model(input_ids=ids)
        reread = _probe_scores(probe, capture.result[0, :, 1])[0]
        assert score == pytest.approx(reread, abs=1e-4)


def test_endogenous_arm_records_no_text(tiny_llama: Tiny) -> None:
    loaded = tiny_llama.loaded
    probe = fake_probe(loaded.spec.hidden_size, "answer_mean", "L01")
    out = EndogenousArm(loaded, probe, probed=True, max_new_tokens=4).run(contexts(4), 2)
    assert len(out) == 4
    assert set(out[0]) == {"n_generated", "stopped", "score"}


def test_truncated_pass_gives_the_probe_the_same_input(tiny_llama: Tiny) -> None:
    loaded = tiny_llama.loaded
    probe = fake_probe(loaded.spec.hidden_size, "final", "L01")
    frame = contexts(5)
    full = ExogenousArm(loaded, probe, truncate=False).run(frame, 2)
    cut = ExogenousArm(loaded, probe, truncate=True).run(frame, 2)
    single = ExogenousArm(loaded, probe, truncate=False).run(frame, 1)
    assert full == pytest.approx(cut, abs=1e-6)
    assert full == pytest.approx(single, abs=1e-4)  # batching does not change the score


def test_lynx_arm_keeps_no_judge_text(tiny_llama: Tiny) -> None:
    loaded = tiny_llama.loaded
    arm = LynxArm(loaded)
    arm.base = type(arm.base)(max_new_tokens=8)
    out = arm.run(contexts(3), 2)
    assert len(out) == 3
    assert all("raw_output" not in r and "verdict" in r for r in out)
