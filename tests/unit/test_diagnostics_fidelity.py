"""The w8 fidelity check is judged at the positions the probes read."""

from __future__ import annotations

import pytest
import torch

from daimonion.diagnostics import position_cosines
from daimonion.models.positions import ResolvedPositions

pytestmark = pytest.mark.unit


def test_position_cosines_ignore_tokens_the_probes_do_not_read() -> None:
    generator = torch.Generator().manual_seed(0)
    reference = torch.randn(10, 8, generator=generator)
    other = reference.clone()
    other[1] = -other[1]  # a template token far from the probe positions disagrees completely
    positions = ResolvedPositions(pre_answer=5, answer_last=7, final=9, mean_start=6, mean_end=8)
    cosines = position_cosines(reference, other, positions)
    assert set(cosines) == {"pre_answer", "answer_last", "final", "answer_mean"}
    assert all(value == pytest.approx(1.0) for value in cosines.values())


def test_answer_mean_compares_the_mean_over_answer_tokens() -> None:
    reference = torch.zeros(6, 2)
    reference[3:5] = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    other = reference.clone()
    other[4] = torch.tensor([0.0, -1.0])  # the answer mean flips from (0.5, 0.5) to (0.5, -0.5)
    positions = ResolvedPositions(pre_answer=2, answer_last=4, final=5, mean_start=3, mean_end=5)
    cosines = position_cosines(reference, other, positions)
    assert cosines["answer_mean"] == pytest.approx(0.0, abs=1e-6)
    assert cosines["answer_last"] == pytest.approx(-1.0)
