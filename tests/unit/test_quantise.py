from __future__ import annotations

import pytest
import torch
from torch import nn

from daimonion.models.quantise import Int8WeightOnlyLinear, quantise_decoder_linears

pytestmark = pytest.mark.unit


def test_quantisation_error_is_bounded_per_channel() -> None:
    torch.manual_seed(0)
    linear = nn.Linear(256, 64, bias=True)
    q = Int8WeightOnlyLinear(linear)
    assert q.weight_int8.dtype == torch.int8
    error = (q.dequantised().float() - linear.weight).abs()
    # Worst case per weight: int8 rounding <= 0.5 step, plus bf16 rounding (unit roundoff 2^-8) of
    # the stored scale (<= 127 * 2^-8 = 0.5 step) and of the dequantised value (<= 0.5 step).
    step = linear.weight.abs().amax(dim=1, keepdim=True) / 127
    ratio = (error / step).detach()
    assert float(ratio.max()) <= 1.5
    assert float(ratio.mean()) < 0.35  # typical error is far below the worst case


def test_forward_matches_dequantised_reference() -> None:
    torch.manual_seed(1)
    linear = nn.Linear(128, 32, bias=True)
    q = Int8WeightOnlyLinear(linear)
    x = torch.randn(3, 5, 128)
    expected = x.to(torch.bfloat16) @ q.dequantised().T + linear.bias.to(torch.bfloat16)
    out = q(x)
    assert out.shape == (3, 5, 32)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, expected)
    reference = linear(x)
    rel = (out.float() - reference).norm() / reference.norm()
    assert rel < 2e-2


def test_rows_are_computed_independently() -> None:
    """Weight-only quantisation: a row's output never depends on the other rows in the batch."""
    torch.manual_seed(2)
    q = Int8WeightOnlyLinear(nn.Linear(64, 16, bias=False))
    batch = torch.randn(8, 64)
    together = q(batch)
    alone = torch.stack([q(row.unsqueeze(0))[0] for row in batch])
    torch.testing.assert_close(together, alone, rtol=0, atol=0)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Linear(16, 16)
        self.mlp = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Block(), _Block()])
        self.lm_head = nn.Linear(16, 10)


def test_only_decoder_linears_are_replaced() -> None:
    model = _Model()
    assert quantise_decoder_linears(model, "cpu") == 6
    assert isinstance(model.model.layers[0].mlp[0], Int8WeightOnlyLinear)
    assert isinstance(model.lm_head, nn.Linear)
    assert not isinstance(model.lm_head, Int8WeightOnlyLinear)
