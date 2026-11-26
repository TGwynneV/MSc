"""8-bit weight-only quantisation (precision ``w8``).

Scheme: each linear layer's weight matrix is stored as int8 with one symmetric scale per output
channel (scale = max|w_row| / 127) — the standard int8 weight-only scheme (as in torchao's
``int8_weight_only`` and gpt-fast). Activations are never quantised. At run time each weight is
dequantised to bf16 and multiplied with the standard bf16 GEMM, which on the RTX 5080 was far faster
than PyTorch's fused ``aten._weight_int8pack_mm`` for batched work (Llama-3.1-8B greedy generation,
batch 32: 332 vs 41 tokens/s).

Why not bitsandbytes LLM.int8 for this study: LLM.int8 also quantises activations and decides which
feature columns are "outliers" across all tokens in the current forward pass, so an example's
hidden states depend on its batch-mates and on whether a sequence is processed in one pass or
token by token. Measured on Llama-3.1-8B (min cosine): batched vs single 0.973 (w8: 0.9994);
generation vs re-read 0.966 (w8: 0.9988); w8 vs a bf16 reference: 0.9974.

Only decoder-layer linears are quantised; embeddings, final norm and lm_head stay in bf16.
"""

from __future__ import annotations

import torch
from torch import nn


class Int8WeightOnlyLinear(nn.Module):
    weight_int8: torch.Tensor
    scale: torch.Tensor

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        weight = linear.weight.detach().float()
        scale = weight.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        quantised = torch.round(weight / scale[:, None]).clamp(-127, 127).to(torch.int8)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.register_buffer("weight_int8", quantised.contiguous())
        self.register_buffer("scale", scale.to(torch.bfloat16))
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone())

    def dequantised(self) -> torch.Tensor:
        return self.weight_int8.to(torch.bfloat16) * self.scale[:, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(torch.bfloat16)
        return torch.nn.functional.linear(x.to(torch.bfloat16), self.dequantised(), bias)


def quantise_decoder_linears(model: nn.Module, device: torch.device | str) -> int:
    """Quantise every nn.Linear in the decoder layers, moving layers to ``device`` one at a time.

    Processing one layer at a time keeps peak GPU memory at (int8 weights so far + one bf16 layer).
    Returns the number of linears replaced.
    """
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise TypeError("Cannot locate decoder layers to quantise")
    replaced = 0
    for layer in layers:
        layer.to(device)
        for name, module in list(layer.named_modules()):
            if isinstance(module, nn.Linear):
                parent_name, _, child = name.rpartition(".")
                parent = layer.get_submodule(parent_name) if parent_name else layer
                setattr(parent, child, Int8WeightOnlyLinear(module))
                replaced += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return replaced
