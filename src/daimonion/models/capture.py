"""Capture hidden states at selected token positions from every decoder layer, via forward hooks.

Hooks read each decoder layer's *output* — the pre-norm residual stream. (In Hugging Face outputs
the last ``hidden_states`` entry is replaced by the post-final-norm state; we avoid that
inconsistency by hooking every layer ourselves.) Layer ``i`` (0-based) is stored as
``L{i+1:02d}``, matching ``hidden_states[i + 1]`` for all but the last layer.

Only the requested positions are gathered, in fp32, inside the hook, so memory does not scale with
the number of layers times sequence length.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import TracebackType
from typing import Any

import torch
from torch import nn


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The decoder layer stack of a causal LM (``LlamaForCausalLM.model.layers`` etc.)."""
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise TypeError(f"Cannot locate decoder layers on {type(model).__name__}")
    return layers


class HiddenStateCapture:
    """Context manager that gathers per-example positions from decoder layer outputs.

    Before each forward pass, call ``set_batch`` with:
      - ``single_index`` [B, P] (long): token indices to gather individually;
      - ``mean_weights`` [B, T] (float): per-token weights for a mean (rows sum to 1), or None.

    After the forward pass, ``result`` is [n_layers, B, P + (1 if mean) , D] in fp32.
    """

    def __init__(self, model: nn.Module, layer_indices: Sequence[int] | None = None) -> None:
        self._layers = decoder_layers(model)
        count = len(self._layers)
        self.layer_indices = tuple(range(count) if layer_indices is None else layer_indices)
        if any(not 0 <= i < count for i in self.layer_indices):
            raise ValueError(f"Layer indices must be in [0, {count})")
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._single: torch.Tensor | None = None
        self._mean: torch.Tensor | None = None
        self._buffer: torch.Tensor | None = None

    def set_batch(self, single_index: torch.Tensor, mean_weights: torch.Tensor | None) -> None:
        if single_index.dtype != torch.long or single_index.dim() != 2:
            raise ValueError("single_index must be a [B, P] long tensor")
        if mean_weights is not None and mean_weights.shape[0] != single_index.shape[0]:
            raise ValueError("mean_weights batch size must match single_index")
        self._single = single_index
        self._mean = mean_weights
        self._buffer = None

    @property
    def result(self) -> torch.Tensor:
        if self._buffer is None:
            raise RuntimeError("No forward pass has been captured since set_batch()")
        return self._buffer

    def _make_hook(self, slot: int) -> Any:
        def hook(_module: nn.Module, _args: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            assert self._single is not None
            batch, _, dim = hidden.shape
            if self._buffer is None:
                width = self._single.shape[1] + (1 if self._mean is not None else 0)
                self._buffer = torch.empty(
                    (len(self.layer_indices), batch, width, dim),
                    dtype=torch.float32,
                    device=hidden.device,
                )
            rows = torch.arange(batch, device=hidden.device).unsqueeze(1)
            n_single = self._single.shape[1]
            self._buffer[slot, :, :n_single] = hidden[rows, self._single].float()
            if self._mean is not None:
                self._buffer[slot, :, n_single] = torch.einsum(
                    "bt,btd->bd", self._mean, hidden.float()
                )

        return hook

    def __enter__(self) -> HiddenStateCapture:
        for slot, index in enumerate(self.layer_indices):
            self._handles.append(self._layers[index].register_forward_hook(self._make_hook(slot)))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def build_position_tensors(
    singles: Sequence[Sequence[int]],
    mean_ranges: Sequence[tuple[int, int]] | None,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build ``HiddenStateCapture.set_batch`` index/weight tensors from per-example positions."""
    single_index = torch.tensor(singles, dtype=torch.long, device=device)
    if single_index.numel() and int(single_index.max()) >= seq_len:
        raise ValueError("A single position index is beyond the padded sequence length")
    if mean_ranges is None:
        return single_index, None
    weights = torch.zeros((len(mean_ranges), seq_len), dtype=torch.float32, device=device)
    for row, (start, end) in enumerate(mean_ranges):
        if not 0 <= start < end <= seq_len:
            raise ValueError(f"Invalid mean range [{start}, {end}) for length {seq_len}")
        weights[row, start:end] = 1.0 / (end - start)
    return single_index, weights
