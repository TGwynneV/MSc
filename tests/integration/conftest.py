"""Tiny random-weight models with real tokenisers and chat templates, for CPU tests.

The weights are random (so outputs are meaningless) but the tokenisers and chat templates are the
real Llama-3.2 / Qwen2.5 / Mistral ones, which is what the alignment and capture logic depends on.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from daimonion.models.loading import LoadedModel, load_tokeniser
from daimonion.models.registry import ModelSpec

TINY = {
    "llama": "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
    "qwen2": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    "mistral": "trl-internal-testing/tiny-MistralForCausalLM-0.2",
}


@dataclass(frozen=True)
class Tiny:
    spec: ModelSpec
    loaded: LoadedModel


def tiny_spec(family: str) -> ModelSpec:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(TINY[family])
    return ModelSpec(
        key=f"tiny-{family}",
        hf_id=TINY[family],
        revision="main",
        family=family,  # type: ignore[arg-type]
        hidden_size=config.hidden_size,
        num_layers=config.num_hidden_layers,
        licence="test",
        gated=False,
        commercial_use=False,
        roles=("reader", "generator"),
        default_precision="bf16",
        chat_template_kwargs={"date_string": "26 Sep 2026"} if family == "llama" else {},
    )


def load_tiny(family: str) -> Tiny:
    from transformers import AutoModelForCausalLM

    spec = tiny_spec(family)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, dtype=torch.float32, attn_implementation="sdpa"
    )
    model.eval()
    model.requires_grad_(False)
    tokeniser = load_tokeniser(spec)
    return Tiny(spec, LoadedModel(spec, "bf16", model, tokeniser, resolved_revision="main"))


@pytest.fixture(scope="session", params=sorted(TINY))
def tiny(request: pytest.FixtureRequest) -> Tiny:
    torch.manual_seed(0)
    return load_tiny(request.param)


@pytest.fixture(scope="session")
def tiny_llama() -> Tiny:
    torch.manual_seed(0)
    return load_tiny("llama")
