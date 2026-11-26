"""Load registered models at a requested numeric precision.

Policy (see the design plan): bf16 on Blackwell; int8 via bitsandbytes LLM.int8 with a bf16 base
dtype so norms, embeddings and residual additions stay in bf16; sdpa attention; eval mode with no
gradients; ``trust_remote_code`` is never enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from daimonion.logsetup import get_logger
from daimonion.models.registry import ModelSpec, Precision

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerFast

log = get_logger(__name__)

_DTYPES: dict[Precision, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "int8": torch.bfloat16,
    "w8": torch.bfloat16,
}


@dataclass(frozen=True)
class LoadedModel:
    spec: ModelSpec
    precision: Precision
    model: PreTrainedModel
    tokeniser: PreTrainedTokenizerFast
    resolved_revision: str

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device


def load_tokeniser(spec: ModelSpec, revision: str | None = None) -> PreTrainedTokenizerFast:
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tokeniser = AutoTokenizer.from_pretrained(
        spec.hf_id, revision=revision or spec.revision, trust_remote_code=False
    )
    if not isinstance(tokeniser, PreTrainedTokenizerFast):
        raise TypeError(f"{spec.hf_id}: a fast tokeniser (with offset mapping) is required")
    return tokeniser


def load_model(spec: ModelSpec, precision: Precision, device: str = "cuda") -> LoadedModel:
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if precision == "fp16" and spec.family == "qwen2":
        raise ValueError("Qwen2 models overflow in fp16; use bf16 or int8")
    if precision == "int8" and not device.startswith("cuda"):
        raise ValueError("int8 (bitsandbytes) requires a CUDA device")

    kwargs: dict[str, Any] = {
        "revision": spec.revision,
        "dtype": _DTYPES[precision],
        "attn_implementation": "sdpa",
        "trust_remote_code": False,
    }
    if precision == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    if precision != "w8":
        kwargs["device_map"] = {"": device}

    log.info("Loading %s (%s) at %s on %s", spec.key, spec.hf_id, precision, device)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **kwargs)
    if precision == "w8":
        # Loaded in bf16 on the CPU; quantised and moved to the device one decoder layer at a time.
        from daimonion.models.quantise import quantise_decoder_linears

        count = quantise_decoder_linears(model, device)
        torch.nn.Module.to(model, torch.device(device))
        log.info("w8: quantised %d decoder linears to int8 weight-only", count)
    model.eval()
    model.requires_grad_(False)

    config = model.config
    if config.hidden_size != spec.hidden_size or config.num_hidden_layers != spec.num_layers:
        raise ValueError(
            f"{spec.key}: registry says hidden={spec.hidden_size}, layers={spec.num_layers}; "
            f"weights have hidden={config.hidden_size}, layers={config.num_hidden_layers}"
        )

    resolved = getattr(config, "_commit_hash", None) or spec.revision
    tokeniser = load_tokeniser(spec, revision=resolved)
    return LoadedModel(spec, precision, model, tokeniser, resolved)


# Only what transformers needs; excludes e.g. Meta's duplicate ``original/`` checkpoint (~16 GB).
_WEIGHT_PATTERNS = ["*.json", "*.safetensors", "tokeniser*", "*.model", "*.tiktoken"]


def download_model(spec: ModelSpec) -> str:
    """Download a model's weights and tokeniser at its pinned revision; returns the local path."""
    from huggingface_hub import snapshot_download

    if not spec.is_pinned:
        raise ValueError(f"{spec.key}: pin the revision before downloading (run diagnostics)")
    log.info("Downloading %s @ %s", spec.hf_id, spec.revision[:12])
    path: str = snapshot_download(
        spec.hf_id, revision=spec.revision, allow_patterns=_WEIGHT_PATTERNS
    )
    return path


def hf_generate(model: PreTrainedModel, **kwargs: Any) -> Any:
    """Single entry point to Hugging Face generation.

    ``generate`` comes from ``GenerationMixin``, which is not part of ``PreTrainedModel``'s static
    type in transformers v5; the dynamic call is confined here.
    """
    return cast(Any, model).generate(**kwargs)


def trim_gpu_cache(headroom_gb: float = 2.0) -> bool:
    """Return cached-but-unused GPU memory to the driver when the device is nearly full.

    PyTorch keeps freed blocks for reuse. When every batch has a different shape (generation's
    key/value cache grows one token per step), new requests rarely fit the kept blocks, so reserved
    memory creeps upwards. On Windows, exceeding the card's memory does not raise an error: the
    driver silently spills into system RAM and runs many times slower (measured: self-mode
    generation fell from ~1.6 s to ~23 s per batch). Emptying the cache changes no results.

    Free memory is read from the driver, so other processes' usage counts. Returns True if the
    cache was emptied.
    """
    if not torch.cuda.is_available():
        return False
    free, _ = torch.cuda.mem_get_info()
    if free > headroom_gb * 2**30:
        return False
    torch.cuda.empty_cache()
    log.debug("GPU free memory %.2f GB below headroom; emptied the cache", free / 2**30)
    return True


def release_gpu_memory() -> None:
    """Return cached GPU memory to the driver.

    Callers must drop every reference to a loaded model first (e.g. ``del loaded``); this function
    cannot do that on their behalf.
    """
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
