"""Registry of the models used in the study, loaded from ``configs/models/*.yaml``.

Each spec records exactly which weights are meant (Hugging Face id + pinned revision), their
architecture dimensions (validated against the downloaded config), licence and intended roles.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from daimonion.config import get_paths

# int8 = bitsandbytes LLM.int8 (weights AND activations quantised, with outlier decomposition);
# w8   = 8-bit weight-only, per-output-channel scales, bf16 arithmetic (see models/quantise.py).
Precision = Literal["bf16", "fp16", "int8", "w8"]
Role = Literal["reader", "generator", "judge", "grader"]


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(pattern=r"^[a-z0-9][a-z0-9.\-]*$")
    hf_id: str
    revision: str = Field(
        description="Commit SHA of the weights. 'main' is allowed only until first resolution."
    )
    family: Literal["llama", "qwen2", "mistral"]
    hidden_size: int = Field(gt=0)
    num_layers: int = Field(gt=0)
    licence: str
    gated: bool
    commercial_use: bool
    roles: tuple[Role, ...]
    default_precision: Precision
    chat_template_kwargs: dict[str, str] = Field(default_factory=dict)

    @property
    def is_pinned(self) -> bool:
        return len(self.revision) == 40 and all(c in "0123456789abcdef" for c in self.revision)


def load_spec(path: Path) -> ModelSpec:
    with path.open(encoding="utf-8") as handle:
        return ModelSpec.model_validate(yaml.safe_load(handle))


@lru_cache(maxsize=1)
def _load_all() -> dict[str, ModelSpec]:
    specs: dict[str, ModelSpec] = {}
    for path in sorted((get_paths().configs / "models").glob("*.yaml")):
        spec = load_spec(path)
        if spec.key in specs:
            raise ValueError(f"Duplicate model key {spec.key!r} in {path}")
        if path.stem != spec.key:
            raise ValueError(f"File name {path.name} must match model key {spec.key!r}")
        specs[spec.key] = spec
    return specs


def all_models() -> list[ModelSpec]:
    return list(_load_all().values())


def get_model(key: str) -> ModelSpec:
    specs = _load_all()
    if key not in specs:
        raise KeyError(f"Unknown model {key!r}. Known: {', '.join(sorted(specs))}")
    return specs[key]
