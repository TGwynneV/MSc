"""Registry of datasets, loaded from ``configs/datasets/*.yaml``.

A spec pins the exact upstream revision of every file and (once verified) its SHA-256, so the data
underlying every result is immutable and auditable.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from daimonion.config import get_paths


class SourceFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class Source(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["github", "hf_dataset"]
    repo: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: tuple[SourceFile, ...]


class DatasetSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]*$")
    name: str
    licence: str
    commercial_use: bool
    source: Source
    options: dict[str, Any] = Field(default_factory=dict)


def load_dataset_spec(path: Path) -> DatasetSpec:
    with path.open(encoding="utf-8") as handle:
        return DatasetSpec.model_validate(yaml.safe_load(handle))


@lru_cache(maxsize=1)
def _load_all() -> dict[str, DatasetSpec]:
    specs: dict[str, DatasetSpec] = {}
    for path in sorted((get_paths().configs / "datasets").glob("*.yaml")):
        spec = load_dataset_spec(path)
        if path.stem != spec.key:
            raise ValueError(f"File name {path.name} must match dataset key {spec.key!r}")
        specs[spec.key] = spec
    return specs


def get_dataset(key: str) -> DatasetSpec:
    specs = _load_all()
    if key not in specs:
        raise KeyError(f"Unknown dataset {key!r}. Known: {', '.join(sorted(specs))}")
    return specs[key]


def all_datasets() -> list[DatasetSpec]:
    return list(_load_all().values())
