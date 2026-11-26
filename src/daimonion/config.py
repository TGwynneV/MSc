"""Project paths and global settings.

All locations derive from the repository root and can be overridden with environment variables so
that large artefacts (features, model weights) can live on any disk.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict


def _find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "daimonion").is_dir():
            return candidate
    raise RuntimeError(f"Could not locate the daimonion repository root above {start}")


class Paths(BaseModel):
    model_config = ConfigDict(frozen=True)

    root: Path
    configs: Path
    data: Path
    raw: Path
    processed: Path
    features: Path
    runs: Path

    @classmethod
    def from_env(cls) -> Paths:
        root = Path(os.environ.get("DAIMONION_ROOT") or _find_repo_root(Path(__file__).resolve()))
        data = Path(os.environ.get("DAIMONION_DATA_DIR") or root / "data")
        return cls(
            root=root,
            configs=root / "configs",
            data=data,
            raw=data / "raw",
            processed=data / "processed",
            features=Path(os.environ.get("DAIMONION_FEATURES_DIR") or data / "features"),
            runs=Path(os.environ.get("DAIMONION_RUNS_DIR") or root / "runs"),
        )

    def ensure(self) -> None:
        for path in (self.data, self.raw, self.processed, self.features, self.runs):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_paths() -> Paths:
    return Paths.from_env()


def apply_runtime_environment() -> None:
    """Set process-level defaults that must be in place before huggingface_hub is imported.

    Model weights default to the repository's own ``data/hf-hub`` so the project is self-contained
    and independent of machine-wide settings. An explicit HF_HOME or HF_HUB_CACHE always wins. The
    login token is deliberately left in Hugging Face's default location so that ``hf auth login``
    and this code always agree on where it lives.
    """
    if not os.environ.get("HF_HUB_CACHE") and not os.environ.get("HF_HOME"):
        hub_cache = os.environ.get("DAIMONION_HF_HUB_CACHE") or str(get_paths().data / "hf-hub")
        os.environ["HF_HUB_CACHE"] = hub_cache
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
