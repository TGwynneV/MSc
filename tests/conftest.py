from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from daimonion.config import get_paths

if not torch.cuda.is_available():
    # A CUDA build of PyTorch on a machine with no NVIDIA driver (GitHub's Windows runner) crashes
    # the process with an access violation when asked whether a CUDA graph is being captured, and
    # transformers asks on every forward pass. Without a GPU no capture can be under way, so answer
    # directly. Machines with a GPU are unaffected.
    torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]


@pytest.fixture
def isolated_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point all data/run directories at a temporary folder for the duration of a test."""
    monkeypatch.setenv("DAIMONION_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DAIMONION_RUNS_DIR", str(tmp_path / "runs"))
    get_paths.cache_clear()
    yield tmp_path
    get_paths.cache_clear()
