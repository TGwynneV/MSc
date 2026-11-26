from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from daimonion.config import get_paths


@pytest.fixture
def isolated_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point all data/run directories at a temporary folder for the duration of a test."""
    monkeypatch.setenv("DAIMONION_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DAIMONION_RUNS_DIR", str(tmp_path / "runs"))
    get_paths.cache_clear()
    yield tmp_path
    get_paths.cache_clear()
