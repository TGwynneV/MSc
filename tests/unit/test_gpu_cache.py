from __future__ import annotations

import pytest
import torch

from daimonion.models.loading import trim_gpu_cache

pytestmark = pytest.mark.unit

GB = 2**30


@pytest.fixture
def fake_gpu(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """A simulated CUDA device whose free memory the test sets; counts empty_cache calls."""
    state = {"free": 8.0, "emptied": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(state["free"] * GB), 16 * GB))

    def empty_cache() -> None:
        state["emptied"] += 1

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    return state


def test_plenty_of_headroom_leaves_the_cache_alone(fake_gpu: dict[str, float]) -> None:
    assert trim_gpu_cache(headroom_gb=2.0) is False
    assert fake_gpu["emptied"] == 0


def test_nearly_full_device_empties_the_cache(fake_gpu: dict[str, float]) -> None:
    fake_gpu["free"] = 0.2  # the measured state just before Windows spills to system RAM
    assert trim_gpu_cache(headroom_gb=2.0) is True
    assert fake_gpu["emptied"] == 1


def test_no_gpu_is_a_no_op(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert trim_gpu_cache() is False
