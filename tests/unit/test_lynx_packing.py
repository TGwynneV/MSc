from __future__ import annotations

import pytest

from daimonion.baselines.lynx import LynxConfig, _attention_bytes, _pack

pytestmark = pytest.mark.unit


def test_every_item_is_packed_exactly_once() -> None:
    lengths = [300, 4000, 120, 2500, 900, 4200, 60]
    batches = _pack(lengths, LynxConfig())
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))


def test_limits_hold_for_multi_item_batches() -> None:
    config = LynxConfig(token_budget=20000, max_batch=8, attention_budget_gb=1.5)
    lengths = [200] * 30 + [1500] * 10 + [4000] * 5
    for batch in _pack(lengths, config):
        longest = max(lengths[i] for i in batch)
        assert len(batch) <= config.max_batch
        if len(batch) > 1:
            assert (longest + config.max_new_tokens) * len(batch) <= config.token_budget
            assert _attention_bytes(len(batch), longest, config.n_heads) <= 1.5e9


def test_long_documents_run_alone_rather_than_being_dropped() -> None:
    # 32 heads x 4000^2 x 6 bytes ~= 3.1 GB > 1.5 GB budget: each must run on its own.
    batches = _pack([4000, 4000, 4000], LynxConfig(attention_budget_gb=1.5))
    assert batches == [[0], [1], [2]]
