from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from daimonion.extraction.extract import pack_batches
from daimonion.features.store import Segment, SegmentSpec, SegmentWriter, StoreError

pytestmark = pytest.mark.unit

SPEC = SegmentSpec(
    positions=("answer_last",), layers=(0, 1), hidden_size=4, manifest={"model_key": "toy"}
)


def keys(n: int) -> pd.DataFrame:
    return pd.DataFrame({"row": np.arange(n), "feature_key": [f"k{i}" for i in range(n)]})


def block(rows: np.ndarray, value: float = 1.0) -> dict[str, np.ndarray]:
    data = np.full((2, len(rows), 4), value, dtype=np.float32)
    data[:, :, 0] = rows  # make each row identifiable
    return {"answer_last": data}


def test_write_resume_and_read(tmp_path: Path) -> None:
    root = tmp_path / "seg"
    writer = SegmentWriter(root, SPEC, keys(5))
    writer.write(np.array([0, 3]), block(np.array([0, 3])), pd.DataFrame({"lp_mean": [0.1, 0.2]}))
    writer.close()

    resumed = SegmentWriter(root, SPEC, keys(5))
    assert resumed.pending_rows().tolist() == [1, 2, 4]
    rest = np.array([1, 2, 4])
    resumed.write(rest, block(rest), pd.DataFrame({"lp_mean": [0.3, 0.4, 0.5]}))
    resumed.finalise()

    segment = Segment(root)
    layer = np.asarray(segment.load("answer_last", "L02"))
    assert layer[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert segment.extras()["row"].tolist() == [0, 1, 2, 3, 4]


def test_changed_configuration_cannot_resume(tmp_path: Path) -> None:
    root = tmp_path / "seg"
    SegmentWriter(root, SPEC, keys(3)).close()
    other = SegmentSpec(
        positions=("answer_last",), layers=(0, 1), hidden_size=4, manifest={"model_key": "other"}
    )
    with pytest.raises(StoreError, match="different configuration"):
        SegmentWriter(root, other, keys(3))


def test_non_finite_and_overflow_are_rejected(tmp_path: Path) -> None:
    writer = SegmentWriter(tmp_path / "seg", SPEC, keys(2))
    rows = np.array([0, 1])
    with pytest.raises(StoreError, match="non-finite"):
        writer.write(rows, block(rows, value=np.nan))
    with pytest.raises(StoreError, match="float16 range"):
        writer.write(rows, block(rows, value=70000.0))
    writer.close()


def test_incomplete_segment_cannot_be_read(tmp_path: Path) -> None:
    root = tmp_path / "seg"
    SegmentWriter(root, SPEC, keys(2)).close()
    with pytest.raises(StoreError, match="incomplete"):
        Segment(root)


def test_pack_batches_is_deterministic_and_respects_budget() -> None:
    lengths = np.array([5, 50, 7, 30, 30, 8], dtype=np.int64)
    rows = np.arange(6, dtype=np.int64)
    batches = pack_batches(lengths, rows, token_budget=64)
    again = pack_batches(lengths, rows[::-1].copy(), token_budget=64)
    assert [b.tolist() for b in batches] == [b.tolist() for b in again]
    for batch in batches:
        assert lengths[batch].max() * len(batch) <= 64
    assert sorted(np.concatenate(batches).tolist()) == rows.tolist()


def test_pack_batches_rejects_row_over_budget() -> None:
    with pytest.raises(ValueError, match="above the token budget"):
        pack_batches(
            np.array([100], dtype=np.int64), np.array([0], dtype=np.int64), token_budget=64
        )
