from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from daimonion.evaluation.protocol import (
    NestedCV,
    ProtocolConfig,
    fit_platt,
    youden_threshold,
)
from daimonion.features.store import Segment, SegmentSpec, SegmentWriter

pytestmark = pytest.mark.unit


def synthetic_segment(
    tmp_path: Path, n: int = 360, d: int = 12, seed: int = 0
) -> tuple[Segment, pd.DataFrame]:
    """Three layers x two positions; only answer_last/L03 carries signal (strongest)."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "example_id": [f"e{i}" for i in range(n)],
            "group_key": [f"g{i // 3}" for i in range(n)],
            "input_key": [f"in{i // 3}" for i in range(n)],
            "dedup_key": [f"d{i}" for i in range(n)],
            "label": labels,
        }
    )
    blocks = {}
    for position in ("pre_answer", "answer_last"):
        layers = []
        for layer in range(3):
            x = rng.normal(size=(n, d)).astype(np.float32)
            if position == "answer_last" and layer == 2:
                x[:, 0] += 2.0 * (labels * 2 - 1)
            elif position == "answer_last" and layer == 1:
                x[:, 0] += 0.5 * (labels * 2 - 1)
            layers.append(x)
        blocks[position] = np.stack(layers)
    spec = SegmentSpec(
        positions=("pre_answer", "answer_last"), layers=(0, 1, 2), hidden_size=d, manifest={}
    )
    keys = pd.DataFrame(
        {"row": np.arange(n), "feature_key": frame.example_id, "example_id": frame.example_id}
    )
    writer = SegmentWriter(tmp_path / "seg", spec, keys)
    writer.write(np.arange(n), blocks)
    writer.finalise()
    return Segment(tmp_path / "seg"), frame


def test_nested_cv_selects_the_informative_layer(tmp_path: Path) -> None:
    segment, frame = synthetic_segment(tmp_path)
    config = ProtocolConfig(outer_splits=3, inner_splits=3, C_grid=(0.1, 1.0), top_k=2)
    result = NestedCV(segment, frame, np.arange(len(frame)), config, device="cpu").run()
    assert result.final_candidate.position == "answer_last"
    assert result.final_candidate.layer == "L03"
    assert all(c.layer == "L03" for c in result.chosen_per_run.values())
    assert result.outer_estimate.estimate > 0.9
    assert set(result.scores.stage) == {"A", "B"}
    # Every pooled row received exactly one outer out-of-fold prediction.
    assert not np.isnan(result.outer_oof).any()
    outer = result.outer_frame(frame)
    assert sorted(outer.outer_fold.unique()) == [0, 1, 2]


def test_outer_estimate_is_near_chance_without_signal(tmp_path: Path) -> None:
    segment, frame = synthetic_segment(tmp_path)
    config = ProtocolConfig(
        outer_splits=3, inner_splits=3, C_grid=(1.0,), top_k=1, positions=("pre_answer",)
    )
    result = NestedCV(segment, frame, np.arange(len(frame)), config, device="cpu").run()
    # Selection on noise must not produce an optimistic honest estimate.
    assert 0.35 < result.outer_estimate.estimate < 0.65


def test_pool_restricts_training_rows(tmp_path: Path) -> None:
    segment, frame = synthetic_segment(tmp_path)
    pool = np.arange(0, 240)
    config = ProtocolConfig(outer_splits=3, inner_splits=3, C_grid=(1.0,), top_k=1, layers=("L03",))
    result = NestedCV(segment, frame, pool, config, device="cpu").run()
    assert np.isnan(result.outer_oof[240:]).all()
    assert not np.isnan(result.outer_oof[:240]).any()


def test_platt_and_youden() -> None:
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 2000)
    raw = np.clip(0.5 + 0.3 * (labels - 0.5) + rng.normal(0, 0.15, 2000), 0.01, 0.99)
    calibration = fit_platt(raw, labels)
    calibrated = calibration.apply(raw)
    assert abs(calibrated.mean() - labels.mean()) < 0.02
    threshold = youden_threshold(calibrated, labels)
    assert 0.2 < threshold < 0.8
