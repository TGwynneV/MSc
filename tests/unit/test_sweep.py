from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from daimonion.baselines.trivial import baseline_features
from daimonion.data.splits import grouped_kfold
from daimonion.features.store import Segment, SegmentSpec, SegmentWriter
from daimonion.probes.sweep import baseline_scores, probe_sweep

pytestmark = pytest.mark.unit


def test_sweep_finds_the_informative_layer(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    n, d = 400, 16
    labels = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "example_id": [f"e{i}" for i in range(n)],
            "group_key": [f"g{i // 2}" for i in range(n)],
            "input_key": [f"in{i // 2}" for i in range(n)],
            "dedup_key": [f"d{i}" for i in range(n)],
            "label": labels,
            "answer": ["short" if y else "a much longer answer" for y in rng.integers(0, 2, n)],
            "context": ["ctx"] * n,
            "generator": ["m"] * n,
        }
    )
    signal = rng.normal(size=(n, d)).astype(np.float32)
    signal[:, 0] += 3 * (labels * 2 - 1)
    noise = rng.normal(size=(n, d)).astype(np.float32)

    spec = SegmentSpec(positions=("answer_last",), layers=(0, 1), hidden_size=d, manifest={"t": 1})
    keys = pd.DataFrame(
        {"row": np.arange(n), "feature_key": frame.example_id, "example_id": frame.example_id}
    )
    writer = SegmentWriter(tmp_path / "seg", spec, keys)
    writer.write(np.arange(n), {"answer_last": np.stack([noise, signal])})
    writer.finalise()
    segment = Segment(tmp_path / "seg")

    folds = grouped_kfold(frame, n_splits=4)
    result = probe_sweep(segment, frame, folds, n_boot=200)
    by_layer = result.table.set_index("layer")["auroc"]
    assert by_layer["L02"] > 0.95
    assert 0.4 < by_layer["L01"] < 0.6
    assert len(result.oof) == n

    baselines = baseline_scores(baseline_features(frame, None), frame, folds, n_boot=200)
    # A single generator carries no information, so no generator baseline is produced.
    assert set(baselines["position"]) == {"length", "overlap"}
    two_generators = frame.assign(generator=np.where(np.arange(n) % 2, "a", "b"))
    assert "generator" in baseline_features(two_generators, None)
