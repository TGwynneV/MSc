"""Training within a subset (H1 regime B) and the H3a transfer matrix, end to end."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from daimonion.cli import _training_pool, app
from daimonion.config import get_paths
from daimonion.data.prepare import processed_path
from daimonion.evaluation.protocol import NestedCV, ProtocolConfig
from daimonion.evaluation.sealed import log_path
from daimonion.features.store import Segment, SegmentSpec, SegmentWriter
from daimonion.probes.artifact import build_artifact, save_artifact

pytestmark = pytest.mark.unit

MANIFEST = {
    "model_key": "tiny",
    "hf_id": "toy/model",
    "revision": "abc",
    "precision": "w8",
    "template_id": "reader-evaluative-v1",
    "template_hash": "h",
    "mode": "reader",
    "fingerprint": "fp",
    "segment_id": "toy-w8",
}
SUBSETS = ("A", "B", "C")


def frame_and_features(n_per: int = 120) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    n = n_per * len(SUBSETS)
    labels = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "example_id": [f"e{i}" for i in range(n)],
            "split": "test",
            "subset": np.repeat(SUBSETS, n_per),
            "label": labels,
            "group_key": [f"g{i // 2}" for i in range(n)],
            "input_key": [f"in{i // 2}" for i in range(n)],
            "dedup_key": [f"d{i}" for i in range(n)],
        }
    )
    x = rng.normal(size=(1, n, 6)).astype(np.float32)
    sign = np.where(frame["subset"].to_numpy() == "C", -1.0, 1.0)  # C's signal points the other way
    x[0, :, 0] += 1.5 * sign * (labels * 2 - 1)
    return frame, x


def test_training_pool_defaults_and_within_subset() -> None:
    frame, _ = frame_and_features()
    default, description = _training_pool(frame, None, None)
    assert len(default) == 0  # nothing in train/none: HaluBench-like data needs --pool-split
    assert description == "split in {train, none}, labelled"
    within, description = _training_pool(frame, "test", "B")
    assert set(frame.iloc[within]["subset"]) == {"B"}
    assert description == "split in {test}, labelled, subset B"


@pytest.fixture
def probes(isolated_paths: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    monkeypatch.setenv("DAIMONION_ROOT", str(isolated_paths))
    get_paths.cache_clear()
    frame, x = frame_and_features()
    path = processed_path("toy")
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)
    spec = SegmentSpec(positions=("final",), layers=(0,), hidden_size=6, manifest=MANIFEST)
    keys = pd.DataFrame({"row": np.arange(len(frame)), "example_id": frame.example_id})
    root = get_paths().features / "fp" / "toy-w8"
    writer = SegmentWriter(root, spec, keys.assign(feature_key=frame.example_id))
    writer.write(np.arange(len(frame)), {"final": x})
    writer.finalise()
    segment = Segment(root)
    out = {}
    config = ProtocolConfig(outer_splits=2, inner_splits=2, C_grid=(1.0,), top_k=1)
    for name in ("A", "B"):
        pool, _ = _training_pool(frame, "test", name)
        result = NestedCV(segment, frame, pool, config, device="cpu").run()
        artifact = build_artifact(result, segment, {"dataset": "toy", "subset": name}, {"git": "t"})
        out[name] = save_artifact(artifact, isolated_paths / "artifacts" / name)
    return out


def test_matrix_skips_the_diagonal_logs_every_cell_and_applies_holm(
    probes: dict[str, Path],
) -> None:
    args = ["probe", "transfer-matrix"]
    for name, path in probes.items():
        args += ["--probe", f"{name}={path}"]
    for name in SUBSETS:
        args += ["--test", f"{name}=toy:test:{name}"]
    args += ["--in-domain", "A=0.9", "--in-domain", "B=0.85", "--n-boot", "200"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output

    (run,) = get_paths().runs.glob("*-transfer-matrix")
    matrix = json.loads((run / "matrix.json").read_text(encoding="utf-8"))
    pairs = [(c["train"], c["test"]) for c in matrix["cells"]]
    assert pairs == [("A", "B"), ("A", "C"), ("B", "A"), ("B", "C")]  # no diagonal cells
    for c in matrix["cells"]:  # A and B share a signal; C's is inverted, so it scores below chance
        assert c["transfers"] == (c["test"] != "C")
        assert (c["auroc"] < 0.4) == (c["test"] == "C")  # reported, not refused by the guard
    by_pair = {(c["train"], c["test"]): c for c in matrix["cells"]}
    assert by_pair[("A", "C")]["retained_share"] is None  # no in-domain estimate for C
    expected = (by_pair[("B", "A")]["auroc"] - 0.5) / (0.9 - 0.5)
    assert by_pair[("B", "A")]["retained_share"] == pytest.approx(expected)

    log = [json.loads(line) for line in log_path().read_text(encoding="utf-8").splitlines()]
    assert len(log) == 4
    assert [e["retest"] for e in log] == [False, False, False, True]  # C scored twice
    assert all("A ->" in e["note"] or "B ->" in e["note"] for e in log)
