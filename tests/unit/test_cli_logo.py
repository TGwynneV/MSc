"""End-to-end test of `daimonion probe logo` (H3b) on a small synthetic six-generator dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from daimonion.cli import app
from daimonion.config import get_paths
from daimonion.data.prepare import processed_path
from daimonion.evaluation.protocol import NestedCV, ProtocolConfig
from daimonion.evaluation.sealed import log_path
from daimonion.features.store import Segment, SegmentSpec, SegmentWriter
from daimonion.probes.artifact import build_artifact, save_artifact

pytestmark = pytest.mark.unit

GENERATORS = [f"gen{i}" for i in range(6)]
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


@pytest.fixture
def toy(isolated_paths: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """40 training and 20 test sources, each answered by all six generators; returns the
    directory of an in-distribution reference probe trained on every generator's train rows."""
    monkeypatch.setenv("DAIMONION_ROOT", str(isolated_paths))  # artifacts land in tmp
    get_paths.cache_clear()
    rng = np.random.default_rng(0)
    rows = [
        (f"s{s}", split, g)
        for split, sources in (("train", range(40)), ("test", range(40, 60)))
        for s in sources
        for g in GENERATORS
    ]
    n = len(rows)
    labels = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "example_id": [f"e{i}" for i in range(n)],
            "split": [r[1] for r in rows],
            "generator": [r[2] for r in rows],
            "group_key": [r[0] for r in rows],
            "input_key": [f"{r[0]}:{r[2]}" for r in rows],
            "dedup_key": [f"d{i}" for i in range(n)],
            "label": labels,
        }
    )
    path = processed_path("toy")
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)

    x = rng.normal(size=(1, n, 8)).astype(np.float32)
    x[0, :, 0] += 1.5 * (labels * 2 - 1)
    spec = SegmentSpec(positions=("final",), layers=(0,), hidden_size=8, manifest=MANIFEST)
    keys = pd.DataFrame({"row": np.arange(n), "example_id": frame.example_id})
    root = get_paths().features / "fp" / "toy-w8"
    writer = SegmentWriter(root, spec, keys.assign(feature_key=frame.example_id))
    writer.write(np.arange(n), {"final": x})
    writer.finalise()

    segment = Segment(root)
    train = np.flatnonzero(frame["split"].to_numpy() == "train").astype(np.int64)
    result = NestedCV(segment, frame, train, ProtocolConfig(), device="cpu").run()
    reference = build_artifact(result, segment, {"dataset": "toy"}, {"git": "test"})
    return save_artifact(reference, isolated_paths / "reference")


def test_folds_are_fitted_without_the_held_out_generator_and_logged(toy: Path) -> None:
    args = ["probe", "logo", "--model", "tiny", "--precision", "w8", "--dataset", "toy"]
    args += ["--reference", str(toy), "--held-out", "gen0", "--held-out", "gen3"]
    result = CliRunner().invoke(app, [*args, "--n-boot", "200"])
    assert result.exit_code == 0, result.output

    for held in ("gen0", "gen3"):
        (run,) = get_paths().runs.glob(f"*-logo-tiny-toy-{held}")
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        assert config["n_pool"] == 5 * 40  # five other generators' training answers only
        assert config["n_test"] == 20  # the held-out generator's test answers
        assert config["alpha_one_sided"] == pytest.approx(0.05 / 6)  # all six generators
        summary = json.loads((run / "result.json").read_text(encoding="utf-8"))
        assert summary["auroc"] > 0.5
        assert summary["auroc_one_sided_lower"] <= summary["auroc"]
        assert isinstance(summary["success"], bool)

    log = [json.loads(line) for line in log_path().read_text(encoding="utf-8").splitlines()]
    assert [e["test_set_id"].split(":")[2] for e in log] == ["generator=gen0"] * 2 + [
        "generator=gen3"
    ] * 2
    assert [e["retest"] for e in log] == [False, True, False, True]  # fold probe, then reference


def test_probe_test_refuses_a_label_set_the_probe_was_not_fitted_on(toy: Path) -> None:
    args = ["probe", "test", "--artifact", str(toy), "--dataset", "toy", "--labels", "repaired"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert "fitted on primary labels" in result.output
    assert not log_path().exists()  # refused before touching the sealed test


def test_unknown_generator_is_rejected(toy: Path) -> None:
    args = ["probe", "logo", "--model", "tiny", "--precision", "w8", "--dataset", "toy"]
    result = CliRunner().invoke(app, [*args, "--reference", str(toy), "--held-out", "nope"])
    assert result.exit_code != 0
