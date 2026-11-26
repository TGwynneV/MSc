from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from daimonion.evaluation.metrics import PolarityError
from daimonion.evaluation.protocol import NestedCV, ProtocolConfig
from daimonion.evaluation.sealed import SealedTestError, SealedTestSet, log_path
from daimonion.features.store import Segment, SegmentSpec, SegmentWriter
from daimonion.probes.artifact import ArtifactError, build_artifact, load_artifact, save_artifact

pytestmark = pytest.mark.unit

MANIFEST = {
    "model_key": "toy",
    "hf_id": "toy/model",
    "revision": "abc",
    "precision": "bf16",
    "template_id": "reader-evaluative-v1",
    "template_hash": "h1",
    "mode": "reader",
    "fingerprint": "fp-toy",
}


def make_segment(
    root: Path, n: int = 300, d: int = 8, manifest: dict[str, str] | None = None
) -> tuple[Segment, pd.DataFrame]:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "example_id": [f"e{i}" for i in range(n)],
            "group_key": [f"g{i // 2}" for i in range(n)],
            "input_key": [f"in{i // 2}" for i in range(n)],
            "dedup_key": [f"d{i}" for i in range(n)],
            "label": labels,
        }
    )
    x = rng.normal(size=(1, n, d)).astype(np.float32)
    x[0, :, 0] += 1.5 * (labels * 2 - 1)
    spec = SegmentSpec(
        positions=("answer_last",), layers=(0,), hidden_size=d, manifest=manifest or MANIFEST
    )
    keys = pd.DataFrame(
        {"row": np.arange(n), "feature_key": frame.example_id, "example_id": frame.example_id}
    )
    writer = SegmentWriter(root, spec, keys)
    writer.write(np.arange(n), {"answer_last": x})
    writer.finalise()
    return Segment(root), frame


def fit_artifact(segment: Segment, frame: pd.DataFrame, pool: np.ndarray, seed: int = 0):  # type: ignore[no-untyped-def]
    config = ProtocolConfig(outer_splits=3, inner_splits=3, C_grid=(1.0,), top_k=1, seed=seed)
    result = NestedCV(segment, frame, pool, config, device="cpu").run()
    return build_artifact(result, segment, {"dataset": "toy"}, {"git": "test"})


def test_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    segment, frame = make_segment(tmp_path / "seg")
    artifact = fit_artifact(segment, frame, np.arange(200))
    saved = save_artifact(artifact, tmp_path / "artifacts")
    loaded = load_artifact(saved)
    assert loaded.artifact_id == artifact.artifact_id
    rows = np.arange(200, 300)
    np.testing.assert_allclose(loaded.score(segment, rows)[0], artifact.score(segment, rows)[0])

    payload = json.loads((saved / "probe.json").read_text(encoding="utf-8"))
    payload["threshold"] = 0.123
    (saved / "probe.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ArtifactError, match="modified"):
        load_artifact(saved)


def test_mismatched_features_are_refused(tmp_path: Path) -> None:
    segment, frame = make_segment(tmp_path / "seg")
    artifact = fit_artifact(segment, frame, np.arange(200))
    other, _ = make_segment(tmp_path / "other", manifest={**MANIFEST, "revision": "different"})
    with pytest.raises(ArtifactError, match="revision"):
        artifact.score(other, np.arange(10))


def test_only_precision_may_be_ignored_and_it_is_logged(
    tmp_path: Path, isolated_paths: Path
) -> None:
    segment, frame = make_segment(tmp_path / "seg")
    artifact = fit_artifact(segment, frame, np.arange(200))
    w8, _ = make_segment(
        tmp_path / "w8", manifest={**MANIFEST, "precision": "w8", "fingerprint": "fp-w8"}
    )
    with pytest.raises(ArtifactError, match="precision"):
        artifact.score(w8, np.arange(10))
    raw, _ = artifact.score(w8, np.arange(10), ignore=("precision",))
    assert len(raw) == 10
    with pytest.raises(ArtifactError, match="Only 'precision'"):
        artifact.score(w8, np.arange(10), ignore=("revision",))

    sealed = SealedTestSet("toy", "test", None, frame, np.arange(200, 300))
    sealed.evaluate(artifact, w8, n_boot=50, ignore=("precision",))
    entry = json.loads(log_path().read_text(encoding="utf-8").splitlines()[-1])
    assert entry["ignored_fingerprint_keys"] == ["precision"]


def test_sealed_test_blocks_silent_retesting(tmp_path: Path, isolated_paths: Path) -> None:
    segment, frame = make_segment(tmp_path / "seg")
    first = fit_artifact(segment, frame, np.arange(200), seed=0)
    second = fit_artifact(segment, frame, np.arange(200), seed=1)
    sealed = SealedTestSet("toy", "test", None, frame, np.arange(200, 300))

    metrics, predictions = sealed.evaluate(first, segment, n_boot=200)
    assert metrics["auroc"] > 0.8
    assert len(predictions) == 100
    sealed.evaluate(first, segment, n_boot=200)  # same artifact again: allowed

    with pytest.raises(SealedTestError, match="allow_retest"):
        sealed.evaluate(second, segment, n_boot=200)
    metrics, _ = sealed.evaluate(second, segment, allow_retest=True, note="documented", n_boot=200)
    assert metrics["retest"] is True

    entries = [json.loads(line) for line in log_path().read_text(encoding="utf-8").splitlines()]
    assert [e["retest"] for e in entries] == [False, False, True]
    assert entries[-1]["note"] == "documented"


def test_polarity_guard_stops_but_always_logs(tmp_path: Path, isolated_paths: Path) -> None:
    segment, frame = make_segment(tmp_path / "seg")
    artifact = fit_artifact(segment, frame, np.arange(200))
    flipped = frame.assign(label=1 - frame["label"])  # the probe now scores far below chance
    sealed = SealedTestSet("toy", "test", None, flipped, np.arange(200, 300))

    with pytest.raises(PolarityError):
        sealed.evaluate(artifact, segment, note="confirmatory", n_boot=200)
    entries = [json.loads(line) for line in log_path().read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1  # the stopped look is still on the record
    assert entries[0]["note"] == "confirmatory [stopped by the polarity guard]"
    assert entries[0]["auroc"] < 0.4

    metrics, _ = sealed.evaluate(
        artifact, segment, note="transfer", check_polarity=False, n_boot=200
    )
    assert metrics["auroc"] < 0.4  # a below-chance transfer result is reported, not refused
    entries = [json.loads(line) for line in log_path().read_text(encoding="utf-8").splitlines()]
    assert entries[-1]["note"] == "transfer"
