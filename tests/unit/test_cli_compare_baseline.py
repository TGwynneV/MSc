"""End-to-end test of `daimonion compare-baseline` on a small synthetic self-mode segment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from daimonion.cli import app
from daimonion.config import get_paths
from daimonion.features.store import SegmentSpec, SegmentWriter
from daimonion.generation.pipeline import labelled_path, repaired_path

pytestmark = pytest.mark.unit

N, N_TRAIN = 400, 300


@pytest.fixture
def toy(isolated_paths: Path) -> pd.DataFrame:
    """Labelled answers + a segment for model 'tiny', dataset 'toy', mode self, precision w8."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, N)
    frame = pd.DataFrame(
        {
            "example_id": [f"q{i}" for i in range(N)],
            "split": ["train"] * N_TRAIN + ["test"] * (N - N_TRAIN),
            "label": labels,
            "answerable": np.arange(N) % 2 == 0,
            "group_key": [f"g{i // 2}" for i in range(N)],
            "input_key": [f"in{i // 2}" for i in range(N)],
            "dedup_key": [f"d{i}" for i in range(N)],
            "context": ["The value is seven."] * N,
            "answer": ["seven"] * N,
        }
    )
    path = labelled_path("tiny", "w8", "toy")
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)

    manifest = {"model_key": "tiny", "segment_id": "toy-self-w8"}
    manifest |= {"template_id": "self-answer-v1", "mode": "self", "fingerprint": "fp"}
    spec = SegmentSpec(positions=("pre_answer",), layers=(0,), hidden_size=4, manifest=manifest)
    keys = pd.DataFrame({"row": np.arange(N), "example_id": frame.example_id})
    writer = SegmentWriter(
        get_paths().features / "fp" / "toy-self-w8", spec, keys.assign(feature_key=frame.example_id)
    )
    weak = labels + rng.normal(0, 1.5, N)  # the baseline's (weak) signal
    extras = pd.DataFrame(
        {"lp_mean": -weak, "lp_min": -weak, "entropy_mean": weak, "entropy_max": weak}
    )
    writer.write(np.arange(N), {"pre_answer": rng.normal(size=(1, N, 4))}, extras)
    writer.finalise()
    return frame


def predictions(frame: pd.DataFrame, path: Path, rows: slice = slice(N_TRAIN, N)) -> Path:
    test = frame.iloc[rows]
    rng = np.random.default_rng(1)
    strong = test["label"].to_numpy() + rng.normal(0, 0.3, len(test))
    out = path / "predictions.parquet"
    pd.DataFrame(
        {"example_id": test.example_id, "label": test.label, "p_raw": 1 / (1 + np.exp(-strong))}
    ).to_parquet(out, index=False)
    return out


def invoke(preds: Path, labels: str | None = None) -> object:
    args = ["compare-baseline", "--predictions", str(preds), "--model", "tiny"]
    args += ["--dataset", "toy", "--precision", "w8", "--n-boot", "200"]
    return CliRunner().invoke(app, args + (["--labels", labels] if labels else []))


def test_reports_overall_and_per_answerability_stratum(toy: pd.DataFrame, tmp_path: Path) -> None:
    result = invoke(predictions(toy, tmp_path))
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    (run,) = (tmp_path / "runs").glob("*-versus-logprob-self-tiny-toy")
    strata = json.loads((run / "comparison.json").read_text(encoding="utf-8"))["strata"]
    assert set(strata) == {"all", "answerable=False", "answerable=True"}
    assert strata["all"]["n"] == N - N_TRAIN
    assert strata["answerable=True"]["n"] + strata["answerable=False"]["n"] == N - N_TRAIN
    assert strata["all"]["probe_auroc"] > strata["all"]["baseline_auroc"]
    assert (run / "baseline_predictions.parquet").exists()


def test_refuses_training_rows_and_mismatched_labels(toy: pd.DataFrame, tmp_path: Path) -> None:
    leaky = invoke(predictions(toy, tmp_path, rows=slice(N_TRAIN - 10, N)))
    assert leaky.exit_code != 0  # type: ignore[attr-defined]
    flipped = predictions(toy, tmp_path)
    table = pd.read_parquet(flipped)
    table.assign(label=1 - table.label).to_parquet(flipped, index=False)
    assert invoke(flipped).exit_code != 0  # type: ignore[attr-defined]


def test_repaired_labels_are_used_only_when_asked(toy: pd.DataFrame, tmp_path: Path) -> None:
    repaired = toy.assign(label=np.where(np.arange(N) % 7 == 0, 1 - toy.label, toy.label))
    repaired.to_parquet(repaired_path("tiny", "w8", "toy"), index=False)
    preds = predictions(repaired, tmp_path)  # scored against the repaired labels
    assert invoke(preds).exit_code != 0  # type: ignore[attr-defined]  # primary labels differ
    result = invoke(preds, "repaired")
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    assert list((tmp_path / "runs").glob("*-versus-logprob-self-tiny-toy-repaired"))


def test_label_set_must_match_the_test_run(toy: pd.DataFrame, tmp_path: Path) -> None:
    preds = predictions(toy, tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"labels": "repaired"}), encoding="utf-8")
    result = invoke(preds)  # primary requested, but the test run scored repaired labels
    assert result.exit_code != 0  # type: ignore[attr-defined]
    assert "scored on repaired labels" in result.output  # type: ignore[attr-defined]


def test_unknown_label_set_is_rejected(toy: pd.DataFrame, tmp_path: Path) -> None:
    assert invoke(predictions(toy, tmp_path), "cleaner").exit_code != 0  # type: ignore[attr-defined]
