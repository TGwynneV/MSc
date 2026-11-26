"""End-to-end test of the H5 commands: derive-answers, then compare-detectors (with Lynx)."""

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
from daimonion.generation.pipeline import NO_LABEL, answers_dataset_key, labelled_path

pytestmark = pytest.mark.unit

N = 400
KEY = answers_dataset_key("toy", "tiny")


@pytest.fixture
def labelled(isolated_paths: Path) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, N)
    labels[:10] = NO_LABEL  # abstained / borderline: must not reach the derived dataset
    frame = pd.DataFrame(
        {
            "example_id": [f"q{i}" for i in range(N)],
            "dataset": "toy",
            "split": np.where(np.arange(N) < 200, "train", "test"),
            "context": "The tower was completed in 1889.",
            "question": [f"Question {i}?" for i in range(N)],
            "answer": [f"answer {i}" for i in range(N)],
            "gold_answers": "[]",
            "answerable": np.arange(N) % 2 == 0,
            "label": labels,
            "outcome": "correct",
            "generator": "tiny",
            "group_key": [f"g{i // 4}" for i in range(N)],
            "input_key": [f"in{i}" for i in range(N)],
            "dedup_key": [f"d{i}" for i in range(N)],
            "licence": "t",
        }
    )
    path = labelled_path("tiny", "w8", "toy")
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)
    return frame


def run(args: list[str]) -> object:
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    return result


def predictions(test: pd.DataFrame, noise: float, path: Path, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    score = test["label"].to_numpy() + rng.normal(0, noise, len(test))
    pd.DataFrame(
        {"example_id": test.example_id, "label": test.label, "p_raw": 1 / (1 + np.exp(-score))}
    ).to_parquet(path, index=False)
    return path


def test_derive_then_compare_detectors_including_lynx(
    labelled: pd.DataFrame, tmp_path: Path
) -> None:
    run(["data", "derive-answers", "--model", "tiny", "--dataset", "toy", "--precision", "w8"])
    derived = pd.read_parquet(processed_path(KEY))
    assert len(derived) == N - 10  # unlabelled answers dropped
    assert set(derived["example_id"]) == set(labelled.loc[labelled.label != NO_LABEL, "example_id"])
    assert derived["answerable"].dtype == bool

    test = derived[derived.split == "test"].reset_index(drop=True)
    self_p = predictions(test, 0.4, tmp_path / "self.parquet", 1)
    reader_p = predictions(test, 2.0, tmp_path / "reader.parquet", 2)
    lynx_dir = get_paths().data / "baselines" / "lynx-8b-w8" / f"{KEY}-test"
    lynx_dir.mkdir(parents=True)
    rng = np.random.default_rng(3)
    p_fail = 1 / (1 + np.exp(-(test["label"].to_numpy() + rng.normal(0, 1.0, len(test)))))
    p_fail[0], verdict = np.nan, np.where(p_fail > 0.5, "FAIL", "PASS")
    verdict[1] = "UNPARSEABLE"
    p_fail[1] = np.nan
    pd.DataFrame({"example_id": test.example_id, "p_fail": p_fail, "verdict": verdict}).to_parquet(
        lynx_dir / "chunk_000000.parquet", index=False
    )

    args = ["compare-detectors", "--dataset", KEY, "--lynx-run", f"{KEY}-test"]
    args += ["--detector", f"S_self={self_p}", "--detector", f"R_qwen={reader_p}"]
    args += ["--primary", "S_self:R_qwen", "--primary", "S_self:J_lynx", "--n-boot", "200"]
    run(args)
    (out,) = get_paths().runs.glob(f"*-h5-{KEY}")
    result = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert result["n_items"] == len(test) - 1  # the unparseable Lynx output is excluded
    assert result["lynx_unparseable_excluded"] == [test.example_id[1]]
    assert result["primary"]["stratum"] == "answerable=True"
    decisions = {t["contrast"]: t["decision"] for t in result["primary"]["tests"]}
    assert decisions["S_self - R_qwen"] == "S_self better"
    assert set(result["strata"]["all"]["detectors"]) == {"S_self", "R_qwen", "J_lynx"}
    scores = pd.read_parquet(out / "scores.parquet")
    assert list(scores.columns) == ["example_id", "label", "S_self", "R_qwen", "J_lynx"]


def test_a_detector_that_missed_test_items_is_rejected(
    labelled: pd.DataFrame, tmp_path: Path
) -> None:
    run(["data", "derive-answers", "--model", "tiny", "--dataset", "toy", "--precision", "w8"])
    test = pd.read_parquet(processed_path(KEY)).query("split == 'test'").reset_index(drop=True)
    partial = predictions(test.iloc[1:], 0.4, tmp_path / "partial.parquet", 1)
    full = predictions(test, 0.4, tmp_path / "full.parquet", 2)
    args = ["compare-detectors", "--dataset", KEY, "--detector", f"A={partial}"]
    args += ["--detector", f"B={full}", "--primary", "A:B", "--stratify", "answerable"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert "did not score 1 test items" in result.output


def test_derived_dataset_is_not_silently_overwritten(labelled: pd.DataFrame) -> None:
    args = ["data", "derive-answers", "--model", "tiny", "--dataset", "toy", "--precision", "w8"]
    run(args)
    assert CliRunner().invoke(app, args).exit_code != 0
