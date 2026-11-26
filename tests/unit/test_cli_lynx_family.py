"""End-to-end test of `daimonion compare-lynx-family` (H1 regimes B/C)."""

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

pytestmark = pytest.mark.unit


@pytest.fixture
def toy(isolated_paths: Path) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 600
    labels = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "example_id": [f"e{i}" for i in range(n)],
            "group_key": [f"g{i // 2}" for i in range(n)],
            "label": labels,
            "subset": np.where(np.arange(n) < 300, "A", "B"),
        }
    )
    path = processed_path("toy")
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)
    judge = np.clip(0.5 + 0.35 * (labels - 0.5) + rng.normal(0, 0.2, n), 0, 1)
    lynx = get_paths().data / "baselines" / "lynx-8b-w8" / "toy-all"
    lynx.mkdir(parents=True)
    pd.DataFrame(
        {
            "example_id": frame.example_id,
            "p_fail": judge,
            "verdict": np.where(judge > 0.5, "FAIL", "PASS"),
        }
    ).to_parquet(lynx / "chunk_000000.parquet", index=False)
    return frame.assign(judge=judge)


def write_predictions(frame: pd.DataFrame, path: Path, scores: np.ndarray) -> Path:
    pd.DataFrame(
        {"example_id": frame.example_id, "label": frame.label, "p_raw": scores}
    ).to_parquet(path, index=False)
    return path


def test_family_reports_each_set_and_holm(toy: pd.DataFrame, tmp_path: Path) -> None:
    a, b = toy[toy.subset == "A"], toy[toy.subset == "B"]
    rng = np.random.default_rng(1)
    equal = write_predictions(
        a, tmp_path / "a.parquet", a.judge.to_numpy() + rng.normal(0, 0.005, len(a))
    )
    weak = write_predictions(b, tmp_path / "b.parquet", rng.random(len(b)))
    args = ["compare-lynx-family", "--dataset", "toy", "--lynx-run", "toy-all"]
    args += ["--predictions", f"A={equal}", "--predictions", f"B={weak}", "--n-boot", "300"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    (run,) = get_paths().runs.glob("*-h1-family-toy-toy-all")
    out = json.loads((run / "results.json").read_text(encoding="utf-8"))
    tests = out["family"]["tests"]
    assert tests["A"]["non_inferior"]  # equal to Lynx: non-inferior
    assert not tests["B"]["non_inferior"]  # uninformative: clearly worse
    assert out["per_test_set"]["A"]["n"] == len(a)


def test_mismatched_labels_are_rejected(toy: pd.DataFrame, tmp_path: Path) -> None:
    a = toy[toy.subset == "A"]
    flipped = write_predictions(
        a.assign(label=1 - a.label), tmp_path / "f.parquet", a.judge.to_numpy()
    )
    args = ["compare-lynx-family", "--dataset", "toy", "--lynx-run", "toy-all"]
    result = CliRunner().invoke(app, [*args, "--predictions", f"A={flipped}"])
    assert result.exit_code != 0
