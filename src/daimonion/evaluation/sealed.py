"""Sealed test sets: evaluated once, by a frozen artifact, with every touch logged.

A test set is identified by (dataset, split, subset, model fingerprint). The first artifact
evaluated on it is recorded in ``runs/sealed_test_log.jsonl``. Evaluating a *different* artifact on
the same test set is refused unless ``allow_retest=True``, and that is logged too — so any second
look at test data is visible in the record, never silent. Re-evaluating the same artifact is
idempotent (and logged).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from daimonion.config import get_paths
from daimonion.evaluation.metrics import (
    PolarityError,
    auprc,
    brier,
    checked_auroc,
    expected_calibration_error,
    prevalence,
)
from daimonion.evaluation.metrics import auroc as auroc_metric
from daimonion.evaluation.stats import grouped_bootstrap
from daimonion.features.store import Segment
from daimonion.probes.artifact import ProbeArtifact


class SealedTestError(RuntimeError):
    pass


def log_path() -> Path:
    return get_paths().runs / "sealed_test_log.jsonl"


def _read_log() -> list[dict[str, Any]]:
    path = log_path()
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _append_log(entry: dict[str, Any]) -> None:
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


@dataclass(frozen=True)
class SealedTestSet:
    dataset: str
    split: str
    subset: str | None
    frame: pd.DataFrame
    rows: npt.NDArray[np.int64]

    def test_set_id(self, segment: Segment) -> str:
        subset = self.subset or "all"
        return f"{self.dataset}:{self.split}:{subset}:{segment.manifest.get('fingerprint')}"

    def evaluate(
        self,
        artifact: ProbeArtifact,
        segment: Segment,
        allow_retest: bool = False,
        note: str = "",
        n_boot: int = 5000,
        check_polarity: bool = True,
        ignore: tuple[str, ...] = (),
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        """Score the artifact on the sealed rows and log the evaluation.

        ``check_polarity`` (default on) stops on an AUROC below the polarity floor, which in a
        confirmatory test almost always means a flipped label convention. Transfer studies turn it
        off, because a probe scoring below chance on another dataset is a legitimate result there.
        Either way the look is logged: a stopped evaluation is recorded before the error is raised.
        ``ignore`` lets the artifact's precision differ from the features' (the quantisation
        ablation); it is recorded in the log.
        """
        artifact.check_compatible(segment, ignore)
        test_id = self.test_set_id(segment)
        previous = {e["artifact_id"] for e in _read_log() if e["test_set_id"] == test_id}
        retest = bool(previous - {artifact.artifact_id})
        if retest and not allow_retest:
            raise SealedTestError(
                f"{test_id} was already evaluated with artifact(s) "
                f"{sorted(p[:12] for p in previous)}; "
                "a different artifact requires allow_retest=True, which is recorded"
            )

        labels = self.frame["label"].to_numpy(dtype=np.int64)[self.rows]
        groups = self.frame["group_key"].to_numpy(dtype=object)[self.rows]
        raw, calibrated = artifact.score(segment, self.rows, ignore)
        if check_polarity:
            try:
                checked_auroc(labels, raw, f"sealed test {test_id}")
            except PolarityError:
                _append_log(
                    {
                        "time": datetime.now(UTC).isoformat(),
                        "test_set_id": test_id,
                        "artifact_id": artifact.artifact_id,
                        "retest": retest,
                        "allow_retest": allow_retest,
                        "note": f"{note} [stopped by the polarity guard]",
                        "auroc": auroc_metric(labels, raw),
                    }
                )
                raise
        interval = grouped_bootstrap(auroc_metric, labels, raw, groups, n_boot=n_boot)
        predicted = calibrated >= artifact.threshold
        tp = int((predicted & (labels == 1)).sum())
        fp = int((predicted & (labels == 0)).sum())
        fn = int((~predicted & (labels == 1)).sum())
        metrics: dict[str, Any] = {
            "test_set_id": test_id,
            "artifact_id": artifact.artifact_id,
            "n": len(self.rows),
            "prevalence": prevalence(labels),
            "auroc": interval.estimate,
            "auroc_low": interval.low,
            "auroc_high": interval.high,
            "auprc": auprc(labels, raw),
            "brier": brier(labels, calibrated),
            "ece": expected_calibration_error(labels, calibrated),
            "threshold": artifact.threshold,
            "tpr": tp / max(1, tp + fn),
            "fpr": fp / max(1, int((labels == 0).sum())),
            "precision": tp / max(1, tp + fp),
            "retest": retest,
        }
        _append_log(
            {
                "time": datetime.now(UTC).isoformat(),
                "test_set_id": test_id,
                "artifact_id": artifact.artifact_id,
                "retest": retest,
                "allow_retest": allow_retest,
                "note": note,
                "auroc": interval.estimate,
                **({"ignored_fingerprint_keys": list(ignore)} if ignore else {}),
            }
        )
        predictions = pd.DataFrame(
            {
                "example_id": self.frame["example_id"].to_numpy()[self.rows],
                "label": labels,
                "p_raw": raw,
                "p_calibrated": calibrated,
                "predicted": predicted.astype(int),
            }
        )
        return metrics, predictions
