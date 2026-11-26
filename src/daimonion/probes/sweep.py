"""Per-layer, per-position probe sweep with grouped cross-validation (descriptive analysis).

For every (position, layer), a probe is trained on K-1 grouped folds and scored on the held-out
fold, giving out-of-fold probabilities for every row of the training pool; AUROC is then computed
with a grouped-bootstrap confidence interval. Baselines are scored on exactly the same folds.

This is the M1 "where is the signal?" analysis. It uses only the training pool; sealed test sets
are evaluated once, later, with a frozen probe chosen by nested cross-validation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.linear_model import LogisticRegression

from daimonion.data.splits import Fold
from daimonion.evaluation.metrics import POLARITY_FLOOR, PolarityError, auprc
from daimonion.evaluation.metrics import auroc as auroc_metric
from daimonion.evaluation.stats import grouped_bootstrap
from daimonion.features.store import Segment
from daimonion.logsetup import get_logger
from daimonion.probes.linear import LogisticProbe

log = get_logger(__name__)


@dataclass(frozen=True)
class SweepResult:
    table: pd.DataFrame
    oof: pd.DataFrame


def _score(
    name: str,
    labels: npt.NDArray[np.int64],
    oof: npt.NDArray[np.float64],
    pool: npt.NDArray[np.int64],
    groups: npt.NDArray[np.object_],
    n_boot: int,
) -> dict[str, float | str | int]:
    y, s = labels[pool], oof[pool]
    interval = grouped_bootstrap(auroc_metric, y, s, groups[pool], n_boot=n_boot)
    below_floor = interval.estimate < POLARITY_FLOOR
    if below_floor:
        log.warning(
            "%s: AUROC %.3f below %.1f (noise or a polarity issue)",
            name,
            interval.estimate,
            POLARITY_FLOOR,
        )
    return {
        "auroc": interval.estimate,
        "auroc_low": interval.low,
        "auroc_high": interval.high,
        "auprc": auprc(y, s),
        "prevalence": float(y.mean()),
        "n": len(pool),
        "below_polarity_floor": int(below_floor),
    }


def check_sweep_polarity(table: pd.DataFrame, what: str) -> None:
    """A systematic label/score flip drags the whole sweep below chance; noise does not.

    Individual layers may dip below the floor by chance (especially answer-blind positions and small
    samples), so they are only flagged. A median below 0.45 across the sweep indicates a real flip.
    """
    median = float(table["auroc"].median())
    if median < 0.45:
        raise PolarityError(f"{what}: median AUROC {median:.3f} < 0.45; check label polarity")


def _row(
    kind: str, position: str, layer: str, scores: dict[str, float | str | int]
) -> dict[str, float | str | int]:
    row: dict[str, float | str | int] = {"kind": kind, "position": position, "layer": layer}
    row.update(scores)
    return row


def _pool(folds: Sequence[Fold]) -> npt.NDArray[np.int64]:
    return np.sort(np.concatenate([f.test for f in folds]))


def probe_sweep(
    segment: Segment,
    frame: pd.DataFrame,
    folds: Sequence[Fold],
    C: float = 1.0,
    n_boot: int = 1000,
    positions: Sequence[str] | None = None,
) -> SweepResult:
    """``frame`` must be row-aligned with ``segment.keys`` (same order, same length)."""
    if not frame["example_id"].reset_index(drop=True).equals(segment.keys["example_id"]):
        raise ValueError("frame is not row-aligned with the segment")
    labels = frame["label"].to_numpy(dtype=np.int64)
    groups = frame["group_key"].to_numpy(dtype=object)
    pool = _pool(folds)
    rows: list[dict[str, float | str | int]] = []
    oof_columns: dict[str, npt.NDArray[np.float64]] = {}
    for position in positions or segment.positions:
        for layer in segment.layers:
            features = np.asarray(segment.load(position, layer), dtype=np.float32)
            oof = np.full(len(frame), np.nan)
            for fold in folds:
                probe = LogisticProbe(C=C).fit(features[fold.train], labels[fold.train])
                oof[fold.test] = probe.predict_proba(features[fold.test])
            name = f"{position}/{layer}"
            scores = _score(name, labels, oof, pool, groups, n_boot)
            rows.append(_row("probe", position, layer, scores))
            oof_columns[name] = oof[pool]
            log.info("%s AUROC %.3f", name, rows[-1]["auroc"])
    oof_frame = pd.DataFrame(
        {"example_id": frame["example_id"].to_numpy()[pool], "label": labels[pool]}
    )
    oof_frame = pd.concat([oof_frame, pd.DataFrame(oof_columns)], axis=1)
    table = pd.DataFrame(rows)
    check_sweep_polarity(table, "probe sweep")
    return SweepResult(table, oof_frame)


def frozen_baseline_scores(
    features: dict[str, npt.NDArray[np.float64]],
    labels: npt.NDArray[np.int64],
    train_rows: npt.NDArray[np.int64],
    test_rows: npt.NDArray[np.int64],
) -> dict[str, npt.NDArray[np.float64]]:
    """Each baseline fitted once on the training pool, then scored on the test rows.

    The sealed-test counterpart of ``baseline_scores`` (same model, same features), so a probe
    and a baseline face the test set under identical rules: fitted only on training data.
    """
    if np.intersect1d(train_rows, test_rows).size:
        raise ValueError("train and test rows overlap")
    scores = {}
    for name, X in features.items():
        model = LogisticRegression(max_iter=2000).fit(X[train_rows], labels[train_rows])
        scores[name] = model.predict_proba(X[test_rows])[:, 1]
    return scores


def transferred_baseline_scores(
    train_x: npt.NDArray[np.float64],
    train_y: npt.NDArray[np.int64],
    test_x: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """A baseline fitted on one dataset's training pool and scored, frozen, on another dataset.

    The same model as ``frozen_baseline_scores``; only the source of the test rows differs (H3c).
    """
    model = LogisticRegression(max_iter=2000).fit(train_x, train_y)
    scores: npt.NDArray[np.float64] = model.predict_proba(test_x)[:, 1]
    return scores


def baseline_scores(
    features: dict[str, npt.NDArray[np.float64]],
    frame: pd.DataFrame,
    folds: Sequence[Fold],
    n_boot: int = 1000,
) -> pd.DataFrame:
    labels = frame["label"].to_numpy(dtype=np.int64)
    groups = frame["group_key"].to_numpy(dtype=object)
    pool = _pool(folds)
    rows: list[dict[str, float | str | int]] = []
    for name, X in features.items():
        oof = np.full(len(frame), np.nan)
        for fold in folds:
            model = LogisticRegression(max_iter=2000).fit(X[fold.train], labels[fold.train])
            oof[fold.test] = model.predict_proba(X[fold.test])[:, 1]
        scores = _score(f"baseline:{name}", labels, oof, pool, groups, n_boot)
        rows.append(_row("baseline", name, "-", scores))
    return pd.DataFrame(rows)
