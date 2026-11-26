"""Detection metrics. Label 1 = hallucinated; a higher score means more likely hallucinated."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

POLARITY_FLOOR = 0.4


class PolarityError(ValueError):
    """An AUROC this far below 0.5 almost always means a flipped label or score convention."""


def _validate(
    y: npt.ArrayLike, score: npt.ArrayLike
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    labels = np.asarray(y, dtype=np.int64)
    scores = np.asarray(score, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("y and score must be 1-D arrays of equal length")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain non-finite values")
    if not set(np.unique(labels)) <= {0, 1}:
        raise ValueError("labels must be 0/1")
    return labels, scores


def auroc(y: npt.ArrayLike, score: npt.ArrayLike) -> float:
    """Exact AUROC via the Mann-Whitney rank statistic (ties receive average ranks)."""
    labels, scores = _validate(y, score)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both classes")
    ranks = rankdata(scores)
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def checked_auroc(y: npt.ArrayLike, score: npt.ArrayLike, what: str) -> float:
    value = auroc(y, score)
    if value < POLARITY_FLOOR:
        raise PolarityError(f"{what}: AUROC {value:.3f} < {POLARITY_FLOOR}; check label polarity")
    return value


def auprc(y: npt.ArrayLike, score: npt.ArrayLike) -> float:
    labels, scores = _validate(y, score)
    return float(average_precision_score(labels, scores))


def prevalence(y: npt.ArrayLike) -> float:
    return float(np.asarray(y, dtype=np.float64).mean())


def brier(y: npt.ArrayLike, prob: npt.ArrayLike) -> float:
    labels, probs = _validate(y, prob)
    return float(np.mean((probs - labels) ** 2))


def expected_calibration_error(y: npt.ArrayLike, prob: npt.ArrayLike, n_bins: int = 10) -> float:
    labels, probs = _validate(y, prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(probs, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(probs[mask].mean() - labels[mask].mean())
    return float(total)
