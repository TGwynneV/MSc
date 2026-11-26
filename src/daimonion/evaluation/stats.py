"""Grouped (cluster) bootstrap confidence intervals.

Examples sharing a group (e.g. the six answers to one RAGTruth source) are not independent, so
resampling individual examples would understate uncertainty. We resample whole groups instead.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Metric = Callable[[npt.NDArray[np.int64], npt.NDArray[np.float64]], float]


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n_boot: int
    n_valid: int

    def __str__(self) -> str:
        return f"{self.estimate:.3f} [{self.low:.3f}, {self.high:.3f}]"


def _group_members(groups: npt.ArrayLike) -> list[npt.NDArray[np.int64]]:
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.flatnonzero(np.diff(inverse[order])) + 1
    return [part.astype(np.int64) for part in np.split(order, boundaries)]


def _resample(
    members: list[npt.NDArray[np.int64]], rng: np.random.Generator
) -> npt.NDArray[np.int64]:
    chosen = rng.integers(0, len(members), size=len(members))
    return np.concatenate([members[i] for i in chosen])


def _bootstrap_values(
    metric: Metric,
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    groups: npt.ArrayLike,
    n_boot: int,
    seed: int,
) -> tuple[float, npt.NDArray[np.float64]]:
    """Point value of the metric and its grouped-bootstrap distribution."""
    labels = np.asarray(y, dtype=np.int64)
    scores = np.asarray(score, dtype=np.float64)
    members = _group_members(groups)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = _resample(members, rng)
        if labels[idx].min() == labels[idx].max():
            continue
        values.append(metric(labels[idx], scores[idx]))
    if len(values) < 0.9 * n_boot:
        raise ValueError(
            "Too many single-class bootstrap resamples; the data are too small or skewed"
        )
    return metric(labels, scores), np.asarray(values, dtype=np.float64)


def grouped_bootstrap(
    metric: Metric,
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    groups: npt.ArrayLike,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    point, values = _bootstrap_values(metric, y, score, groups, n_boot, seed)
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return Interval(point, float(low), float(high), n_boot, len(values))


def grouped_p_at_most(
    metric: Metric,
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    groups: npt.ArrayLike,
    threshold: float,
    n_boot: int = 5000,
    seed: int = 0,
) -> float:
    """One-sided p-value for H0: metric <= threshold (e.g. AUROC no better than chance, 0.5).

    The share of grouped-bootstrap values at or below the threshold, with the +1 correction
    (k + 1) / (n + 1). The same seed gives the same resamples as ``grouped_bootstrap``.
    """
    _, values = _bootstrap_values(metric, y, score, groups, n_boot, seed)
    return (int((values <= threshold).sum()) + 1) / (len(values) + 1)


def _paired_differences(
    metric: Metric,
    y: npt.ArrayLike,
    score_a: npt.ArrayLike,
    score_b: npt.ArrayLike,
    groups: npt.ArrayLike,
    n_boot: int,
    seed: int,
) -> tuple[float, npt.NDArray[np.float64]]:
    """Point difference metric(a) - metric(b) and its paired grouped-bootstrap distribution."""
    labels = np.asarray(y, dtype=np.int64)
    a = np.asarray(score_a, dtype=np.float64)
    b = np.asarray(score_b, dtype=np.float64)
    members = _group_members(groups)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = _resample(members, rng)
        if labels[idx].min() == labels[idx].max():
            continue
        diffs.append(metric(labels[idx], a[idx]) - metric(labels[idx], b[idx]))
    if len(diffs) < 0.9 * n_boot:
        raise ValueError("Too many single-class bootstrap resamples")
    point = metric(labels, a) - metric(labels, b)
    return point, np.asarray(diffs, dtype=np.float64)


def paired_grouped_bootstrap(
    metric: Metric,
    y: npt.ArrayLike,
    score_a: npt.ArrayLike,
    score_b: npt.ArrayLike,
    groups: npt.ArrayLike,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    """CI for metric(a) - metric(b), resampling the same groups for both methods."""
    point, diffs = _paired_differences(metric, y, score_a, score_b, groups, n_boot, seed)
    low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return Interval(point, float(low), float(high), n_boot, len(diffs))


def paired_grouped_test(
    metric: Metric,
    y: npt.ArrayLike,
    score_a: npt.ArrayLike,
    score_b: npt.ArrayLike,
    groups: npt.ArrayLike,
    n_boot: int = 5000,
    seed: int = 0,
) -> tuple[Interval, float]:
    """Two-sided paired test of metric(a) - metric(b): (95% interval, p-value).

    p = 2 x min(share of resampled differences <= 0, share >= 0), each share with the standard
    +1 correction, (k + 1) / (n + 1), so that no p-value is exactly zero; capped at 1.
    """
    point, diffs = _paired_differences(metric, y, score_a, score_b, groups, n_boot, seed)
    low, high = np.quantile(diffs, [0.025, 0.975])
    n = len(diffs)
    below = (int((diffs <= 0).sum()) + 1) / (n + 1)
    above = (int((diffs >= 0).sum()) + 1) / (n + 1)
    p_value = min(1.0, 2 * min(below, above))
    return Interval(point, float(low), float(high), n_boot, n), p_value


def paired_non_inferiority_p(
    metric: Metric,
    y: npt.ArrayLike,
    score_a: npt.ArrayLike,
    score_b: npt.ArrayLike,
    groups: npt.ArrayLike,
    delta: float,
    n_boot: int = 5000,
    seed: int = 0,
) -> float:
    """One-sided p-value for H0: metric(a) - metric(b) <= -delta (a is worse by delta or more).

    The share of paired grouped-bootstrap differences at or below -delta, with the +1 correction
    (k + 1) / (n + 1). The same seed gives the same resamples as ``paired_grouped_bootstrap``.
    """
    _, diffs = _paired_differences(metric, y, score_a, score_b, groups, n_boot, seed)
    return (int((diffs <= -delta).sum()) + 1) / (len(diffs) + 1)


def holm(p_values: Sequence[float], alpha: float = 0.05) -> tuple[list[bool], list[float]]:
    """Holm's step-down procedure: (reject, adjusted p-values), family-wise error rate alpha.

    Hypotheses are tested from the smallest p-value up; the k-th smallest (k = 0, 1, ...) is
    rejected if p <= alpha / (m - k) and every smaller one was rejected.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    reject = [False] * m
    running, still_rejecting = 0.0, True
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p_values[i]))
        adjusted[i] = running
        still_rejecting = still_rejecting and p_values[i] <= alpha / (m - k)
        reject[i] = still_rejecting
    return reject, adjusted
