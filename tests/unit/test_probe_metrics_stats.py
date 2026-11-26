from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from daimonion.baselines.trivial import overlap_fraction
from daimonion.evaluation.metrics import PolarityError, auroc, checked_auroc
from daimonion.evaluation.stats import grouped_bootstrap, paired_grouped_bootstrap
from daimonion.probes.linear import LogisticProbe

pytestmark = pytest.mark.unit


def synthetic(n: int = 600, d: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) * rng.uniform(0.5, 5, size=d) + rng.normal(size=d)
    w = rng.normal(size=d)
    y = (rng.random(n) < 1 / (1 + np.exp(-(X - X.mean(0)) / X.std(0) @ w))).astype(np.int64)
    return X, y


@pytest.mark.parametrize("C", [0.01, 1.0, 100.0])
def test_probe_matches_sklearn(C: float) -> None:
    X, y = synthetic()
    ours = LogisticProbe(C=C, device="cpu").fit(X, y)
    Xs = (X - X.mean(0)) / X.std(0)
    ref = LogisticRegression(C=C, tol=1e-10, max_iter=10_000).fit(Xs, y)
    assert ours.state is not None
    assert ours.state.converged
    np.testing.assert_allclose(ours.state.weight, ref.coef_[0], rtol=1e-3, atol=1e-4)
    assert abs(ours.state.bias - ref.intercept_[0]) < 1e-3
    assert abs(auroc(y, ours.predict_proba(X)) - roc_auc_score(y, ref.decision_function(Xs))) < 1e-3


@pytest.mark.parametrize("C", [0.01, 1.0])
def test_float32_probe_ranks_like_sklearn(C: float) -> None:
    import torch

    X, y = synthetic()
    ours = LogisticProbe(C=C, device="cpu", dtype=torch.float32).fit(X, y)
    Xs = (X - X.mean(0)) / X.std(0)
    ref = LogisticRegression(C=C, tol=1e-10, max_iter=10_000).fit(Xs, y)
    assert abs(auroc(y, ours.predict_proba(X)) - roc_auc_score(y, ref.decision_function(Xs))) < 1e-3
    assert np.corrcoef(ours.decision_function(X), ref.decision_function(Xs))[0, 1] > 0.9999


def test_probe_handles_constant_features_and_rejects_one_class() -> None:
    X, y = synthetic()
    X[:, 0] = 3.0
    LogisticProbe(device="cpu").fit(X, y)
    with pytest.raises(ValueError, match="both classes"):
        LogisticProbe(device="cpu").fit(X, np.zeros(len(y), dtype=np.int64))


def test_auroc_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = rng.integers(0, 5, 500).astype(float)
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_polarity_guard() -> None:
    y = np.array([0, 0, 1, 1])
    with pytest.raises(PolarityError):
        checked_auroc(y, np.array([0.9, 0.8, 0.1, 0.2]), "flipped")


def test_grouped_bootstrap_is_reproducible_and_contains_estimate() -> None:
    X, y = synthetic(n=400)
    score = X[:, 0]
    groups = np.arange(len(y)) // 4
    a = grouped_bootstrap(auroc, y, score, groups, n_boot=300, seed=3)
    b = grouped_bootstrap(auroc, y, score, groups, n_boot=300, seed=3)
    assert a == b
    assert a.low <= a.estimate <= a.high


def test_paired_bootstrap_of_identical_scores_is_zero() -> None:
    X, y = synthetic(n=300)
    interval = paired_grouped_bootstrap(auroc, y, X[:, 1], X[:, 1], np.arange(len(y)), n_boot=200)
    assert interval.estimate == interval.low == interval.high == 0.0


def test_overlap_fraction() -> None:
    assert overlap_fraction("Paris is big", "paris is a city that is big") == 1.0
    assert overlap_fraction("Berlin", "Paris") == 0.0
