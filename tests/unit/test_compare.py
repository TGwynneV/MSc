from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from daimonion.evaluation.compare import (
    align_judge,
    compare_to_baseline,
    compare_to_judge,
    tpr_at_fpr,
)
from daimonion.probes.sweep import frozen_baseline_scores

pytestmark = pytest.mark.unit


def data(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "example_id": [f"e{i}" for i in range(n)],
            "group_key": [f"g{i // 2}" for i in range(n)],
            "label": labels,
        }
    )
    judge_p = np.clip(0.5 + 0.35 * (labels - 0.5) + rng.normal(0, 0.2, n), 0, 1)
    judgements = pd.DataFrame(
        {
            "example_id": frame.example_id[::-1].to_numpy(),  # deliberately shuffled order
            "p_fail": judge_p[::-1],
            "verdict": np.where(judge_p[::-1] > 0.5, "FAIL", "PASS"),
        }
    )
    # Equal quality by construction: the judge's own scores plus negligible noise.
    probe = judge_p + rng.normal(0, 0.005, n)
    return frame, probe, judgements


def test_alignment_reorders_and_requires_every_item() -> None:
    frame, _, judgements = data()
    aligned = align_judge(frame, judgements)
    assert aligned.example_id.tolist() == frame.example_id.tolist()
    with pytest.raises(ValueError, match="no Lynx judgement"):
        align_judge(frame, judgements.iloc[1:])


def test_equal_methods_are_non_inferior_and_clearly_worse_is_not() -> None:
    frame, probe, judgements = data()
    result = compare_to_judge(frame, probe, judgements, delta=0.05, n_boot=400)
    assert result["non_inferiority"]["non_inferior"]
    assert abs(result["non_inferiority"]["difference"]) < 0.05
    rng = np.random.default_rng(3)
    weak = rng.random(len(frame))  # uninformative probe
    worse = compare_to_judge(frame, weak, judgements, delta=0.05, n_boot=400)
    assert not worse["non_inferiority"]["non_inferior"]
    assert worse["non_inferiority"]["one_sided_lower_95"] < -0.05


def test_tpr_at_fpr_respects_target() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.4, 0.5, 0.95, 0.99])
    assert tpr_at_fpr(labels, scores, 0.0) == 0.5  # above the top negative (0.9): 0.95, 0.99
    assert tpr_at_fpr(labels, scores, 0.25) == 1.0  # one false positive allowed: cut at 0.3
    assert tpr_at_fpr(labels, scores, 1.0) == 1.0


def test_better_probe_beats_baseline_and_equal_does_not() -> None:
    frame, judge_p, _ = data()
    labels = frame["label"].to_numpy()
    groups = frame["group_key"].to_numpy(dtype=object)
    rng = np.random.default_rng(5)
    weak = 0.5 + 0.1 * (labels - 0.5) + rng.normal(0, 0.3, len(labels))
    better = compare_to_baseline(labels, groups, judge_p, weak, alpha=0.025, n_boot=400)
    assert better["difference"] > 0
    assert better["difference_one_sided_lower"] > 0
    assert better["probe_auroc_one_sided_lower"] > 0.5
    same = compare_to_baseline(labels, groups, judge_p, judge_p, alpha=0.025, n_boot=400)
    assert same["difference"] == 0
    assert same["difference_one_sided_lower"] == 0


def test_one_sided_bound_matches_the_requested_level() -> None:
    frame, judge_p, _ = data()
    labels = frame["label"].to_numpy()
    groups = frame["group_key"].to_numpy(dtype=object)
    noisy = judge_p + np.random.default_rng(6).normal(0, 0.3, len(labels))
    looser = compare_to_baseline(labels, groups, judge_p, noisy, alpha=0.05, n_boot=400)
    # A one-sided 95% bound (5th percentile) is never below the two-sided 95% low (2.5th).
    assert looser["difference_one_sided_lower"] >= looser["difference_ci95"][0]
    # A one-sided 97.5% bound is exactly the two-sided 95% low.
    strict = compare_to_baseline(labels, groups, judge_p, noisy, alpha=0.025, n_boot=400)
    assert strict["difference_one_sided_lower"] == pytest.approx(strict["difference_ci95"][0])
    with pytest.raises(ValueError, match="alpha"):
        compare_to_baseline(labels, groups, judge_p, noisy, alpha=0.5)


def test_frozen_baseline_is_fitted_on_train_rows_only() -> None:
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 2, 400)
    informative = (labels + rng.normal(0, 0.5, 400)).reshape(-1, 1)
    train, test = np.arange(300, dtype=np.int64), np.arange(300, 400, dtype=np.int64)
    scores = frozen_baseline_scores({"x": informative}, labels, train, test)["x"]
    assert scores.shape == (100,)
    assert scores[labels[test] == 1].mean() > scores[labels[test] == 0].mean()
    with pytest.raises(ValueError, match="overlap"):
        frozen_baseline_scores({"x": informative}, labels, train, np.array([299, 300]))


def test_nan_judge_scores_need_an_explicit_policy() -> None:
    frame, probe, judgements = data()
    judgements.loc[0, "p_fail"] = np.nan
    with pytest.raises(ValueError, match="policy"):
        compare_to_judge(frame, probe, judgements, delta=0.05, n_boot=100)


def test_equivalence_needs_the_whole_interval_inside_the_margin() -> None:
    from daimonion.evaluation.compare import equivalence

    rng = np.random.default_rng(1)
    n = 900
    labels = rng.integers(0, 2, n)
    groups = np.array([f"g{i // 3}" for i in range(n)], dtype=object)
    good = labels + rng.normal(0, 0.6, n)
    nearly = good + rng.normal(0, 0.05, n)  # a near-copy, as a re-quantised probe would be
    poor = labels + rng.normal(0, 3.0, n)
    same = equivalence(labels, groups, good, nearly, margin=0.05, n_boot=300)
    assert same["equivalent"]
    low, high = same["difference_ci90"]
    assert -0.05 < low <= same["difference"] <= high < 0.05
    assert same["difference_ci95"][0] <= low  # the 95% interval is the wider one
    assert not equivalence(labels, groups, good, poor, margin=0.05, n_boot=300)["equivalent"]
    with pytest.raises(ValueError, match="margin"):
        equivalence(labels, groups, good, nearly, margin=0.0)
