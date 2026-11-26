from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from daimonion.evaluation.compare import (
    compare_detectors,
    lynx_scores,
    non_inferiority_family,
    transfer_family,
)
from daimonion.evaluation.metrics import auroc
from daimonion.evaluation.stats import (
    grouped_bootstrap,
    grouped_p_at_most,
    holm,
    paired_grouped_bootstrap,
    paired_grouped_test,
    paired_non_inferiority_p,
)

pytestmark = pytest.mark.unit


def data(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    groups = np.array([f"g{i // 3}" for i in range(n)], dtype=object)
    good = labels + rng.normal(0, 0.5, n)
    weak = labels + rng.normal(0, 3.0, n)
    return labels, groups, {"good": good, "weak": weak, "good_copy": good.copy()}


def test_holm_matches_a_worked_example() -> None:
    # Sorted: 0.005 <= 0.05/4 reject; 0.01 <= 0.05/3 reject; 0.03 > 0.05/2 stop.
    reject, adjusted = holm([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    assert reject == [True, False, False, True]
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_paired_test_p_values_behave() -> None:
    labels, groups, s = data()
    _, p_same = paired_grouped_test(auroc, labels, s["good"], s["good_copy"], groups, n_boot=400)
    assert p_same == 1.0
    interval, p_better = paired_grouped_test(
        auroc, labels, s["good"], s["weak"], groups, n_boot=400
    )
    assert p_better < 0.01
    assert interval.low > 0
    _, p_reversed = paired_grouped_test(auroc, labels, s["weak"], s["good"], groups, n_boot=400)
    assert p_reversed == p_better  # two-sided: direction does not change p


def test_test_and_interval_share_the_same_resamples() -> None:
    labels, groups, s = data()
    interval, _ = paired_grouped_test(auroc, labels, s["good"], s["weak"], groups, n_boot=300)
    reference = paired_grouped_bootstrap(auroc, labels, s["good"], s["weak"], groups, n_boot=300)
    assert (interval.low, interval.high) == pytest.approx((reference.low, reference.high))


def test_non_inferiority_p_values_behave() -> None:
    labels, groups, s = data()
    # The same detector is certainly not worse by 0.05 or more.
    assert paired_non_inferiority_p(
        auroc, labels, s["good"], s["good_copy"], groups, delta=0.05, n_boot=400
    ) == pytest.approx(1 / 401)
    # A much weaker detector is worse by more than 0.05.
    worse = paired_non_inferiority_p(
        auroc, labels, s["weak"], s["good"], groups, delta=0.05, n_boot=400
    )
    assert worse > 0.9


def test_non_inferiority_family_applies_holm() -> None:
    results = {
        name: {"non_inferiority": {"p_value": p, "difference": 0.0, "two_sided_95": (0.0, 0.0)}}
        for name, p in (("a", 0.01), ("b", 0.04), ("c", 0.03))
    }
    family = non_inferiority_family(results, alpha=0.05)
    # Sorted: 0.01 <= 0.05/3 reject; 0.03 > 0.05/2 stop.
    assert [family["tests"][n]["non_inferior"] for n in "abc"] == [True, False, False]


def test_chance_p_values_behave() -> None:
    labels, groups, s = data()
    assert grouped_p_at_most(auroc, labels, s["good"], groups, 0.5, n_boot=400) == pytest.approx(
        1 / 401
    )
    noise = np.random.default_rng(9).random(len(labels))
    assert grouped_p_at_most(auroc, labels, noise, groups, 0.5, n_boot=400) > 0.05
    # Same resamples as grouped_bootstrap: the p-value is consistent with its interval.
    interval = grouped_bootstrap(auroc, labels, s["weak"], groups, n_boot=400)
    p = grouped_p_at_most(auroc, labels, s["weak"], groups, interval.low, n_boot=400)
    assert p == pytest.approx(0.025, abs=0.01)


def test_transfer_family_applies_holm_and_retained_share() -> None:
    cells = [
        {"train": "A", "test": "B", "auroc": 0.75, "p_at_most_chance": 0.001},
        {"train": "A", "test": "C", "auroc": 0.52, "p_at_most_chance": 0.30},
    ]
    family = transfer_family(cells, {"B": 0.90}, alpha=0.05)
    first, second = family["cells"]
    assert first["transfers"]
    assert not second["transfers"]
    assert first["retained_share"] == pytest.approx((0.75 - 0.5) / (0.90 - 0.5))
    assert second["retained_share"] is None  # no in-domain estimate for C


def test_lynx_policy_fills_from_verdicts_and_excludes_unparseable() -> None:
    judgements = pd.DataFrame(
        {
            "example_id": ["a", "b", "c", "d"],
            "p_fail": [0.7, np.nan, np.nan, np.nan],
            "verdict": ["FAIL", "FAIL", "PASS", "UNPARSEABLE"],
        }
    )
    scores, excluded = lynx_scores(judgements)
    assert scores.to_dict() == {"a": 0.7, "b": 1.0, "c": 0.0}
    assert excluded == ["d"]


def test_detectors_are_compared_on_identical_items_with_holm() -> None:
    labels, groups, s = data()
    frame = pd.DataFrame(
        {
            "example_id": [f"e{i}" for i in range(len(labels))],
            "label": labels,
            "group_key": groups,
            "answerable": np.arange(len(labels)) % 2 == 0,
        }
    )
    scores = {name: pd.Series(v, index=frame.example_id) for name, v in s.items()}
    scores["weak"] = scores["weak"].drop("e5")  # one item a detector did not score
    result = compare_detectors(
        frame,
        scores,
        [("good", "weak"), ("good", "good_copy")],
        "answerable=True",
        n_boot=300,
    )
    assert result["n_items"] == len(labels) - 1
    assert result["n_excluded_not_scored_by_every_detector"] == 1
    assert set(result["strata"]) == {"all", "answerable=False", "answerable=True"}
    tests = {t["contrast"]: t for t in result["primary"]["tests"]}
    assert tests["good - weak"]["decision"] == "good better"
    assert tests["good - good_copy"]["decision"] == "no detectable difference"
    assert tests["good - weak"]["p_holm"] >= tests["good - weak"]["p_two_sided"]
    stratum = result["strata"]["answerable=True"]
    assert stratum["n"] + result["strata"]["answerable=False"]["n"] == result["n_items"]
    assert set(stratum["contrasts"]) == {"good - weak", "good - good_copy", "weak - good_copy"}


def test_unknown_detector_in_a_primary_contrast_is_rejected() -> None:
    labels, groups, s = data(60)
    frame = pd.DataFrame(
        {"example_id": [f"e{i}" for i in range(60)], "label": labels, "group_key": groups}
    )
    scores = {"good": pd.Series(s["good"], index=frame.example_id)}
    with pytest.raises(ValueError, match="unknown detector"):
        compare_detectors(frame, scores, [("good", "nope")], "all", stratify=None, n_boot=50)
