"""Paired comparisons on identical sealed-test items.

``compare_to_baseline``: H4-style superiority of a probe over a baseline (see that function).
``compare_detectors``: H5, several detectors with Holm-corrected primary contrasts.

H1: probe vs the Lynx judge on identical items (paired, grouped, non-inferiority).

Decision rule (pre-registered): the probe is non-inferior to Lynx if the one-sided 95% lower bound
of AUROC(probe) - AUROC(Lynx), from a paired grouped bootstrap (groups resampled jointly for both
methods), exceeds -delta. The one-sided 95% bound is the 5th percentile of the bootstrap
distribution of differences.

Also reported: the probe's true-positive rate at Lynx's own operating point (Lynx's hard-label FPR),
which compares the two at equal false-alarm rates without choosing any threshold on test data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from daimonion.evaluation.metrics import auroc
from daimonion.evaluation.stats import (
    Interval,
    grouped_bootstrap,
    grouped_p_at_most,
    holm,
    paired_grouped_bootstrap,
    paired_grouped_test,
    paired_non_inferiority_p,
)


@dataclass(frozen=True)
class NonInferiority:
    delta: float
    difference: float
    one_sided_lower_95: float
    two_sided_95: tuple[float, float]
    non_inferior: bool


def align_judge(frame: pd.DataFrame, judgements: pd.DataFrame) -> pd.DataFrame:
    """Lynx judgements re-ordered to ``frame``'s example ids; every example must be judged."""
    indexed = judgements.set_index("example_id")
    missing = set(frame["example_id"]) - set(indexed.index)
    if missing:
        raise ValueError(f"{len(missing)} test examples have no Lynx judgement")
    return indexed.loc[frame["example_id"]].reset_index()


def tpr_at_fpr(
    labels: npt.NDArray[np.int64], scores: npt.NDArray[np.float64], target_fpr: float
) -> float:
    """Highest TPR the score achieves while keeping FPR <= target (the ROC curve at that FPR).

    Flag an example if its score is strictly above the (k+1)-th highest negative score, where k is
    the number of false positives the target allows; ties at the cut are never flagged, so the
    realised FPR can only be at or below the target.
    """
    negatives = np.sort(scores[labels == 0])[::-1]
    allowed = int(np.floor(target_fpr * len(negatives)))
    cut = negatives[allowed] if allowed < len(negatives) else -np.inf
    return float((scores[labels == 1] > cut).mean())


def compare_to_baseline(
    labels: npt.NDArray[np.int64],
    groups: npt.NDArray[np.object_],
    probe_scores: npt.NDArray[np.float64],
    baseline_scores: npt.NDArray[np.float64],
    alpha: float = 0.025,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Probe vs a baseline on identical items (H4-style superiority tests).

    Reports both AUROCs with two-sided 95% intervals, plus one-sided (1 - alpha) lower bounds for
    the probe's AUROC and for the paired difference AUROC(probe) - AUROC(baseline). A one-sided
    (1 - alpha) lower bound is the low end of a two-sided interval at level 2 * alpha. The same
    seed gives every bootstrap identical resamples, so all figures describe the same draws.
    """
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")

    def single(scores: npt.NDArray[np.float64], level: float) -> Interval:
        return grouped_bootstrap(
            auroc, labels, scores, groups, n_boot=n_boot, alpha=level, seed=seed
        )

    def paired(level: float) -> Interval:
        return paired_grouped_bootstrap(
            auroc,
            labels,
            probe_scores,
            baseline_scores,
            groups,
            n_boot=n_boot,
            alpha=level,
            seed=seed,
        )

    probe, probe_one = single(probe_scores, 0.05), single(probe_scores, 2 * alpha)
    base = single(baseline_scores, 0.05)
    diff, diff_one = paired(0.05), paired(2 * alpha)
    return {
        "n": len(labels),
        "prevalence": float(labels.mean()),
        "alpha_one_sided": alpha,
        "probe_auroc": probe.estimate,
        "probe_auroc_ci95": (probe.low, probe.high),
        "probe_auroc_one_sided_lower": probe_one.low,
        "baseline_auroc": base.estimate,
        "baseline_auroc_ci95": (base.low, base.high),
        "difference": diff.estimate,
        "difference_ci95": (diff.low, diff.high),
        "difference_one_sided_lower": diff_one.low,
        "n_boot": n_boot,
    }


def lynx_scores(judgements: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Lynx scores under the H5 policy: P(FAIL); where it is missing but a verdict parsed, 1.0
    for FAIL and 0.0 for PASS; unparseable answers are returned separately, to be excluded."""
    j = judgements.set_index("example_id")
    score = j["p_fail"].astype(np.float64).copy()
    missing = score.isna()
    score[missing & (j["verdict"] == "FAIL")] = 1.0
    score[missing & (j["verdict"] == "PASS")] = 0.0
    excluded = [str(i) for i in score.index[score.isna()]]
    return score.dropna(), excluded


def compare_detectors(
    frame: pd.DataFrame,
    scores: dict[str, pd.Series],
    primary: Sequence[tuple[str, str]],
    primary_stratum: str,
    stratify: str | None = "answerable",
    family_alpha: float = 0.05,
    n_boot: int = 5000,
    seed: int = 0,
    versus_chance: Sequence[str] = (),
) -> dict[str, Any]:
    """H5 / H3c: several detectors on identical items (``frame``: example_id, label, group_key and
    the stratification column; ``scores``: detector name -> score indexed by example_id).

    Every detector's AUROC per stratum, every pairwise paired difference with a two-sided p-value,
    and Holm's procedure over the ``primary`` contrasts within ``primary_stratum``. Detectors named
    in ``versus_chance`` form a separate Holm family (H3c family A): one-sided tests of
    H0: AUROC <= 0.5 within ``primary_stratum``.
    """
    names = list(scores)
    for name in versus_chance:
        if name not in scores:
            raise ValueError(f"Versus-chance test names an unknown detector: {name}")
    for a, b in primary:
        if a not in scores or b not in scores:
            raise ValueError(f"Primary contrast {a} vs {b} names an unknown detector")
    ids = frame["example_id"].to_numpy()
    common = set(ids)
    for series in scores.values():
        common &= set(series.index)
    rows = frame[frame["example_id"].isin(common)].reset_index(drop=True)
    excluded = len(frame) - len(rows)
    matrix = {n: scores[n].loc[rows["example_id"]].to_numpy(dtype=np.float64) for n in names}
    labels = rows["label"].to_numpy(dtype=np.int64)
    groups = rows["group_key"].to_numpy(dtype=object)

    masks: dict[str, npt.NDArray[np.bool_]] = {"all": np.ones(len(rows), dtype=bool)}
    if stratify is not None:
        values = rows[stratify].to_numpy()
        for value in sorted(pd.unique(values), key=str):
            masks[f"{stratify}={value}"] = values == value
    if primary_stratum not in masks:
        raise ValueError(f"Unknown primary stratum {primary_stratum!r}; have {sorted(masks)}")

    strata: dict[str, Any] = {}
    for stratum, mask in masks.items():
        y, g = labels[mask], groups[mask]
        detectors = {}
        for name in names:
            interval = grouped_bootstrap(auroc, y, matrix[name][mask], g, n_boot=n_boot, seed=seed)
            detectors[name] = {
                "auroc": interval.estimate,
                "auroc_ci95": (interval.low, interval.high),
            }
        contrasts = {}
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                diff, p = paired_grouped_test(
                    auroc, y, matrix[a][mask], matrix[b][mask], g, n_boot=n_boot, seed=seed
                )
                contrasts[f"{a} - {b}"] = {
                    "difference": diff.estimate,
                    "ci95": (diff.low, diff.high),
                    "p_two_sided": p,
                }
        strata[stratum] = {
            "n": int(mask.sum()),
            "positives": int(y.sum()),
            "detectors": detectors,
            "contrasts": contrasts,
        }

    # The primary contrasts, each computed directly in its stated direction (a - b).
    mask = masks[primary_stratum]
    y, g = labels[mask], groups[mask]
    tests = [
        paired_grouped_test(auroc, y, matrix[a][mask], matrix[b][mask], g, n_boot=n_boot, seed=seed)
        for a, b in primary
    ]
    reject, adjusted = holm([p for _, p in tests], alpha=family_alpha)
    family: list[dict[str, Any]] = []
    for (a, b), (diff, p), rejected, p_adj in zip(primary, tests, reject, adjusted, strict=True):
        better = a if diff.estimate > 0 else b
        family.append(
            {
                "contrast": f"{a} - {b}",
                "difference": diff.estimate,
                "ci95": (diff.low, diff.high),
                "p_two_sided": p,
                "p_holm": p_adj,
                "rejected": rejected,
                "decision": f"{better} better" if rejected else "no detectable difference",
            }
        )
    chance: list[dict[str, Any]] = []
    if versus_chance:
        p_values = [
            grouped_p_at_most(auroc, y, matrix[n][mask], g, 0.5, n_boot=n_boot, seed=seed)
            for n in versus_chance
        ]
        reject_c, adjusted_c = holm(p_values, alpha=family_alpha)
        for name, p_c, rejected_c, p_adj_c in zip(
            versus_chance, p_values, reject_c, adjusted_c, strict=True
        ):
            summary = strata[primary_stratum]["detectors"][name]
            chance.append(
                {
                    "detector": name,
                    "auroc": summary["auroc"],
                    "auroc_ci95": summary["auroc_ci95"],
                    "p_one_sided": p_c,
                    "p_holm": p_adj_c,
                    "rejected": rejected_c,
                    "decision": "above chance" if rejected_c else "not shown above chance",
                }
            )
    return {
        "n_items": len(rows),
        "n_excluded_not_scored_by_every_detector": excluded,
        "detectors": names,
        "versus_chance": {
            "stratum": primary_stratum,
            "family_alpha": family_alpha,
            "null": "AUROC <= 0.5 (one-sided)",
            "tests": chance,
        },
        "primary": {"stratum": primary_stratum, "family_alpha": family_alpha, "tests": family},
        "strata": strata,
        "n_boot": n_boot,
    }


def transfer_family(
    cells: Sequence[dict[str, Any]], in_domain: dict[str, float], alpha: float = 0.05
) -> dict[str, Any]:
    """H3a: Holm across the cells' one-sided p-values (H0: AUROC <= 0.5), plus each cell's
    retained share of the target's in-domain signal, (AUROC - 0.5) / (in-domain AUROC - 0.5)."""
    reject, adjusted = holm([float(c["p_at_most_chance"]) for c in cells], alpha=alpha)
    out = []
    for cell, transfers, p_adj in zip(cells, reject, adjusted, strict=True):
        target = in_domain.get(str(cell["test"]))
        retained = (
            None if target is None or target <= 0.5 else (cell["auroc"] - 0.5) / (target - 0.5)
        )
        out.append({**cell, "p_holm": p_adj, "transfers": transfers, "retained_share": retained})
    return {"family_alpha": alpha, "n_cells": len(out), "in_domain": in_domain, "cells": out}


def non_inferiority_family(
    results: dict[str, dict[str, Any]], alpha: float = 0.05
) -> dict[str, Any]:
    """Holm across several ``compare_to_judge`` non-inferiority tests (one-sided, family alpha)."""
    names = list(results)
    p_values = [float(results[n]["non_inferiority"]["p_value"]) for n in names]
    reject, adjusted = holm(p_values, alpha=alpha)
    return {
        "family_alpha": alpha,
        "tests": {
            name: {
                "difference": results[name]["non_inferiority"]["difference"],
                "two_sided_95": results[name]["non_inferiority"]["two_sided_95"],
                "p_non_inferior": p,
                "p_holm": p_adj,
                "non_inferior": rejected,
            }
            for name, p, p_adj, rejected in zip(names, p_values, adjusted, reject, strict=True)
        },
    }


def compare_to_judge(
    frame: pd.DataFrame,
    probe_scores: npt.NDArray[np.float64],
    judgements: pd.DataFrame,
    delta: float,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    judge = align_judge(frame, judgements)
    if judge["p_fail"].isna().any():
        raise ValueError("Judge scores contain NaN; decide an unparseable-output policy first")
    labels = frame["label"].to_numpy(dtype=np.int64)
    groups = frame["group_key"].to_numpy(dtype=object)
    judge_scores = judge["p_fail"].to_numpy(dtype=np.float64)

    probe_ci = grouped_bootstrap(auroc, labels, probe_scores, groups, n_boot=n_boot, seed=seed)
    judge_ci = grouped_bootstrap(auroc, labels, judge_scores, groups, n_boot=n_boot, seed=seed)
    two_sided = paired_grouped_bootstrap(
        auroc, labels, probe_scores, judge_scores, groups, n_boot=n_boot, alpha=0.05, seed=seed
    )
    one_sided = paired_grouped_bootstrap(
        auroc, labels, probe_scores, judge_scores, groups, n_boot=n_boot, alpha=0.10, seed=seed
    )
    decision = NonInferiority(
        delta=delta,
        difference=two_sided.estimate,
        one_sided_lower_95=one_sided.low,
        two_sided_95=(two_sided.low, two_sided.high),
        non_inferior=one_sided.low > -delta,
    )
    p_non_inferior = paired_non_inferiority_p(
        auroc, labels, probe_scores, judge_scores, groups, delta, n_boot=n_boot, seed=seed
    )
    judge_fail = (judge["verdict"] == "FAIL").to_numpy()
    judge_fpr = float(judge_fail[labels == 0].mean())
    judge_tpr = float(judge_fail[labels == 1].mean())
    return {
        "n": len(frame),
        "prevalence": float(labels.mean()),
        "probe_auroc": probe_ci.estimate,
        "probe_auroc_ci": (probe_ci.low, probe_ci.high),
        "judge_auroc": judge_ci.estimate,
        "judge_auroc_ci": (judge_ci.low, judge_ci.high),
        "non_inferiority": {**decision.__dict__, "p_value": p_non_inferior},
        "judge_hard_label": {"tpr": judge_tpr, "fpr": judge_fpr},
        "probe_tpr_at_judge_fpr": tpr_at_fpr(labels, probe_scores, judge_fpr),
        "n_boot": n_boot,
    }


def equivalence(
    labels: npt.NDArray[np.int64],
    groups: npt.NDArray[np.object_],
    a_scores: npt.NDArray[np.float64],
    b_scores: npt.NDArray[np.float64],
    margin: float,
    alpha: float = 0.05,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Two one-sided tests on AUROC(a) - AUROC(b), paired over the same resampled groups.

    Each one-sided test at level alpha rejects when the matching end of the two-sided
    (1 - 2 alpha) interval lies inside the margin, so the two are judged equivalent when the whole
    (1 - 2 alpha) interval lies within (-margin, +margin).
    """
    if not 0 < alpha < 0.5 or margin <= 0:
        raise ValueError("alpha must be in (0, 0.5) and margin positive")

    def single(scores: npt.NDArray[np.float64]) -> Interval:
        return grouped_bootstrap(auroc, labels, scores, groups, n_boot=n_boot, seed=seed)

    def paired(level: float) -> Interval:
        return paired_grouped_bootstrap(
            auroc, labels, a_scores, b_scores, groups, n_boot=n_boot, alpha=level, seed=seed
        )

    a, b = single(a_scores), single(b_scores)
    tost, ci95 = paired(2 * alpha), paired(0.05)
    return {
        "n": len(labels),
        "prevalence": float(labels.mean()),
        "a_auroc": a.estimate,
        "a_auroc_ci95": (a.low, a.high),
        "b_auroc": b.estimate,
        "b_auroc_ci95": (b.low, b.high),
        "difference": tost.estimate,
        "difference_ci95": (ci95.low, ci95.high),
        f"difference_ci{round(100 * (1 - 2 * alpha))}": (tost.low, tost.high),
        "margin": margin,
        "alpha_each_one_sided": alpha,
        "equivalent": bool(-margin < tost.low and tost.high < margin),
        "n_boot": n_boot,
    }
