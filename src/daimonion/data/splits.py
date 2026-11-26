"""Leakage-safe data splits.

Every split in the study is built here, and every split is *checked* here: a train/test pair is
rejected if any group, any identical (document, question, answer) triple, or any identical
(document, question) input appears on both sides. Checks run on every construction, not only in
tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

IntArray = npt.NDArray[np.int64]
_KEY_COLUMNS = ("group_key", "dedup_key", "input_key")


class LeakageError(ValueError):
    pass


@dataclass(frozen=True)
class Fold:
    """Row positions (into the frame the fold was built from) for one train/test split."""

    name: str
    train: IntArray
    test: IntArray


def check_disjoint(frame: pd.DataFrame, fold: Fold) -> None:
    if len(np.intersect1d(fold.train, fold.test)) > 0:
        raise LeakageError(f"{fold.name}: rows appear in both train and test")
    for column in _KEY_COLUMNS:
        if column not in frame.columns:
            continue
        values = frame[column].to_numpy()
        shared = set(values[fold.train]) & set(values[fold.test])
        if shared:
            raise LeakageError(f"{fold.name}: {len(shared)} {column} value(s) on both sides")


def grouped_kfold(
    frame: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 0,
    rows: IntArray | None = None,
    stratify: Sequence[str] = ("label",),
) -> list[Fold]:
    """Stratified, grouped K-fold over ``rows`` (default: all rows).

    Grouping uses the union of ``group_key`` and ``input_key`` so that examples sharing a group *or*
    an identical input are always kept together.
    """
    rows = np.arange(len(frame), dtype=np.int64) if rows is None else rows
    subset = frame.iloc[rows]
    groups = _merged_groups(subset)
    strata = subset[list(stratify)].astype(str).agg("|".join, axis=1).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for index, (train, test) in enumerate(splitter.split(np.zeros(len(rows)), strata, groups)):
        fold = Fold(f"fold{index}", rows[train].astype(np.int64), rows[test].astype(np.int64))
        check_disjoint(frame, fold)
        folds.append(fold)
    return folds


def official_split(frame: pd.DataFrame) -> Fold:
    fold = Fold(
        "official",
        np.flatnonzero(frame["split"].to_numpy() == "train").astype(np.int64),
        np.flatnonzero(frame["split"].to_numpy() == "test").astype(np.int64),
    )
    check_disjoint(frame, fold)
    return fold


def leave_one_generator_out(frame: pd.DataFrame) -> list[Fold]:
    """H3b: train on the other generators' official-train rows, test on one generator's test rows.

    Using the official split on both sides keeps sources disjoint as well as generators.
    """
    generators = sorted(g for g in frame["generator"].dropna().unique())
    split = frame["split"].to_numpy()
    gen = frame["generator"].to_numpy()
    folds = []
    for held_out in generators:
        fold = Fold(
            f"logo:{held_out}",
            np.flatnonzero((split == "train") & (gen != held_out)).astype(np.int64),
            np.flatnonzero((split == "test") & (gen == held_out)).astype(np.int64),
        )
        check_disjoint(frame, fold)
        folds.append(fold)
    return folds


def _merged_groups(subset: pd.DataFrame) -> npt.NDArray[np.int64]:
    """Connected components over group_key and input_key (union-find), as integer group ids."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for group, input_key in zip(subset["group_key"], subset["input_key"], strict=True):
        a, b = find("g:" + str(group)), find("i:" + str(input_key))
        if a != b:
            parent[a] = b
    roots = [find("g:" + str(g)) for g in subset["group_key"]]
    _, ids = np.unique(np.asarray(roots), return_inverse=True)
    return ids.astype(np.int64)
