from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from daimonion.data.splits import (
    Fold,
    LeakageError,
    check_disjoint,
    grouped_kfold,
    leave_one_generator_out,
    official_split,
)

pytestmark = pytest.mark.unit


def frame(n_groups: int = 40, per_group: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [
        {
            "example_id": f"e{g}-{k}",
            "group_key": f"g{g}",
            "input_key": f"in{g}",
            "dedup_key": f"d{g}-{k}",
            "label": int(rng.random() < 0.4),
            "split": "train" if g < n_groups * 0.8 else "test",
            "generator": f"gen{k}",
        }
        for g in range(n_groups)
        for k in range(per_group)
    ]
    return pd.DataFrame(rows)


def test_grouped_kfold_keeps_groups_together_and_covers_all_rows() -> None:
    data = frame()
    folds = grouped_kfold(data, n_splits=5)
    covered = np.sort(np.concatenate([f.test for f in folds]))
    assert covered.tolist() == list(range(len(data)))
    for fold in folds:
        assert not set(data.group_key.iloc[fold.train]) & set(data.group_key.iloc[fold.test])


def test_shared_input_key_merges_groups() -> None:
    data = frame()
    # Two different groups that share an identical input must never be split apart.
    data.loc[data.group_key == "g1", "input_key"] = "in0"
    for fold in grouped_kfold(data, n_splits=5):
        test_groups = set(data.group_key.iloc[fold.test])
        assert ({"g0", "g1"} <= test_groups) or not ({"g0", "g1"} & test_groups)


def test_check_disjoint_detects_duplicate_triples() -> None:
    data = frame()
    data.loc[0, "dedup_key"] = data.loc[len(data) - 1, "dedup_key"]
    fold = Fold("bad", np.array([0]), np.array([len(data) - 1]))
    with pytest.raises(LeakageError, match="dedup_key"):
        check_disjoint(data, fold)


def test_subset_rows_only() -> None:
    data = frame()
    rows = np.flatnonzero(data.split.to_numpy() == "train")
    for fold in grouped_kfold(data, n_splits=4, rows=rows):
        assert set(fold.train) | set(fold.test) <= set(rows)


def test_official_split_and_leave_one_generator_out() -> None:
    data = frame()
    official = official_split(data)
    assert (data.split.iloc[official.train] == "train").all()
    folds = leave_one_generator_out(data)
    assert [f.name for f in folds] == ["logo:gen0", "logo:gen1", "logo:gen2"]
    for fold in folds:
        held = fold.name.split(":")[1]
        assert (data.generator.iloc[fold.test] == held).all()
        assert (data.split.iloc[fold.test] == "test").all()
        assert (data.generator.iloc[fold.train] != held).all()
        assert (data.split.iloc[fold.train] == "train").all()
