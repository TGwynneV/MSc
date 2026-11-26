"""H2 benchmark: item selection, energy accounting, the block sequence and the analysis."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from daimonion.evaluation.benchmark import (
    BlockRecord,
    measure_idle_power,
    measured_block,
    ratio_of_medians,
    select_ragtruth_items,
    select_squad_items,
)
from daimonion.evaluation.benchmark_run import (
    ArmSpec,
    analyse_pair,
    finished_blocks,
    load_parts,
    run_pair,
    save_block,
)

pytestmark = pytest.mark.unit


class FakeMeter:
    """Energy rises at a fixed power whenever it is read; telemetry is constant."""

    def __init__(self, watts: float = 50.0) -> None:
        self.watts = watts
        self.t = 0.0

    def energy_mj(self) -> float:
        import time

        return time.perf_counter() * self.watts * 1000.0

    def sample(self) -> dict[str, float]:
        return {"power_w": self.watts, "temp_c": 40.0, "sm_clock_mhz": 2000.0,
                "mem_clock_mhz": 10000.0, "util_pct": 90.0}  # fmt: skip


def test_ragtruth_items_are_test_qa_stratified_by_length_with_disjoint_warm_up() -> None:
    n = 900
    frame = pd.DataFrame(
        {
            "example_id": [f"r{i}" for i in range(n + 50)],
            "split": ["test"] * n + ["train"] * 50,
            "subset": ["QA"] * n + ["QA"] * 50,
            "context": ["x" * (i + 1) for i in range(n + 50)],
            "question": "q",
            "answer": "a",
        }
    )
    measured, warmup = select_ragtruth_items(frame, 300, 20, seed=0)
    assert len(measured) == 300
    assert len(warmup) == 20
    assert set(measured["split"]) == {"test"}
    assert not set(measured["example_id"]) & set(warmup["example_id"])
    lengths = measured["context"].str.len()
    assert ((lengths <= 300).sum(), (lengths > 600).sum()) == (100, 100)  # 100 per tertile
    again, _ = select_ragtruth_items(frame, 300, 20, seed=0)
    assert list(again["example_id"]) == list(measured["example_id"])


def test_squad_items_are_half_answerable() -> None:
    frame = pd.DataFrame(
        {
            "example_id": [f"s{i}" for i in range(1000)],
            "split": "test",
            "answerable": np.arange(1000) % 3 == 0,
        }
    )
    measured, warmup = select_squad_items(frame, 300, 20, seed=0)
    assert measured["answerable"].sum() == 150
    assert not set(measured["example_id"]) & set(warmup["example_id"])


def test_energy_is_net_of_idle_power() -> None:
    meter = FakeMeter(watts=50.0)
    idle = measure_idle_power(meter, 0.05)
    assert idle == pytest.approx(50.0, rel=1e-3)
    record = BlockRecord("p", "E", "full", 0, "throughput", 4, 10)
    with measured_block(record, meter, idle_w=20.0, interval=0.01):
        import time

        time.sleep(0.05)
    assert record.energy_j == pytest.approx(50.0 * record.seconds, rel=1e-3)
    assert record.net_energy_j == pytest.approx(30.0 * record.seconds, rel=1e-3)
    assert record.samples
    assert record.mean_power_w == 50.0
    assert record.row()["net_energy_per_item_j"] == pytest.approx(record.net_energy_j / 10)


def test_ratio_of_medians_and_its_bounds() -> None:
    rng = np.random.default_rng(0)
    lynx = rng.normal(5.0, 0.5, 300)
    probe = rng.normal(0.25, 0.02, 300)
    ratio = ratio_of_medians(probe, lynx, n_boot=2000)
    assert ratio.estimate == pytest.approx(np.median(probe) / np.median(lynx))
    assert ratio.low < ratio.estimate < ratio.high < 1
    # A one-sided 97.5% upper bound is the top of the two-sided 95% interval.
    assert ratio.upper_one_sided == pytest.approx(ratio.high)


class FakeArm:
    def __init__(self, kind: str, variant: str, oom_at: int | None, calls: list[Any]) -> None:
        self.kind, self.variant, self.oom_at, self.calls = kind, variant, oom_at, calls

    def run(self, items: pd.DataFrame, batch_size: int) -> list[Any]:
        import torch

        self.calls.append((self.kind, self.variant, len(items), batch_size))
        if self.oom_at is not None and batch_size >= self.oom_at and len(items) > 2:
            raise torch.cuda.OutOfMemoryError("fake")
        if self.kind == "J":
            return [{"p_fail": 0.5, "verdict": "PASS"} for _ in range(len(items))]
        if self.kind == "N":
            return [{"n_generated": 3, "stopped": True} for _ in range(len(items))]
        return [0.5] * len(items)


def test_the_block_sequence_loads_each_model_only_when_it_changes(tmp_path: Path) -> None:
    items = pd.DataFrame({"example_id": [f"i{k}" for k in range(6)]})
    warmup = pd.DataFrame({"example_id": [f"w{k}" for k in range(2)]})
    calls: list[Any] = []
    loads: list[str] = []
    a = ArmSpec("N", "llama", ("plain", "probed"), True, lambda _l, v: FakeArm("N", v, None, calls))
    b = ArmSpec("J", "lynx", ("judge",), False, lambda _l, v: FakeArm("J", v, 8, calls))

    def load(key: str) -> Any:
        loads.append(key)
        return SimpleNamespace(key=key)

    state = run_pair(
        "endogenous", a, b, items, warmup, FakeMeter(), load,
        lambda s: save_block(tmp_path, s), repeats=5, batch_sizes=(1, 4, 8),
        idle_seconds=0.0, min_block_seconds=0.0,
    )  # fmt: skip
    assert loads == ["llama", "lynx", "llama", "lynx", "llama", "lynx"]  # A B B A A B B A A B
    frame = pd.DataFrame(state.items)
    # N's latency pass alternates plain and probed for every item; J times every item once.
    n_items = frame[frame["arm"] == "N"]
    assert len(n_items) == 5 * 6 * 2
    assert set(n_items.groupby(["repeat", "example_id"]).size()) == {2}
    assert len(frame[frame["arm"] == "J"]) == 5 * 6
    blocks = load_parts(tmp_path, "blocks")
    assert len(load_parts(tmp_path, "items")) == len(frame)  # every block saved as it finished
    n_thru = blocks[(blocks["arm"] == "N") & (blocks["pass_kind"] == "throughput")]
    assert sorted(set(n_thru["batch_size"])) == [1, 4, 8]  # N measures batch 1 separately
    j = blocks[blocks["arm"] == "J"]
    assert set(j.loc[j["pass_kind"] == "latency", "batch_size"]) == {1}
    assert set(j.loc[j["status"] == "oom", "batch_size"]) == {8}  # recorded, not fatal
    assert len(finished_blocks(tmp_path)) == 10


def test_a_resumed_run_skips_finished_blocks(tmp_path: Path) -> None:
    items = pd.DataFrame({"example_id": [f"i{k}" for k in range(3)]})
    warmup = pd.DataFrame({"example_id": ["w0"]})
    calls: list[Any] = []
    a = ArmSpec("E", "llama", ("full",), False, lambda _l, v: FakeArm("E", v, None, calls))
    b = ArmSpec("J", "lynx", ("judge",), False, lambda _l, v: FakeArm("J", v, None, calls))
    kwargs: dict[str, Any] = {"repeats": 5, "batch_sizes": (1, 4), "idle_seconds": 0.0,
                              "min_block_seconds": 0.0}  # fmt: skip
    save = lambda s: save_block(tmp_path, s)  # noqa: E731
    order = ("A", "B", "B", "A", "A", "B", "B", "A", "A", "B")
    first = run_pair("exogenous", a, b, items, warmup, FakeMeter(), lambda k: k, save,
                     order=order, **kwargs)  # fmt: skip
    done = finished_blocks(tmp_path)
    assert len(done) == 10
    again = run_pair("exogenous", a, b, items, warmup, FakeMeter(), lambda k: k, save,
                     done=done, **kwargs)  # fmt: skip
    assert again.items == []  # nothing measured twice
    assert len(load_parts(tmp_path, "items")) == len(first.items)


def test_short_throughput_blocks_repeat_until_the_minimum_length(tmp_path: Path) -> None:
    import time

    class Slow:
        def run(self, items: pd.DataFrame, batch_size: int) -> list[Any]:
            time.sleep(0.01)
            return [0.5] * len(items)

    items = pd.DataFrame({"example_id": ["i0", "i1"]})
    a = ArmSpec("E", "m", ("full",), False, lambda _l, _v: Slow())
    b = ArmSpec("J", "m", ("judge",), False, lambda _l, _v: Slow())
    state = run_pair("exogenous", a, b, items, items, FakeMeter(), lambda k: k,
                     lambda s: None, repeats=1, batch_sizes=(1, 2), idle_seconds=0.0,
                     order=("A", "B"), min_block_seconds=0.1)  # fmt: skip
    thru = [r for r in state.blocks if r.pass_kind == "throughput"]
    assert all(r.seconds >= 0.1 for r in thru)
    assert all(r.passes > 1 for r in thru)
    assert all(r.n_items == r.passes * len(items) for r in thru)


def _blocks(rows: list[tuple[str, str, int, int, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"pair": p, "arm": a, "variant": v, "repeat": r, "pass_kind": "throughput",
             "batch_size": b, "status": "ok", "items_per_second": ips,
             "net_energy_per_item_j": e, "gross_energy_per_item_j": 2 * e}
            for (a, v, b, r, ips, e), p in ((row, "x") for row in rows)
        ]
    )  # fmt: skip


def test_endogenous_cost_is_probed_minus_plain_against_lynx() -> None:
    ids = [f"i{k}" for k in range(50)]
    rows = []
    for r in range(3):
        for i in ids:
            for arm, variant, seconds in (
                ("N", "plain", 1.0),
                ("N", "probed", 1.01),
                ("J", "judge", 5.0),
            ):
                rows.append(
                    {"pair": "x", "arm": arm, "variant": variant, "repeat": r,
                     "example_id": i, "seconds": seconds}
                )  # fmt: skip
    items = pd.DataFrame(rows).assign(pair="endogenous")
    block_rows = []
    for r in range(3):
        block_rows += [
            ("N", "plain", 1, r, 1.0, 10.0), ("N", "probed", 1, r, 0.99, 10.1),
            ("N", "plain", 8, r, 6.0, 4.0), ("N", "probed", 8, r, 5.9, 4.05),
            ("J", "judge", 1, r, 0.2, 100.0), ("J", "judge", 8, r, 1.0, 40.0),
        ]  # fmt: skip
    blocks = _blocks(block_rows).assign(pair="endogenous")
    out = analyse_pair(items, blocks, "endogenous", n_boot=500)
    endo = out["endogenous"]
    assert endo["best_batch"] == 8
    assert out["lynx"]["best_batch"] == 8
    assert endo["latency_ratio"]["estimate"] == pytest.approx(0.01 / 5.0)
    assert endo["energy_ratio"]["mean"] == pytest.approx(0.05 / 40.0)
    assert endo["share_of_generation"]["latency"]["estimate"] == pytest.approx(0.01)
    assert endo["energy_ratio_gross"]["mean"] == pytest.approx(0.1 / 80.0)
    assert out["primary"]["cheaper"] is True


class UtilisationMeter(FakeMeter):
    def __init__(self, util: float) -> None:
        super().__init__()
        self.util = util

    def sample(self) -> dict[str, float]:
        return {**super().sample(), "util_pct": self.util}


def test_idle_utilisation_separates_the_desktop_from_a_competing_job() -> None:
    from daimonion.evaluation.benchmark import measure_idle

    assert not measure_idle(UtilisationMeter(4.0), 0.05, interval=0.01).busy
    assert measure_idle(UtilisationMeter(85.0), 0.05, interval=0.01).busy


def test_a_busy_gpu_flags_the_arm_block_and_the_analysis_refuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import daimonion.evaluation.benchmark_run as runner

    waits: list[float] = []
    real_sleep = runner.time.sleep
    monkeypatch.setattr(runner.time, "sleep", lambda s: waits.append(s) or real_sleep(min(s, 0.01)))
    items = pd.DataFrame({"example_id": ["i0", "i1"]})
    calls: list[Any] = []
    a = ArmSpec("E", "m", ("full",), False, lambda _l, v: FakeArm("E", v, None, calls))
    b = ArmSpec("J", "m", ("judge",), False, lambda _l, v: FakeArm("J", v, None, calls))
    state = run_pair("exogenous", a, b, items, items, UtilisationMeter(85.0), lambda k: k,
                     lambda s: save_block(tmp_path, s), repeats=1, batch_sizes=(1,),
                     idle_seconds=0.02, order=("A", "B"), min_block_seconds=0.0)  # fmt: skip
    assert 60.0 in waits  # it waited for the GPU to become idle before giving up
    assert all(r.flagged for r in state.blocks)
    with pytest.raises(ValueError, match="must be measured again"):
        analyse_pair(
            load_parts(tmp_path, "items"), load_parts(tmp_path, "blocks"), "exogenous", n_boot=10
        )
