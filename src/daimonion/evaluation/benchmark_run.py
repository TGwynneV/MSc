"""H2: the pre-registered block sequence and the analysis (configs/preregistration/h2_cost.yaml).

Two pairs are run, each in the order A B B A A B B A A B (5 repeats per arm):

- ``exogenous``: A = E (the exogenous probe; variants ``full`` and ``truncated``) on Llama,
  B = J (Lynx) on Lynx, both on the same RAGTruth test QA items;
- ``endogenous``: A = N (generation, ``plain`` and ``probed``) on Llama, B = J (Lynx) judging the
  same SQuAD answers.

Each arm block starts by measuring idle power. It then runs a batch-1 latency pass that times every
item, followed by one throughput pass over all items at each batch size. Every pass is preceded by
discarded warm-up items. N's latency pass alternates plain and probed item by item, so its batch-1
energy comes from separate plain and probed throughput passes. For E and J, the latency pass is
also the batch-1 throughput pass. Records are saved after every block, so an interrupted run keeps
everything already measured.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import pandas as pd
import torch

from daimonion.evaluation.benchmark import (
    BATCH_SIZES,
    BLOCK_ORDER,
    BlockRecord,
    IdleReading,
    Meter,
    cap_gpu_memory,
    measure_idle,
    measured_block,
    ratio_of_medians,
    shared_gpu_memory_gb,
)
from daimonion.logsetup import get_logger

if TYPE_CHECKING:
    from daimonion.models.loading import LoadedModel

log = get_logger(__name__)


class Arm(Protocol):
    def run(self, items: pd.DataFrame, batch_size: int) -> list[Any]: ...


@dataclass(frozen=True)
class ArmSpec:
    name: str  # "E", "J" or "N"
    model_key: str
    variants: tuple[str, ...]
    alternate_latency: bool  # N: plain and probed alternate item by item in the latency pass
    make: Callable[[LoadedModel, str], Arm]


@dataclass
class RunState:
    items: list[dict[str, Any]]
    blocks: list[BlockRecord]


def _result_fields(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return dict(result)
    return {"score": result}


def _warm_up(arm: Arm, warmup: pd.DataFrame, batch_size: int) -> None:
    arm.run(warmup, batch_size)


def run_pair(
    pair: str,
    arm_a: ArmSpec,
    arm_b: ArmSpec,
    items: pd.DataFrame,
    warmup: pd.DataFrame,
    meter: Meter,
    load: Callable[[str], LoadedModel],
    save: Callable[[RunState], None],
    repeats: int = 5,
    batch_sizes: tuple[int, ...] = BATCH_SIZES,
    idle_seconds: float = 30.0,
    order: tuple[str, ...] = BLOCK_ORDER,
    min_block_seconds: float = 10.0,
    done: frozenset[tuple[str, str, int]] = frozenset(),
) -> RunState:
    """Runs the pair's arm blocks in ``order``. ``save`` receives each finished arm block's records
    (a ``RunState`` holding that block only). Blocks listed in ``done`` as (pair, arm, repeat)
    were finished by an earlier, interrupted run and are skipped."""
    if order.count("A") != repeats or order.count("B") != repeats:
        raise ValueError("The block order must hold each arm `repeats` times")
    state = RunState([], [])
    loaded: LoadedModel | None = None
    loaded_key: str | None = None
    cap = float("nan")
    seen = {"A": 0, "B": 0}
    for slot in order:
        spec = arm_a if slot == "A" else arm_b
        repeat = seen[slot]
        seen[slot] += 1
        if (pair, spec.name, repeat) in done:
            log.info("%s: block %s repeat %d already done; skipped", pair, spec.name, repeat + 1)
            continue
        if loaded_key != spec.model_key:
            loaded = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            loaded = load(spec.model_key)
            loaded_key = spec.model_key
            cap = cap_gpu_memory()
            log.info("%s loaded; allocator capped at %.2f GB to prevent spill", spec.model_key, cap)
        assert loaded is not None
        log.info("%s: block %s (repeat %d of %d)", pair, spec.name, repeat + 1, repeats)
        block = RunState([], [])
        shared_start = shared_gpu_memory_gb()
        _run_arm_block(
            pair, spec, repeat, loaded, items, warmup, meter, batch_sizes, idle_seconds, block,
            min_block_seconds,
        )  # fmt: skip
        shared_end = shared_gpu_memory_gb()
        for record in block.blocks:
            record.memory_cap_gb = cap
            record.shared_memory_start_gb = shared_start
            record.shared_memory_end_gb = shared_end
        if shared_end - shared_start > 0.5:
            log.warning("%s %s: shared GPU memory rose by %.2f GB during the block",
                        pair, spec.name, shared_end - shared_start)  # fmt: skip
        save(block)
        state.items += block.items
        state.blocks += block.blocks
    return state


def _run_arm_block(
    pair: str,
    spec: ArmSpec,
    repeat: int,
    loaded: LoadedModel,
    items: pd.DataFrame,
    warmup: pd.DataFrame,
    meter: Meter,
    batch_sizes: tuple[int, ...],
    idle_seconds: float,
    state: RunState,
    min_block_seconds: float = 10.0,
) -> None:
    arms = {v: spec.make(loaded, v) for v in spec.variants}
    # Alternate the variants' order by repeat, so neither always runs first.
    variants = list(spec.variants) if repeat % 2 == 0 else list(reversed(spec.variants))
    idle = _wait_until_idle(meter, idle_seconds, pair, spec.name)
    idle_w = idle.watts

    # Latency pass at batch 1: every item timed separately.
    latency_groups = [variants] if spec.alternate_latency else [[v] for v in variants]
    for group in latency_groups:
        for v in group:
            _warm_up(arms[v], warmup, 1)
        name = "alternating" if spec.alternate_latency else group[0]
        record = BlockRecord(pair, spec.name, name, repeat, "latency", 1, len(items) * len(group))
        with measured_block(record, meter, idle_w):
            for row in range(len(items)):
                if row and row % 50 == 0:
                    log.info("%s %s %s: %d of %d items", pair, spec.name, name, row, len(items))
                one = items.iloc[[row]]
                for v in group:
                    t0 = time.perf_counter()
                    result = arms[v].run(one, 1)[0]
                    seconds = time.perf_counter() - t0
                    state.items.append(
                        {
                            "pair": pair,
                            "arm": spec.name,
                            "variant": v,
                            "repeat": repeat,
                            "example_id": str(one["example_id"].iloc[0]),
                            "seconds": seconds,
                            **_result_fields(result),
                        }
                    )
        state.blocks.append(record)

    # Throughput passes: all items at each batch size, one block per variant.
    sizes = batch_sizes if spec.alternate_latency else tuple(b for b in batch_sizes if b != 1)
    stopped: set[str] = set()
    for b in sizes:
        for v in variants:
            if v in stopped:
                continue
            record = BlockRecord(pair, spec.name, v, repeat, "throughput", b, len(items))
            try:
                _warm_up(arms[v], warmup, b)
                with measured_block(record, meter, idle_w):
                    # Repeat the pass until the block lasts long enough for the energy counter
                    # (pre-registered: every block lasts at least 10 s).
                    start = time.perf_counter()
                    record.passes = 0
                    while True:
                        arms[v].run(items, b)
                        record.passes += 1
                        if time.perf_counter() - start >= min_block_seconds:
                            break
                    record.n_items = record.passes * len(items)
            except torch.cuda.OutOfMemoryError:
                record.status = "oom"
                stopped.add(v)
                gc.collect()
                torch.cuda.empty_cache()
                log.warning("%s %s %s: out of memory at batch %d", pair, spec.name, v, b)
            state.blocks.append(record)

    # Contamination check after the arm block; a busy GPU before or after flags every block in it.
    after = measure_idle(meter, min(idle_seconds, 10.0)) if idle_seconds > 0 else idle
    flagged = idle.busy or after.busy
    for record in state.blocks:
        record.idle_util_pct = idle.utilisation_pct
        record.post_idle_util_pct = after.utilisation_pct
        record.flagged = flagged
    if flagged:
        log.warning(
            "%s %s repeat %d: GPU busy (idle utilisation %.0f%% before, %.0f%% after); "
            "this arm block is flagged and must be measured again",
            pair, spec.name, repeat + 1, idle.utilisation_pct, after.utilisation_pct,
        )  # fmt: skip


def _wait_until_idle(
    meter: Meter, seconds: float, pair: str, arm: str, max_wait_s: float = 600.0
) -> IdleReading:
    """Measures idle power; while the GPU is busy, waits a minute and measures again (10 min)."""
    if seconds <= 0:
        return IdleReading(0.0, 0.0)
    reading = measure_idle(meter, seconds)
    waited = 0.0
    while reading.busy and waited < max_wait_s:
        log.warning(
            "%s %s: GPU busy before the block (%.0f%% utilisation); waiting",
            pair, arm, reading.utilisation_pct,
        )  # fmt: skip
        time.sleep(60.0)
        waited += 60.0
        reading = measure_idle(meter, seconds)
    return reading


def save_block(out_dir: Path, block: RunState) -> None:
    """Writes one finished arm block as its own files under ``parts/``. The blocks file is
    written last and marks the block complete, so an interrupted run leaves no partial block."""
    first = block.blocks[0]
    stem = f"{first.pair}-{first.arm}-r{first.repeat}"
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for kind, frame in (
        ("items", pd.DataFrame(block.items)),
        ("telemetry", _samples(block)),
        ("blocks", pd.DataFrame([b.row() for b in block.blocks])),
    ):
        tmp = parts / f"{stem}.{kind}.parquet.partial"
        frame.to_parquet(tmp, index=False)
        tmp.replace(parts / f"{stem}.{kind}.parquet")


def finished_blocks(out_dir: Path) -> frozenset[tuple[str, str, int]]:
    """(pair, arm, repeat) of every complete arm block already saved in ``out_dir``."""
    done = set()
    for path in (out_dir / "parts").glob("*.blocks.parquet"):
        frame = pd.read_parquet(path)
        first = frame.iloc[0]
        done.add((str(first["pair"]), str(first["arm"]), int(first["repeat"])))
    return frozenset(done)


def load_parts(out_dir: Path, kind: str) -> pd.DataFrame:
    """Every saved block's ``items``, ``blocks`` or ``telemetry`` records, concatenated."""
    paths = sorted((out_dir / "parts").glob(f"*.{kind}.parquet"))
    if not paths:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def save_state(out_dir: Path, state: RunState) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(state.items).to_parquet(out_dir / "items.parquet", index=False)
    pd.DataFrame([b.row() for b in state.blocks]).to_parquet(
        out_dir / "blocks.parquet", index=False
    )
    _samples(state).to_parquet(out_dir / "telemetry.parquet", index=False)


def _samples(state: RunState) -> pd.DataFrame:
    samples = [
        {"pair": b.pair, "arm": b.arm, "variant": b.variant, "repeat": b.repeat,
         "pass_kind": b.pass_kind, "batch_size": b.batch_size, **s}
        for b in state.blocks
        for s in b.samples
    ]  # fmt: skip
    return pd.DataFrame(samples)


# -------------------------------------------------------------------------------- analysis


def _per_item_latency(items: pd.DataFrame, arm: str, variant: str) -> pd.Series:
    part = items[(items["arm"] == arm) & (items["variant"] == variant)]
    return part.groupby("example_id")["seconds"].mean()


def _best_batch(blocks: pd.DataFrame, arm: str, variant: str) -> int:
    ok = blocks[
        (blocks["arm"] == arm) & (blocks["variant"] == variant) & (blocks["status"] == "ok")
    ]
    ok = ok[ok["pass_kind"].isin(["throughput", "latency"])]
    complete = ok.groupby("batch_size").filter(lambda g: len(g) == ok["repeat"].nunique())
    mean = complete.groupby("batch_size")["items_per_second"].mean()
    return int(mean.index[int(mean.to_numpy().argmax())])


def _per_repeat(blocks: pd.DataFrame, arm: str, variant: str, batch: int, column: str) -> pd.Series:
    """One value per repeat for a variant at a batch size. For E and J, batch 1 comes from the
    latency pass; N's latency pass is recorded under the variant "alternating" and never matches."""
    part = blocks[
        (blocks["arm"] == arm)
        & (blocks["variant"] == variant)
        & (blocks["batch_size"] == batch)
        & (blocks["status"] == "ok")
    ]
    return part.groupby("repeat")[column].mean()


def _summary(values: pd.Series) -> dict[str, float]:
    return {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max())}


def analyse_pair(
    items: pd.DataFrame, blocks: pd.DataFrame, pair: str, n_boot: int = 5000
) -> dict[str, Any]:
    items, blocks = items[items["pair"] == pair], blocks[blocks["pair"] == pair]
    if "flagged" in blocks and blocks["flagged"].any():
        bad = blocks.loc[blocks["flagged"], ["arm", "repeat"]].drop_duplicates()
        raise ValueError(
            f"{pair}: arm blocks measured while the GPU was busy must be measured again first: "
            f"{bad.to_dict('records')}"
        )
    lynx = _per_item_latency(items, "J", "judge")
    lynx_best = _best_batch(blocks, "J", "judge")
    lynx_energy = _per_repeat(blocks, "J", "judge", lynx_best, "net_energy_per_item_j")
    lynx_thru = _per_repeat(blocks, "J", "judge", lynx_best, "items_per_second")
    lynx_gross = _per_repeat(blocks, "J", "judge", lynx_best, "gross_energy_per_item_j")
    out: dict[str, Any] = {
        "pair": pair,
        "lynx": {
            "best_batch": lynx_best,
            "latency_p50_s": float(lynx.median()),
            "latency_p95_s": float(lynx.quantile(0.95)),
        },
    }
    if pair == "exogenous":
        arms = {"full": "full", "truncated": "truncated"}
        for label, variant in arms.items():
            probe = _per_item_latency(items, "E", variant).loc[lynx.index]
            best = _best_batch(blocks, "E", variant)
            energy = _per_repeat(blocks, "E", variant, best, "net_energy_per_item_j")
            thru = _per_repeat(blocks, "E", variant, best, "items_per_second")
            latency = ratio_of_medians(probe.to_numpy(), lynx.to_numpy(), n_boot=n_boot)
            energy_ratio = energy / lynx_energy
            gross = _per_repeat(blocks, "E", variant, best, "gross_energy_per_item_j")
            out[label] = {
                "best_batch": best,
                "latency_p50_s": float(probe.median()),
                "latency_p95_s": float(probe.quantile(0.95)),
                "latency_ratio": latency.as_dict(),
                "energy_ratio": _summary(energy_ratio),
                "energy_ratio_gross": _summary(gross / lynx_gross),
                "throughput_cost_ratio": _summary(lynx_thru / thru),
                "primary_test": {
                    "latency_upper_97_5": latency.upper_one_sided,
                    "energy_bound_max_of_repeats": float(energy_ratio.max()),
                    "cheaper": bool(latency.upper_one_sided < 1 and energy_ratio.max() < 1),
                },
            }
        out["primary"] = out["full"]["primary_test"]
        return out

    # Endogenous: the cost is probed minus plain.
    both = items[(items["arm"] == "N")].pivot_table(
        index=["example_id", "repeat"], columns="variant", values="seconds"
    )
    cost = (both["probed"] - both["plain"]).groupby("example_id").mean().loc[lynx.index]
    plain = both["plain"].groupby("example_id").mean().loc[lynx.index]
    best = _best_batch(blocks, "N", "probed")
    e_probed = _per_repeat(blocks, "N", "probed", best, "net_energy_per_item_j")
    e_plain = _per_repeat(blocks, "N", "plain", best, "net_energy_per_item_j")
    energy_cost = e_probed - e_plain
    energy_ratio = energy_cost / lynx_energy
    gross_probed = _per_repeat(blocks, "N", "probed", best, "gross_energy_per_item_j")
    gross_plain = _per_repeat(blocks, "N", "plain", best, "gross_energy_per_item_j")
    latency = ratio_of_medians(cost.to_numpy(), lynx.to_numpy(), n_boot=n_boot)
    share = ratio_of_medians(cost.to_numpy(), plain.to_numpy(), n_boot=n_boot)
    out["endogenous"] = {
        "best_batch": best,
        "added_latency_p50_s": float(cost.median()),
        "plain_latency_p50_s": float(plain.median()),
        "latency_ratio": latency.as_dict(),
        "energy_ratio": _summary(energy_ratio),
        "energy_ratio_gross": _summary((gross_probed - gross_plain) / lynx_gross),
        "share_of_generation": {
            "latency": share.as_dict(),
            "energy": _summary(energy_cost / e_plain),
        },
        "primary_test": {
            "latency_upper_97_5": latency.upper_one_sided,
            "energy_bound_max_of_repeats": float(energy_ratio.max()),
            "cheaper": bool(latency.upper_one_sided < 1 and energy_ratio.max() < 1),
        },
    }
    out["primary"] = out["endogenous"]["primary_test"]
    return out


def throughput_table(blocks: pd.DataFrame) -> pd.DataFrame:
    ok = blocks[blocks["status"] == "ok"]
    return (
        ok.groupby(["pair", "arm", "variant", "batch_size"])
        .agg(
            items_per_second=("items_per_second", "mean"),
            net_energy_per_item_j=("net_energy_per_item_j", "mean"),
            peak_memory_gb=("peak_memory_gb", "max"),
            mean_power_w=("mean_power_w", "mean"),
            mean_sm_clock_mhz=("mean_sm_clock_mhz", "mean"),
            max_temp_c=("max_temp_c", "max"),
            repeats=("repeat", "nunique"),
        )
        .reset_index()
    )
