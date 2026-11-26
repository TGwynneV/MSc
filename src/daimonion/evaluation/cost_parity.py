"""H2-parity, as pre-registered in configs/preregistration/h2p_cost_parity.yaml (961b785).

The H2 comparison at full (bf16) precision. An 8B model in bf16 does not fit the GPU, so each arm is
timed on copies of its model keeping only the first 8, 16 or 24 decoder layers, at bf16 and at w8.
Each item's 32-layer cost is predicted from a straight line fitted over depth. Lynx and the
endogenous arm generate exactly the token counts recorded in H2, so a shortened model does the work
the full model did; its output is meaningless and unused.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from daimonion.evaluation.benchmark import (
    BlockRecord,
    EndogenousArm,
    ExogenousArm,
    LynxArm,
    Meter,
    cap_gpu_memory,
    endogenous_fixed,
    measured_block,
    ratio_of_medians,
    shared_gpu_memory_gb,
)
from daimonion.logsetup import get_logger

if TYPE_CHECKING:
    from daimonion.models.loading import LoadedModel
    from daimonion.models.registry import ModelSpec
    from daimonion.probes.artifact import ProbeArtifact

log = get_logger(__name__)

DEPTHS = (8, 16, 24)
FULL_DEPTH = 32


# ------------------------------------------------------------------------- shortened models


def keep_first_layers(model: nn.Module, depth: int) -> nn.Module:
    """Keeps the first ``depth`` decoder layers (embeddings, final norm and head unchanged)."""
    base: Any = getattr(model, "model", model)
    layers = list(base.layers)
    if not 1 <= depth <= len(layers):
        raise ValueError(f"depth must be in [1, {len(layers)}]")
    base.layers = nn.ModuleList(layers[:depth])
    config: Any = model.config
    config.num_hidden_layers = depth
    if getattr(config, "layer_types", None):
        config.layer_types = list(config.layer_types)[:depth]
    return model


def load_shortened(
    spec: ModelSpec, precision: str, depth: int, device: str = "cuda"
) -> LoadedModel:
    """The model with only its first ``depth`` decoder layers, at bf16 or w8, on ``device``."""
    from transformers import AutoModelForCausalLM

    from daimonion.models.loading import LoadedModel, load_tokeniser
    from daimonion.models.quantise import quantise_decoder_linears

    if precision not in ("bf16", "w8"):
        raise ValueError("precision must be bf16 or w8")
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        revision=spec.revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    keep_first_layers(model, depth)
    gc.collect()
    if precision == "w8":
        quantise_decoder_linears(model, device)
    nn.Module.to(model, torch.device(device))
    model.eval()
    model.requires_grad_(False)
    resolved = getattr(model.config, "_commit_hash", None) or spec.revision
    shortened = spec.model_copy(update={"num_layers": depth})
    tokeniser = load_tokeniser(spec, revision=resolved)
    return LoadedModel(shortened, precision, model, tokeniser, resolved)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------------- runner


@dataclass
class ParityBlock(BlockRecord):
    precision: str = ""
    depth: int = 0


@dataclass(frozen=True)
class Combo:
    arm: str  # "E", "J" or "N"
    model_key: str
    precision: str
    depth: int


def combos(pair: str, depths: Sequence[int] = DEPTHS, probe_layer: int = 15) -> list[Combo]:
    """Every (arm, precision, depth) block of a pair, in a fixed order (reversed on odd repeats)."""
    out = []
    for precision in ("bf16", "w8"):
        if pair == "exogenous":
            out += [Combo("E", "llama-3.1-8b", precision, d) for d in depths]
        else:
            out += [Combo("N", "llama-3.1-8b", precision, d) for d in depths if d > probe_layer]
        out += [Combo("J", "lynx-8b", precision, d) for d in depths]
    return out


def _stem(pair: str, combo: Combo, repeat: int) -> str:
    return f"{pair}-{combo.arm}-{combo.precision}-L{combo.depth:02d}-r{repeat}"


def run_parity(
    pair: str,
    items: pd.DataFrame,
    warmup: pd.DataFrame,
    lengths: dict[str, dict[str, int]],
    probe: ProbeArtifact,
    meter: Meter,
    load: Callable[[str, str, int], LoadedModel],
    out_dir: Path,
    repeats: int = 3,
    depths: Sequence[int] = DEPTHS,
    idle_seconds: float = 30.0,
    min_block_seconds: float = 10.0,
) -> None:
    """Runs every block of a pair, saving each as it finishes; finished blocks are skipped.

    ``lengths`` maps an arm ("J" for Lynx, "N" for the endogenous arm) to each item's number of
    generated tokens in H2; the exogenous arm generates nothing.
    """
    from daimonion.evaluation.benchmark_run import _wait_until_idle

    probe_layer = int(probe.candidate.layer.lstrip("L")) - 1
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for repeat in range(repeats):
        order = combos(pair, depths, probe_layer)
        for combo in order if repeat % 2 == 0 else list(reversed(order)):
            stem = _stem(pair, combo, repeat)
            if (parts / f"{stem}.blocks.parquet").exists():
                continue
            log.info("parity %s: %s %s L%d (repeat %d)", pair, combo.arm, combo.precision,
                     combo.depth, repeat + 1)  # fmt: skip
            _release_gpu()  # nothing from the previous block may still hold GPU memory
            shared_start = shared_gpu_memory_gb()
            loaded = load(combo.model_key, combo.precision, combo.depth)
            cap = cap_gpu_memory()
            idle = _wait_until_idle(meter, idle_seconds, pair, combo.arm)
            variants = (
                ["plain", "probed"]
                if combo.arm == "N"
                else ["judge" if combo.arm == "J" else "full"]
            )
            if repeat % 2:
                variants.reverse()
            arm_lengths = lengths.get(combo.arm, {})
            item_lengths = [int(arm_lengths.get(str(i), 0)) for i in items["example_id"]]
            warm_length = int(np.median(item_lengths)) if arm_lengths else 0
            records: list[dict[str, Any]] = []
            blocks: list[ParityBlock] = []
            for variant in variants:
                timer = _timer(combo, variant, loaded, probe, probe_layer)
                timer(warmup, [warm_length] * len(warmup))  # discarded warm-up
                block = ParityBlock(pair, combo.arm, variant, repeat, "latency", 1, len(items),
                                    precision=combo.precision, depth=combo.depth)  # fmt: skip
                with measured_block(block, meter, idle.watts):
                    start = time.perf_counter()
                    block.passes = 0
                    while True:
                        seconds = timer(items, item_lengths)
                        for example_id, s in zip(items["example_id"], seconds, strict=True):
                            records.append({
                                "pair": pair, "arm": combo.arm, "variant": variant,
                                "precision": combo.precision, "depth": combo.depth,
                                "repeat": repeat, "pass": block.passes,
                                "example_id": str(example_id), "seconds": s,
                            })  # fmt: skip
                        block.passes += 1
                        if time.perf_counter() - start >= min_block_seconds:
                            break
                    block.n_items = block.passes * len(items)
                block.idle_util_pct = idle.utilisation_pct
                blocks.append(block)
            shared_end = shared_gpu_memory_gb()
            for block in blocks:
                block.memory_cap_gb = cap
                block.shared_memory_start_gb = shared_start
                block.shared_memory_end_gb = shared_end
            if shared_end - shared_start > 0.5:
                log.warning("parity %s %s: shared GPU memory rose by %.2f GB",
                            pair, stem, shared_end - shared_start)  # fmt: skip
            del loaded, timer
            _release_gpu()
            pd.DataFrame(records).to_parquet(parts / f"{stem}.items.parquet", index=False)
            pd.DataFrame([b.row() for b in blocks]).to_parquet(
                parts / f"{stem}.blocks.parquet", index=False
            )


def _release_gpu() -> None:
    """Frees every unreferenced GPU tensor and lifts the previous block's allocator cap."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(1.0)


def _timer(
    combo: Combo, variant: str, loaded: LoadedModel, probe: ProbeArtifact, probe_layer: int
) -> Callable[[pd.DataFrame, list[int]], list[float]]:
    """Seconds per item at batch 1 for an arm on a (possibly shortened) model."""
    if combo.arm == "N":
        arm_n = EndogenousArm(loaded, probe, probed=variant == "probed")
        return lambda items, lengths: endogenous_fixed(arm_n, items, lengths)

    def per_item(run: Callable[[pd.DataFrame, int], Any]) -> Callable[..., list[float]]:
        def timed(items: pd.DataFrame, lengths: list[int]) -> list[float]:
            out = []
            for row, n in zip(range(len(items)), lengths, strict=True):
                t0 = time.perf_counter()
                run(items.iloc[[row]], n)
                out.append(time.perf_counter() - t0)
            return out

        return timed

    if combo.arm == "E":
        layer = min(probe_layer, combo.depth - 1)
        arm_e = ExogenousArm(loaded, probe, truncate=False, layer=layer)
        return per_item(lambda one, _n: arm_e.run(one, 1))
    arm_j = LynxArm(loaded)
    return per_item(lambda one, n: arm_j.run_fixed(one, [n]))


# --------------------------------------------------------------------------------- analysis


def predict_full_depth(
    depths: Sequence[float], values: Sequence[float], at: float = FULL_DEPTH
) -> float:
    """The least-squares line through (depth, value), evaluated at ``at``."""
    slope, intercept = np.polyfit(np.asarray(depths, float), np.asarray(values, float), 1)
    return float(intercept + slope * at)


def per_item_times(items: pd.DataFrame) -> pd.DataFrame:
    """Median over repeats of each item's mean time over passes, per arm, variant, precision and
    depth: columns arm, variant, precision, depth, example_id, seconds."""
    keys = ["arm", "variant", "precision", "depth", "example_id"]
    mean_over_passes = items.groupby([*keys, "repeat"], as_index=False)["seconds"].mean()
    return pd.DataFrame(mean_over_passes.groupby(keys, as_index=False)["seconds"].median())


def _wide(times: pd.DataFrame, arm: str, variant: str, precision: str) -> pd.DataFrame:
    """Items x depths of median seconds for one arm, variant and precision."""
    part = times[(times["arm"] == arm) & (times["variant"] == variant)
                 & (times["precision"] == precision)]  # fmt: skip
    return part.pivot_table(index="example_id", columns="depth", values="seconds").sort_index()


def predicted_times(times: pd.DataFrame, arm: str, variant: str, precision: str) -> pd.Series:
    """Each item's 32-layer time from the line fitted over the measured depths."""
    wide = _wide(times, arm, variant, precision)
    depths = [float(c) for c in wide.columns]
    values = {
        str(i): predict_full_depth(depths, list(wide.loc[i].to_numpy(dtype=float)))
        for i in wide.index
    }
    return pd.Series(values, dtype=float)


def linearity_error(times: pd.DataFrame, arm: str, variant: str, precision: str) -> float:
    """Median relative error of the depth-16 time predicted from depths 8 and 24."""
    wide = _wide(times, arm, variant, precision)
    if not {8, 16, 24} <= set(wide.columns):
        return float("nan")
    guess = (wide[8] + wide[24]) / 2.0
    return float(((guess - wide[16]).abs() / wide[16]).median())


def _energy_table(blocks: pd.DataFrame, arm: str, variant: str, precision: str) -> pd.DataFrame:
    """Repeats x depths of net energy per item for one arm, variant and precision."""
    part = blocks[(blocks["arm"] == arm) & (blocks["variant"] == variant)
                  & (blocks["precision"] == precision)]  # fmt: skip
    return part.pivot_table(index="repeat", columns="depth", values="net_energy_per_item_j")


def _energy_per_repeat(blocks: pd.DataFrame, arm: str, variant: str, precision: str) -> pd.Series:
    """Each repeat's 32-layer energy per item from the line fitted over the measured depths."""
    table = _energy_table(blocks, arm, variant, precision)
    depths = [float(c) for c in table.columns]
    return pd.Series(
        {
            r: predict_full_depth(depths, list(table.loc[r].to_numpy(dtype=float)))
            for r in table.index
        },
        dtype=float,
    )


def _summary(values: pd.Series) -> dict[str, float]:
    return {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max())}


def analyse_parity(
    items: pd.DataFrame,
    blocks: pd.DataFrame,
    h2_items: pd.DataFrame,
    lengths: dict[str, dict[str, int]],
    n_boot: int = 5000,
) -> dict[str, Any]:
    """The pre-registered H2-parity analysis (validation, bf16 ratios, decision)."""
    if "flagged" in blocks and blocks["flagged"].any():
        raise ValueError("Blocks measured while the GPU was busy must be measured again first")
    out: dict[str, Any] = {}
    for pair in sorted(set(items["pair"])):
        it, bl = items[items["pair"] == pair], blocks[blocks["pair"] == pair]
        times = per_item_times(it)
        h2 = h2_items[h2_items["pair"] == pair]
        lynx_bf16 = predicted_times(times, "J", "judge", "bf16")
        lynx_w8 = predicted_times(times, "J", "judge", "w8")
        h2_lynx = h2[(h2["arm"] == "J")].groupby("example_id")["seconds"].mean()
        validation: dict[str, float] = {
            "lynx_w8_vs_h2_median_rel_error": float(
                ((lynx_w8 - h2_lynx.loc[lynx_w8.index]).abs() / h2_lynx.loc[lynx_w8.index]).median()
            ),
            "lynx_linearity_bf16": linearity_error(times, "J", "judge", "bf16"),
            "lynx_linearity_w8": linearity_error(times, "J", "judge", "w8"),
        }
        tokens = pd.Series(lengths[pair]).loc[lynx_bf16.index]
        lynx_energy = _energy_per_repeat(bl, "J", "judge", "bf16")
        result: dict[str, Any] = {
            "lynx": {
                "bf16_latency_p50_s": float(lynx_bf16.median()),
                "w8_latency_p50_s": float(lynx_w8.median()),
                "bf16_s_per_token": float((lynx_bf16 / tokens).median()),
                "w8_s_per_token": float((lynx_w8 / tokens).median()),
            },
            "w8_penalty": {},
        }
        for depth in sorted(set(times["depth"])):
            for arm, variant in (("J", "judge"), ("E", "full"), ("N", "plain")):
                pick = times[(times["arm"] == arm) & (times["variant"] == variant)
                             & (times["depth"] == depth)]  # fmt: skip
                if pick.empty:
                    continue
                wide = pick.pivot(index="example_id", columns="precision", values="seconds")
                if not {"bf16", "w8"} <= set(wide.columns):
                    continue
                result["w8_penalty"][f"{arm}@L{depth}"] = float(
                    (wide["w8"] / wide["bf16"]).median()
                )
        if pair == "exogenous":
            probe_bf16 = predicted_times(times, "E", "full", "bf16").loc[lynx_bf16.index]
            probe_w8 = predicted_times(times, "E", "full", "w8")
            h2_probe = (
                h2[(h2["arm"] == "E") & (h2["variant"] == "full")]
                .groupby("example_id")["seconds"]
                .mean()
            )
            validation["probe_w8_vs_h2_median_rel_error"] = float(
                ((probe_w8 - h2_probe.loc[probe_w8.index]).abs()
                 / h2_probe.loc[probe_w8.index]).median()
            )  # fmt: skip
            validation["probe_linearity_bf16"] = linearity_error(times, "E", "full", "bf16")
            validation["probe_linearity_w8"] = linearity_error(times, "E", "full", "w8")
            latency = ratio_of_medians(probe_bf16.to_numpy(), lynx_bf16.to_numpy(), n_boot=n_boot)
            energy = _energy_per_repeat(bl, "E", "full", "bf16") / lynx_energy
            result["probe"] = {"bf16_latency_p50_s": float(probe_bf16.median())}
        else:
            plain_w = _wide(times, "N", "plain", "bf16")
            probed_w = _wide(times, "N", "probed", "bf16")
            depths_n = sorted(int(c) for c in plain_w.columns)
            added = {d: probed_w[d] - plain_w[d] for d in depths_n}
            cost = pd.concat(list(added.values()), axis=1).mean(axis=1).loc[lynx_bf16.index]
            plain = predicted_times(times, "N", "plain", "bf16").loc[lynx_bf16.index]
            latency = ratio_of_medians(cost.to_numpy(), lynx_bf16.to_numpy(), n_boot=n_boot)
            share = ratio_of_medians(cost.to_numpy(), plain.to_numpy(), n_boot=n_boot)
            e_added = _energy_table(bl, "N", "probed", "bf16") - _energy_table(
                bl, "N", "plain", "bf16"
            )
            energy = e_added.mean(axis=1) / lynx_energy
            result["probe"] = {
                "added_latency_p50_s": float(cost.median()),
                "added_latency_by_depth_p50_s": {
                    f"L{d}": float(added[d].median()) for d in depths_n
                },
                "share_of_generation_latency": share.as_dict(),
            }
        valid = all(
            v <= (0.05 if "linearity" in k else 0.10)
            for k, v in validation.items()
            if not np.isnan(v)
        )
        result["validation"] = {**validation, "passed": bool(valid)}
        result["probe"]["latency_ratio_bf16"] = latency.as_dict()
        result["probe"]["energy_ratio_bf16"] = _summary(energy)
        result["primary_test"] = {
            "latency_upper_97_5": latency.upper_one_sided,
            "energy_bound_max_of_repeats": float(energy.max()),
            "cheaper": bool(latency.upper_one_sided < 1 and energy.max() < 1),
            "claim_allowed": bool(valid),
        }
        out[pair] = result
    return out
