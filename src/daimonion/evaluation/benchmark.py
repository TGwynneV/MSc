"""H2 cost benchmark, as pre-registered in configs/preregistration/h2_cost.yaml (73e6494).

Three arms are timed from text in to score out, each on its own items:

- ``E`` (exogenous probe): the reader reads (document, question, answer) and the frozen H1 probe
  scores the hidden state at its position and layer. ``full`` runs every layer (the primary,
  conservative measure); ``truncated`` stops after the probe's layer (secondary).
- ``J`` (Lynx): Lynx judges the same items exactly as in H1, batched by the study's own packing.
- ``N`` (endogenous probe): the generator answers a question, ``plain`` or ``probed``. The probed
  run attaches a forward hook at the probe's layer that averages the answer tokens' states as they
  are generated and applies the probe. The arm's cost is probed minus plain.

Energy comes from the GPU's total-energy counter (NVML) over each block, minus idle power x the
block's duration. GPU telemetry is sampled every 100 ms. ``Meter`` is an interface, so the
accounting is tested without a GPU.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from daimonion.logsetup import get_logger

if TYPE_CHECKING:
    from daimonion.models.loading import LoadedModel
    from daimonion.probes.artifact import ProbeArtifact

log = get_logger(__name__)

# The pre-registered block order for each pair of arms: balances drift from temperature and clocks.
BLOCK_ORDER = ("A", "B", "B", "A", "A", "B", "B", "A", "A", "B")
BATCH_SIZES = (1, 4, 8, 16, 32)


# ----------------------------------------------------------------------------------- items


def _tertile_sample(
    frame: pd.DataFrame, length: pd.Series, n: int, n_warmup: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    tertile = pd.qcut(length.rank(method="first"), 3, labels=False)
    measured: list[int] = []
    for t in range(3):
        rows = np.flatnonzero(tertile.to_numpy() == t)
        take = n // 3 + (1 if t < n % 3 else 0)
        measured += rng.choice(rows, size=take, replace=False).tolist()
    rest = np.setdiff1d(np.arange(len(frame)), measured)
    warmup = rng.choice(rest, size=n_warmup, replace=False)
    return frame.iloc[sorted(measured)], frame.iloc[warmup]


def select_ragtruth_items(
    frame: pd.DataFrame, n: int = 300, n_warmup: int = 20, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RAGTruth test QA, stratified into prompt-length tertiles (characters of document, question
    and answer); warm-up items come from outside the measured sample."""
    qa = frame[(frame["split"] == "test") & (frame["subset"] == "QA")].reset_index(drop=True)
    length = qa["context"].str.len() + qa["question"].fillna("").str.len() + qa["answer"].str.len()
    return _tertile_sample(qa, length, n, n_warmup, seed)


def select_squad_items(
    frame: pd.DataFrame, n: int = 300, n_warmup: int = 20, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SQuAD 2.0 validation questions, half answerable and half not; warm-up from the rest."""
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    measured: list[int] = []
    for i, value in enumerate((True, False)):
        rows = np.flatnonzero(test["answerable"].to_numpy() == value)
        measured += rng.choice(rows, size=n // 2 + (n % 2 if i == 0 else 0), replace=False).tolist()
    rest = np.setdiff1d(np.arange(len(test)), measured)
    warmup = rng.choice(rest, size=n_warmup, replace=False)
    return test.iloc[sorted(measured)], test.iloc[warmup]


# ------------------------------------------------------------------------------- telemetry


class Meter(Protocol):
    def energy_mj(self) -> float: ...

    def sample(self) -> dict[str, float]: ...


class NvmlMeter:
    """The GPU's cumulative energy counter and instantaneous telemetry, through NVML."""

    def __init__(self, index: int = 0) -> None:
        import pynvml

        pynvml.nvmlInit()
        self._nvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)

    def energy_mj(self) -> float:
        return float(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))

    def sample(self) -> dict[str, float]:
        n, h = self._nvml, self._handle
        return {
            "power_w": n.nvmlDeviceGetPowerUsage(h) / 1000.0,
            "temp_c": float(n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)),
            "sm_clock_mhz": float(n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)),
            "mem_clock_mhz": float(n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM)),
            "util_pct": float(n.nvmlDeviceGetUtilizationRates(h).gpu),
        }


class _Sampler(threading.Thread):
    def __init__(self, meter: Meter, interval: float) -> None:
        super().__init__(daemon=True)
        self.meter, self.interval = meter, interval
        self.samples: list[dict[str, float]] = []
        self._halt = threading.Event()

    def run(self) -> None:
        start = time.perf_counter()
        while not self._halt.is_set():
            self.samples.append({"t": time.perf_counter() - start, **self.meter.sample()})
            self._halt.wait(self.interval)

    def stop(self) -> None:
        self._halt.set()
        self.join()


def cap_gpu_memory(margin_gb: float = 0.5) -> float:
    """Caps PyTorch's allocator at the memory actually free on the GPU (minus a margin).

    On Windows, an allocation beyond dedicated memory silently spills into shared system memory,
    which is many times slower and would corrupt the timings. With the cap, PyTorch frees its
    cache, or raises out-of-memory (recorded, never fatal), instead. Returns the cap in GB.
    """
    if not torch.cuda.is_available():
        return float("nan")
    free, total = torch.cuda.mem_get_info()
    cap = torch.cuda.memory_reserved() + free - margin_gb * 2**30
    torch.cuda.set_per_process_memory_fraction(max(0.05, min(1.0, cap / total)))
    return cap / 2**30


def shared_gpu_memory_gb() -> float:
    """This process's GPU memory held in shared system memory (Windows counters; NaN elsewhere).

    A rise during a block means memory spilled out of the GPU's own memory.
    """
    import os
    import subprocess
    import sys

    if sys.platform != "win32":
        return float("nan")
    query = (
        f"(Get-Counter '\\GPU Process Memory(pid_{os.getpid()}*)\\Shared Usage' "
        "-ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum "
        "| ForEach-Object { $_.Sum }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", query],
            capture_output=True, text=True, timeout=30, check=False,
        )  # fmt: skip
        return float(out.stdout.strip() or "nan") / 2**30
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return float("nan")


def _synchronise() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# Contamination check (amendment 2026-10-20): with only the Windows desktop running, GPU
# utilisation averaged 3.8% (peak 11%) over 30 s. An idle window above this mean means something
# else is using the GPU. (NVML lists every desktop app as a GPU process on Windows, so process
# lists cannot be used.)
BUSY_UTILISATION_PCT = 20.0


@dataclass(frozen=True)
class IdleReading:
    watts: float
    utilisation_pct: float  # mean GPU utilisation over the idle window

    @property
    def busy(self) -> bool:
        return self.utilisation_pct > BUSY_UTILISATION_PCT


def measure_idle(meter: Meter, seconds: float, interval: float = 0.1) -> IdleReading:
    """Idle power (energy counter over ``seconds``) and mean utilisation, with nothing running."""
    sampler = _Sampler(meter, interval)
    _synchronise()
    sampler.start()
    e0, t0 = meter.energy_mj(), time.perf_counter()
    time.sleep(seconds)
    e1, t1 = meter.energy_mj(), time.perf_counter()
    sampler.stop()
    utilisation = [s.get("util_pct", 0.0) for s in sampler.samples]
    mean_util = float(sum(utilisation) / len(utilisation)) if utilisation else 0.0
    return IdleReading((e1 - e0) / 1000.0 / max(t1 - t0, 1e-9), mean_util)


def measure_idle_power(
    meter: Meter, seconds: float, sleep: Callable[[float], None] = time.sleep
) -> float:
    """Mean idle power in watts, from the energy counter over ``seconds`` with nothing running."""
    _synchronise()
    e0, t0 = meter.energy_mj(), time.perf_counter()
    sleep(seconds)
    e1, t1 = meter.energy_mj(), time.perf_counter()
    return (e1 - e0) / 1000.0 / (t1 - t0)


@dataclass
class BlockRecord:
    pair: str
    arm: str
    variant: str
    repeat: int
    pass_kind: str  # "latency" (batch 1, timed per item) or "throughput"
    batch_size: int
    n_items: int
    seconds: float = 0.0
    energy_j: float = 0.0
    idle_w: float = 0.0
    net_energy_j: float = 0.0
    peak_memory_gb: float = float("nan")
    mean_power_w: float = float("nan")
    mean_sm_clock_mhz: float = float("nan")
    max_temp_c: float = float("nan")
    status: str = "ok"
    passes: int = 1
    idle_util_pct: float = float("nan")  # mean GPU utilisation in the idle window before the block
    post_idle_util_pct: float = float("nan")  # the same, just after the arm block
    flagged: bool = False  # the GPU was busy before or after: discard and measure again
    memory_cap_gb: float = float("nan")  # the allocator cap in force (see cap_gpu_memory)
    shared_memory_start_gb: float = float("nan")  # spill check, at the arm block's start
    shared_memory_end_gb: float = float("nan")  # and at its end
    samples: list[dict[str, float]] = field(default_factory=list, repr=False)

    @property
    def items_per_second(self) -> float:
        return self.n_items / self.seconds if self.seconds > 0 else float("nan")

    def row(self) -> dict[str, Any]:
        out = {k: v for k, v in asdict(self).items() if k != "samples"}
        out["items_per_second"] = self.items_per_second
        out["gross_energy_per_item_j"] = (
            self.energy_j / self.n_items if self.n_items else float("nan")
        )
        out["net_energy_per_item_j"] = (
            self.net_energy_j / self.n_items if self.n_items else float("nan")
        )
        return out


@contextmanager
def measured_block(
    record: BlockRecord, meter: Meter, idle_w: float, interval: float = 0.1
) -> Iterator[BlockRecord]:
    """Times a block and fills in its energy (gross, and net of idle power) and telemetry."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sampler = _Sampler(meter, interval)
    _synchronise()
    sampler.start()
    e0, t0 = meter.energy_mj(), time.perf_counter()
    try:
        yield record
    finally:
        _synchronise()
        e1, t1 = meter.energy_mj(), time.perf_counter()
        sampler.stop()
        record.seconds = t1 - t0
        record.energy_j = (e1 - e0) / 1000.0
        record.idle_w = idle_w
        record.net_energy_j = record.energy_j - idle_w * record.seconds
        record.samples = sampler.samples
        if sampler.samples:
            frame = pd.DataFrame(sampler.samples)
            record.mean_power_w = float(frame["power_w"].mean())
            record.mean_sm_clock_mhz = float(frame["sm_clock_mhz"].mean())
            record.max_temp_c = float(frame["temp_c"].max())
        if torch.cuda.is_available():
            record.peak_memory_gb = torch.cuda.max_memory_allocated() / 2**30


# ------------------------------------------------------------------------------------ arms


class _StopForwardError(Exception):
    """Raised by a hook to end a forward pass once the probe's layer has been computed."""


def _probe_scores(artifact: ProbeArtifact, features: torch.Tensor) -> list[float]:
    from daimonion.probes.linear import LogisticProbe

    z = LogisticProbe.from_state(artifact.state).decision_function(features)
    return [float(v) for v in 1.0 / (1.0 + np.exp(-z))]


def _layer_index(artifact: ProbeArtifact) -> int:
    return int(artifact.candidate.layer.lstrip("L")) - 1  # L19 is the output of decoder layer 18


class ExogenousArm:
    """Reader forward pass + frozen probe at the ``final`` position (the H1 probe)."""

    def __init__(
        self,
        loaded: LoadedModel,
        artifact: ProbeArtifact,
        truncate: bool,
        token_budget: int = 8192,
        layer: int | None = None,
    ) -> None:
        """``layer`` (H2-parity only) overrides the probe's layer: a shortened model reads its last
        layer, which costs a pass through every layer it has; the score is then not meaningful."""
        if artifact.candidate.position != "final":
            raise ValueError("The exogenous arm expects a probe on the 'final' position")
        self.loaded, self.artifact, self.truncate = loaded, artifact, truncate
        self.token_budget = token_budget
        self.layer = _layer_index(artifact) if layer is None else layer

    def run(self, items: pd.DataFrame, batch_size: int) -> list[float]:
        from daimonion.models.encoding import encode_reader
        from daimonion.models.prompts import READER_EVALUATIVE_V1

        encoded = [
            encode_reader(
                self.loaded.tokeniser,
                self.loaded.spec,
                READER_EVALUATIVE_V1,
                str(r.context),
                None if pd.isna(r.question) else str(r.question),
                str(r.answer),
            )
            for r in items.itertuples(index=False)
        ]
        scores: list[float] = [float("nan")] * len(encoded)
        for batch in _pack_by_budget([e.n_tokens for e in encoded], batch_size, self.token_budget):
            for i, s in zip(batch, self._score([encoded[i] for i in batch]), strict=True):
                scores[i] = s
        _synchronise()
        return scores

    def _score(self, encoded: Sequence[Any]) -> list[float]:
        from daimonion.models.capture import HiddenStateCapture, decoder_layers

        width = max(e.n_tokens for e in encoded)
        pad = self.loaded.tokeniser.pad_token_id or 0
        ids = torch.full((len(encoded), width), int(pad), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, e in enumerate(encoded):
            ids[row, : e.n_tokens] = torch.tensor(e.input_ids)
            mask[row, : e.n_tokens] = 1
        device = self.loaded.device
        final = torch.tensor([[e.n_tokens - 1] for e in encoded], device=device)
        stopper = None
        with HiddenStateCapture(self.loaded.model, [self.layer]) as capture, torch.inference_mode():
            capture.set_batch(final, None)
            if self.truncate:

                def stop(*_: Any) -> None:
                    raise _StopForwardError

                stopper = decoder_layers(self.loaded.model)[self.layer].register_forward_hook(stop)
            try:
                self.loaded.model.model(input_ids=ids.to(device), attention_mask=mask.to(device))
            except _StopForwardError:
                pass
            finally:
                if stopper is not None:
                    stopper.remove()
            features = capture.result[0, :, 0]
        return _probe_scores(self.artifact, features)


def _pack_by_budget(lengths: Sequence[int], max_batch: int, token_budget: int) -> list[list[int]]:
    """Length-sorted batches of at most ``max_batch`` items and ``token_budget`` padded tokens."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        size = len(current) + 1
        if current and (size > max_batch or lengths[i] * size > token_budget):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


class LynxArm:
    """Lynx judging, exactly as in H1: the study's prompt, decoding, packing and parsing."""

    def __init__(self, loaded: LoadedModel) -> None:
        from daimonion.baselines.lynx import LynxConfig, candidate_token_ids

        self.loaded = loaded
        self.pass_ids, self.fail_ids = candidate_token_ids(loaded)
        self.base = LynxConfig()

    def run(self, items: pd.DataFrame, batch_size: int) -> list[dict[str, Any]]:
        from dataclasses import replace

        from daimonion.baselines.lynx import _pack, judge_batch

        config = replace(self.base, max_batch=batch_size)
        prompts = self.prompts(items)
        results: list[dict[str, Any]] = [{} for _ in prompts]
        for batch in _pack([len(p) for p in prompts], config):
            out = judge_batch(
                self.loaded, [prompts[i] for i in batch], config, self.pass_ids, self.fail_ids
            )
            for i, res in zip(batch, out, strict=True):
                results[i] = {k: v for k, v in res.items() if k != "raw_output"}  # no text kept
        _synchronise()
        return results

    def prompts(self, items: pd.DataFrame) -> list[list[int]]:
        """Lynx's prompt token ids per item, built as the `lynx` command builds them."""
        from daimonion.baselines.lynx import JudgeItem, build_prompt
        from daimonion.models.encoding import render_chat

        prompts = []
        for r in items.itertuples(index=False):
            # As the `lynx` command does: a dataset may name Lynx's question and document in meta.
            meta = json.loads(str(r.meta)) if "meta" in items.columns and pd.notna(r.meta) else {}
            question = meta.get("judge_question") or (
                "" if pd.isna(r.question) else str(r.question)
            )
            item = JudgeItem(
                str(r.example_id),
                str(question),
                str(meta.get("judge_document") or r.context),
                str(r.answer),
            )
            text = render_chat(self.loaded.tokeniser, self.loaded.spec, build_prompt(item))
            prompts.append(list(self.loaded.tokeniser(text, add_special_tokens=False)["input_ids"]))
        return prompts

    def run_fixed(self, items: pd.DataFrame, lengths: Sequence[int]) -> list[dict[str, Any]]:
        """H2-parity: batch 1, each item generating exactly its given number of tokens."""
        from dataclasses import replace

        from daimonion.baselines.lynx import judge_batch

        results = []
        for prompt, n in zip(self.prompts(items), lengths, strict=True):
            config = replace(self.base, max_new_tokens=int(n), max_batch=1)
            out = judge_batch(
                self.loaded, [prompt], config, self.pass_ids, self.fail_ids, min_new_tokens=int(n)
            )[0]
            results.append({k: v for k, v in out.items() if k != "raw_output"})
        _synchronise()
        return results


def generate_with_probe(
    loaded: LoadedModel,
    prompts: Sequence[Any],
    max_new_tokens: int,
    layer: int,
    artifact: ProbeArtifact,
    min_new_tokens: int | None = None,
) -> list[tuple[tuple[int, ...], bool, float]]:
    """Greedy generation with the endogenous probe attached: (answer ids, stopped, P(halluc.)).

    A forward hook on decoder layer ``layer`` keeps the state of the newest token at every decoding
    step. Step 0 processes the prompt; step s >= 1 processes answer token s - 1 (see
    ``daimonion.generation.parity``), so the answer tokens' states are steps 1..L. An answer that
    reaches ``max_new_tokens`` without stopping needs one more step for its last token's state, so
    generation runs to ``max_new_tokens + 1`` and the answer is cut back to ``max_new_tokens``. An
    empty answer gets no score (NaN), as in the study.
    """
    from daimonion.generation.generate import _cut, _left_pad, stop_token_ids
    from daimonion.models.capture import decoder_layers
    from daimonion.models.loading import hf_generate

    stops = stop_token_ids(loaded)
    pad_id = loaded.tokeniser.pad_token_id
    pad = int(pad_id) if pad_id is not None else stops[0]
    ids, mask = _left_pad(prompts, pad, loaded.device)
    steps: list[torch.Tensor] = []

    def keep(_module: Any, _args: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] == 1:  # a decoding step, not the prompt
            steps.append(hidden[:, 0].float())

    handle = decoder_layers(loaded.model)[layer].register_forward_hook(keep)
    try:
        with torch.inference_mode():
            output = hf_generate(
                loaded.model,
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens + 1,
                min_new_tokens=min_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad,
                eos_token_id=stops,
            )
    finally:
        handle.remove()
    new = output[:, ids.shape[1] :].tolist()
    states = torch.stack(steps, dim=0) if steps else None  # [steps, B, D]
    results: list[tuple[tuple[int, ...], bool, float]] = []
    rows_to_score: list[int] = []
    means: list[torch.Tensor] = []
    for row, tokens in enumerate(new):
        answer, stopped = _cut(tokens[:max_new_tokens], set(stops))
        results.append((tuple(answer), stopped, float("nan")))
        if answer and states is not None:
            rows_to_score.append(row)
            means.append(states[: len(answer), row].mean(dim=0))
    if means:
        scores = _probe_scores(artifact, torch.stack(means))
        for row, score in zip(rows_to_score, scores, strict=True):
            answer_ids, finished, _ = results[row]
            results[row] = (answer_ids, finished, score)
    return results


class EndogenousArm:
    """Self-mode generation, ``plain`` or with the endogenous probe attached (``probed``)."""

    def __init__(
        self, loaded: LoadedModel, artifact: ProbeArtifact, probed: bool, max_new_tokens: int = 64
    ) -> None:
        if artifact.candidate.position != "answer_mean":
            raise ValueError("The endogenous arm expects a probe on the 'answer_mean' position")
        self.loaded, self.artifact, self.probed = loaded, artifact, probed
        self.max_new_tokens = max_new_tokens
        self.layer = _layer_index(artifact)

    def run(self, items: pd.DataFrame, batch_size: int) -> list[dict[str, Any]]:
        from daimonion.generation.generate import GenerationConfig, generate_batch
        from daimonion.models.encoding import encode_self_prompt
        from daimonion.models.prompts import SELF_ANSWER_V1

        prompts = [
            encode_self_prompt(
                self.loaded.tokeniser,
                self.loaded.spec,
                SELF_ANSWER_V1,
                str(r.context),
                str(r.question),
            )
            for r in items.itertuples(index=False)
        ]
        results: list[dict[str, Any]] = [{} for _ in prompts]
        order = sorted(range(len(prompts)), key=lambda i: (prompts[i].n_tokens, i))
        config = GenerationConfig(max_new_tokens=self.max_new_tokens, batch_size=batch_size)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            chosen = [prompts[i] for i in batch]
            if self.probed:
                out = generate_with_probe(
                    self.loaded, chosen, self.max_new_tokens, self.layer, self.artifact
                )
                for i, (answer, stopped, score) in zip(batch, out, strict=True):
                    results[i] = {"n_generated": len(answer), "stopped": stopped, "score": score}
            else:
                for i, (answer, stopped) in zip(
                    batch, generate_batch(self.loaded, chosen, config), strict=True
                ):
                    results[i] = {"n_generated": len(answer), "stopped": stopped}
        _synchronise()
        return results


def endogenous_fixed(
    arm: EndogenousArm, items: pd.DataFrame, lengths: Sequence[int]
) -> list[float]:
    """H2-parity: batch 1, each question generating exactly ``n + 1`` tokens (its H2 answer plus
    the stop token), plain or with the probe attached as ``arm.probed`` says; returns seconds per
    item."""
    from daimonion.generation.generate import GenerationConfig, generate_batch
    from daimonion.models.encoding import encode_self_prompt
    from daimonion.models.prompts import SELF_ANSWER_V1

    seconds = []
    for r, n in zip(items.itertuples(index=False), lengths, strict=True):
        t0 = time.perf_counter()
        prompt = encode_self_prompt(
            arm.loaded.tokeniser, arm.loaded.spec, SELF_ANSWER_V1, str(r.context), str(r.question)
        )
        if arm.probed:
            generate_with_probe(
                arm.loaded, [prompt], int(n), arm.layer, arm.artifact, min_new_tokens=int(n) + 1
            )
        else:
            config = GenerationConfig(max_new_tokens=int(n) + 1, batch_size=1)
            generate_batch(arm.loaded, [prompt], config, min_new_tokens=int(n) + 1)
        _synchronise()
        seconds.append(time.perf_counter() - t0)
    return seconds


# -------------------------------------------------------------------------------- analysis


@dataclass(frozen=True)
class Ratio:
    estimate: float
    low: float  # two-sided 95%
    high: float
    upper_one_sided: float  # one-sided (1 - alpha) upper bound

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def ratio_of_medians(
    numerator: npt.ArrayLike,
    denominator: npt.ArrayLike,
    n_boot: int = 5000,
    seed: int = 0,
    one_sided_alpha: float = 0.025,
) -> Ratio:
    """median(numerator) / median(denominator) over the same items, with a bootstrap over items."""
    num = np.asarray(numerator, dtype=np.float64)
    den = np.asarray(denominator, dtype=np.float64)
    if num.shape != den.shape or num.ndim != 1:
        raise ValueError("numerator and denominator must be 1-D and item-aligned")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    boot = np.median(num[idx], axis=1) / np.median(den[idx], axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return Ratio(
        float(np.median(num) / np.median(den)),
        float(low),
        float(high),
        float(np.quantile(boot, 1 - one_sided_alpha)),
    )
