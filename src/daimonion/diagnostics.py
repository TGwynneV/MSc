"""Environment diagnostics: verifies the machine can run every stage of the study.

Checks are grouped by cost. The default run is fast and downloads only small config files;
``load_check`` compares a real model's w8 hidden states with a bf16 reference; ``throughput``
measures generation speed, which sets the compute budget for the Lynx baseline and self-mode
generation.
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal

from daimonion.config import get_paths
from daimonion.logsetup import get_logger
from daimonion.models.positions import SINGLE_POSITIONS, ResolvedPositions
from daimonion.models.registry import ModelSpec, Precision, all_models, get_model

if TYPE_CHECKING:
    import torch

    from daimonion.models.loading import LoadedModel

log = get_logger(__name__)

Status = Literal["pass", "warn", "fail", "skip"]
EXPECTED_CAPABILITY = (12, 0)


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


def _guard(name: str, fn: Callable[[], Check]) -> Check:
    try:
        return fn()
    except Exception as exc:  # diagnostics must report, never crash
        return Check(name, "fail", f"{type(exc).__name__}: {exc}")


def _version(package: str) -> str:
    try:
        return md.version(package)
    except md.PackageNotFoundError:
        return "not installed"


def check_python() -> Check:
    version = platform.python_version()
    ok = version.startswith("3.12.")
    return Check("python", "pass" if ok else "warn", f"{version} ({platform.platform()})")


def check_packages() -> Check:
    names = ("torch", "transformers", "bitsandbytes", "accelerate", "tokenizers", "huggingface-hub")
    return Check("packages", "pass", ", ".join(f"{n}={_version(n)}" for n in names))


def check_cuda() -> Check:
    import torch

    if not torch.cuda.is_available():
        return Check("cuda", "fail", f"torch {torch.__version__} reports no CUDA device")
    props = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    arch_list = torch.cuda.get_arch_list()
    sm = f"sm_{capability[0]}{capability[1]}"
    detail = (
        f"{props.name}, capability {capability}, {props.total_memory / 2**30:.1f} GiB, "
        f"torch CUDA {torch.version.cuda}, kernels for {sm}: {sm in arch_list}"
    )
    if sm not in arch_list:
        return Check("cuda", "fail", detail + " — this torch build has no kernels for the GPU")
    status: Status = "pass" if capability == EXPECTED_CAPABILITY else "warn"
    return Check("cuda", status, detail)


def check_driver() -> Check:
    import pynvml

    pynvml.nvmlInit()
    try:
        driver = pynvml.nvmlSystemGetDriverVersion()
        cuda = pynvml.nvmlSystemGetCudaDriverVersion_v2()
        return Check(
            "driver", "pass", f"driver {driver}, max CUDA {cuda // 1000}.{cuda % 1000 // 10}"
        )
    finally:
        pynvml.nvmlShutdown()


def check_bf16() -> Check:
    import torch

    if not torch.cuda.is_bf16_supported():
        return Check("bf16", "fail", "GPU reports no bf16 support")
    gen = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(1024, 1024, device="cuda", generator=gen)
    b = torch.randn(1024, 1024, device="cuda", generator=gen)
    reference = a @ b
    result = (a.bfloat16() @ b.bfloat16()).float()
    rel_err = ((result - reference).norm() / reference.norm()).item()
    finite = bool(torch.isfinite(result).all())
    ok = finite and rel_err < 1e-2
    return Check(
        "bf16", "pass" if ok else "fail", f"matmul rel. error {rel_err:.2e}, finite={finite}"
    )


def check_int8_kernel() -> Check:
    """Run a bitsandbytes LLM.int8 linear layer against an fp16 reference (no model download)."""
    import bitsandbytes as bnb
    import torch

    linear8bit = bnb.nn.Linear8bitLt  # type: ignore[attr-defined]
    torch.manual_seed(0)
    reference = torch.nn.Linear(1024, 1024, bias=False).half().cuda()
    quantised = linear8bit(1024, 1024, bias=False, has_fp16_weights=False, threshold=6.0)
    quantised.load_state_dict(reference.state_dict())
    quantised = quantised.cuda()
    x = torch.randn(16, 1024, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        expected = reference(x).float()
        actual = quantised(x).float()
    rel_err = ((actual - expected).norm() / expected.norm()).item()
    finite = bool(torch.isfinite(actual).all())
    ok = finite and rel_err < 5e-2
    return Check(
        "int8-kernel",
        "pass" if ok else "fail",
        f"bitsandbytes {bnb.__version__}: rel. error vs fp16 {rel_err:.2e}, finite={finite}",
    )


def check_storage() -> Check:
    import os

    paths = get_paths()
    paths.ensure()
    hub = os.environ.get("HF_HUB_CACHE", "(HF default)")
    free_gb = shutil.disk_usage(paths.data).free / 1e9
    status: Status = "pass" if free_gb > 150 else "warn"
    return Check("storage", status, f"data={paths.data}, hf-hub={hub}, free={free_gb:.0f} GB")


def check_hf_login() -> Check:
    from huggingface_hub import HfApi, get_token

    if get_token() is None:
        return Check("hf-login", "fail", "no token found — run `uv run hf auth login`")
    user = HfApi().whoami().get("name", "?")
    return Check("hf-login", "pass", f"logged in as {user}")


def check_model_access(spec: ModelSpec) -> Check:
    """Resolve the revision, verify access to gated weights, and validate architecture dims."""
    import json

    from huggingface_hub import HfApi, hf_hub_download

    name = f"model:{spec.key}"
    info = HfApi().model_info(spec.hf_id, revision=spec.revision)
    config_path = hf_hub_download(spec.hf_id, "config.json", revision=info.sha)
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    dims = (config.get("hidden_size"), config.get("num_hidden_layers"))
    if dims != (spec.hidden_size, spec.num_layers):
        return Check(
            name, "fail", f"config dims {dims} != registry {(spec.hidden_size, spec.num_layers)}"
        )
    if not spec.is_pinned:
        return Check(
            name,
            "warn",
            f"accessible; pin revision to {info.sha} in configs/models/{spec.key}.yaml",
        )
    if info.sha != spec.revision:
        return Check(name, "fail", f"pinned {spec.revision} but hub resolved {info.sha}")
    return Check(name, "pass", f"accessible, pinned at {spec.revision[:12]}")


# A fixed reader-mode example, so the check can be judged at the positions the probes read.
_FIDELITY_DOCUMENT = "The cat sat on the mat because it was warm. The dog slept by the door."
_FIDELITY_QUESTION = "Why did the cat sit on the mat?"
_FIDELITY_ANSWER = "Because the mat was warm."


def _hidden_state_at(loaded: LoadedModel, layer: int) -> tuple[torch.Tensor, ResolvedPositions]:
    """One layer's states ``[tokens x hidden]`` (fp32, CPU) for the fixed reader example."""
    import torch

    from daimonion.models.encoding import encode_reader
    from daimonion.models.positions import resolve
    from daimonion.models.prompts import READER_EVALUATIVE_V1

    encoded = encode_reader(
        loaded.tokeniser,
        loaded.spec,
        READER_EVALUATIVE_V1,
        _FIDELITY_DOCUMENT,
        _FIDELITY_QUESTION,
        _FIDELITY_ANSWER,
    )
    input_ids = torch.tensor([encoded.input_ids], device=loaded.device)
    with torch.no_grad():
        out = loaded.model.model(input_ids=input_ids, output_hidden_states=True)
    states: torch.Tensor = out.hidden_states[layer + 1][0].float().cpu()
    return states, resolve(encoded)


def position_cosines(
    reference: torch.Tensor, other: torch.Tensor, positions: ResolvedPositions
) -> dict[str, float]:
    """Cosine similarity of two ``[tokens x hidden]`` state matrices at each probe position."""
    import torch

    vectors = {name: positions.single(name) for name in SINGLE_POSITIONS}
    result: dict[str, float] = {
        name: torch.nn.functional.cosine_similarity(reference[i], other[i], dim=0).item()
        for name, i in vectors.items()
    }
    span = slice(positions.mean_start, positions.mean_end)
    result["answer_mean"] = torch.nn.functional.cosine_similarity(
        reference[span].mean(dim=0), other[span].mean(dim=0), dim=0
    ).item()
    return result


def check_w8_fidelity(model_key: str = "llama-3.1-8b") -> Check:
    """Compare mid-layer hidden states at w8 (GPU) with a bf16 reference (CPU).

    Judged at the four positions the probes read (pre_answer, answer_last, answer_mean, final); the
    minimum over every token is reported alongside. The bf16 reference runs on the CPU because an
    8B model in bf16 leaves no working memory on a 16 GB GPU; one short example takes seconds there.
    """
    import torch

    from daimonion.models.loading import load_model, release_gpu_memory

    spec = get_model(model_key)
    layer = spec.num_layers // 2
    reference = load_model(spec, "bf16", device="cpu")
    ref_states, positions = _hidden_state_at(reference, layer)
    del reference

    quantised = load_model(spec, "w8")
    torch.cuda.reset_peak_memory_stats()
    q_states, _ = _hidden_state_at(quantised, layer)
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    del quantised
    release_gpu_memory()

    at_positions = position_cosines(ref_states, q_states, positions)
    every_token = torch.nn.functional.cosine_similarity(ref_states, q_states, dim=-1)
    finite = bool(torch.isfinite(q_states).all())
    worst = min(at_positions.values())
    ok = finite and worst > 0.98
    shown = ", ".join(f"{name} {value:.4f}" for name, value in at_positions.items())
    return Check(
        f"w8-fidelity:{model_key}",
        "pass" if ok else "fail",
        f"layer {layer}, probe positions: {shown}; "
        f"every token: min {every_token.min().item():.4f}, mean {every_token.mean().item():.4f}; "
        f"finite={finite}, w8 peak {peak_gb:.1f} GiB",
    )


def measure_generation_throughput(
    model_key: str,
    precision: Precision | None = None,
    new_tokens: int = 128,
    batch_sizes: tuple[int, ...] = (1, 8, 16, 32),
) -> Check:
    """Greedy-generation tokens/s at several batch sizes (after warm-up), with peak memory."""
    import torch

    from daimonion.models.encoding import render_chat
    from daimonion.models.loading import hf_generate, load_model, release_gpu_memory

    spec = get_model(model_key)
    loaded = load_model(spec, precision or spec.default_precision)
    tok = loaded.tokeniser
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    prompt = render_chat(tok, spec, "Explain in detail how rainbows form.")
    results: list[str] = []
    for batch_size in batch_sizes:
        torch.cuda.reset_peak_memory_stats()
        batch = tok(
            [prompt] * batch_size, return_tensors="pt", add_special_tokens=False, padding=True
        )
        batch = batch.to(loaded.device)
        kwargs = {
            "max_new_tokens": new_tokens,
            "min_new_tokens": new_tokens,
            "do_sample": False,
            "pad_token_id": tok.pad_token_id,
        }
        with torch.no_grad():
            hf_generate(
                loaded.model, **batch, **{**kwargs, "max_new_tokens": 8, "min_new_tokens": 8}
            )
            torch.cuda.synchronize()
            start = time.perf_counter()
            hf_generate(loaded.model, **batch, **kwargs)
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
        results.append(
            f"batch {batch_size}: {batch_size * new_tokens / elapsed:.1f} tok/s "
            f"(peak {peak:.1f} GiB)"
        )
    del loaded
    release_gpu_memory()
    return Check(
        f"throughput:{model_key}",
        "pass",
        f"{precision or spec.default_precision}; " + "; ".join(results),
    )


def check_self_mode_parity(model_key: str, n_prompts: int = 5, new_tokens: int = 24) -> Check:
    """Generation-time vs teacher-forced re-read hidden states on real SQuAD prompts (GPU)."""
    import pandas as pd

    from daimonion.data.prepare import questions_path
    from daimonion.data.schema import questions_from_frame
    from daimonion.generation.parity import generation_reread_parity
    from daimonion.models.encoding import encode_self_prompt
    from daimonion.models.loading import load_model, release_gpu_memory
    from daimonion.models.prompts import SELF_ANSWER_V1

    spec = get_model(model_key)
    loaded = load_model(spec, spec.default_precision)
    frame = pd.read_parquet(questions_path("squad_v2")).head(n_prompts)
    worst, means = 1.0, []
    for question in questions_from_frame(frame):
        prompt = encode_self_prompt(
            loaded.tokeniser, spec, SELF_ANSWER_V1, question.context, question.question
        )
        result = generation_reread_parity(loaded, prompt, max_new_tokens=new_tokens)
        worst = min(worst, result.min_cosine)
        means.append(result.mean_cosine)
    del loaded
    release_gpu_memory()
    status: Status = "pass" if worst > 0.999 else ("warn" if worst > 0.99 else "fail")
    return Check(
        f"self-parity:{model_key}",
        status,
        f"{spec.default_precision}, {n_prompts} prompts x {new_tokens} tokens: "
        f"min cosine {worst:.5f}, mean {sum(means) / len(means):.5f}",
    )


def run_diagnostics(
    hub: bool = True,
    load_check: bool = False,
    throughput: tuple[str, ...] = (),
    parity: tuple[str, ...] = (),
) -> list[Check]:
    checks = [
        _guard("python", check_python),
        _guard("packages", check_packages),
        _guard("cuda", check_cuda),
        _guard("driver", check_driver),
        _guard("bf16", check_bf16),
        _guard("int8-kernel", check_int8_kernel),
        _guard("storage", check_storage),
    ]
    if hub:
        checks.append(_guard("hf-login", check_hf_login))
        checks.extend(
            _guard(f"model:{s.key}", partial(check_model_access, s)) for s in all_models()
        )
    if load_check:
        checks.append(_guard("w8-fidelity", check_w8_fidelity))
    checks.extend(
        _guard(f"throughput:{k}", partial(measure_generation_throughput, k)) for k in throughput
    )
    checks.extend(_guard(f"self-parity:{k}", partial(check_self_mode_parity, k)) for k in parity)
    return checks


def checks_as_dicts(checks: list[Check]) -> list[dict[str, str]]:
    return [asdict(c) for c in checks]
