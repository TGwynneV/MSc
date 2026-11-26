"""The Lynx judge baseline (PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct).

Protocol:
- The prompt is the model card's template, verbatim, sent as a single user message.
- ``max_new_tokens`` = 600, as on the model card. Decoding is greedy (the card's pipeline would
  sample by default); greedy is chosen for reproducibility and documented as a deviation.
- The verdict is parsed as strict JSON -> JSON with code fences stripped -> a ``"SCORE"`` regex ->
  UNPARSEABLE. An unparseable output is never treated as PASS; its rate is reported.
- A continuous score (our documented addition, needed for AUROC): at the generation step that emits
  the SCORE value, P(FAIL) = sum of FAIL-token probabilities / (FAIL + PASS), from log-probabilities
  recorded for a handful of candidate tokens at every step (no full-vocabulary logits are kept).

Batches are left-padded and packed under a token budget (prompt + max_new_tokens), sorted by
length, so long documents run in small batches and short ones in large batches. Results are written
in chunks; an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch

from daimonion.logsetup import get_logger
from daimonion.models.encoding import render_chat
from daimonion.models.loading import LoadedModel, hf_generate, trim_gpu_cache

log = get_logger(__name__)

LYNX_PROMPT = """
Given the following QUESTION, DOCUMENT and ANSWER you must analyze the provided answer and determine whether it is faithful to the contents of the DOCUMENT. The ANSWER must not offer new information beyond the context provided in the DOCUMENT. The ANSWER also must not contradict information provided in the DOCUMENT. Output your final verdict by strictly following this format: "PASS" if the answer is faithful to the DOCUMENT and "FAIL" if the answer is not faithful to the DOCUMENT. Show your reasoning.

--
QUESTION (THIS DOES NOT COUNT AS BACKGROUND INFORMATION):
{question}

--
DOCUMENT:
{context}

--
ANSWER:
{answer}

--

Your output should be in JSON FORMAT with the keys "REASONING" and "SCORE":
{{"REASONING": <your reasoning as bullet points>, "SCORE": <your final score>}}
"""  # noqa: E501  (verbatim from the model card)

Verdict = Literal["PASS", "FAIL", "UNPARSEABLE"]
_VERDICTS: dict[str, Verdict] = {"PASS": "PASS", "FAIL": "FAIL"}
_SCORE_RE = re.compile(r'"SCORE"\s*:\s*"?\s*(PASS|FAIL)', re.IGNORECASE)
_SCORE_PREFIX_RE = re.compile(r'"SCORE"\s*:\s*"?\s*', re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True)
class JudgeItem:
    example_id: str
    question: str
    context: str
    answer: str


@dataclass(frozen=True)
class LynxConfig:
    """Generation settings (recorded in the manifest) and batching/saving settings (not recorded:
    they affect speed and memory only, never which tokens are generated beyond w8's ~1e-4 noise)."""

    max_new_tokens: int = 600
    context_limit: int = 8192
    token_budget: int = 20000
    max_batch: int = 32
    # Prefill may materialise a full [heads x prompt x prompt] attention table per sequence; bound
    # it so long documents never overflow GPU memory into (much slower) shared system memory.
    attention_budget_gb: float = 1.5
    n_heads: int = 32
    flush_items: int = 32
    flush_seconds: float = 300.0


def build_prompt(item: JudgeItem) -> str:
    return LYNX_PROMPT.format(question=item.question, context=item.context, answer=item.answer)


def parse_verdict(text: str) -> tuple[Verdict, str]:
    """Return (verdict, method). Never defaults to PASS."""
    candidates = [("json", text.strip()), ("json_fenced", _FENCE_RE.sub("", text.strip()))]
    for method, payload in candidates:
        try:
            parsed = json.loads(payload)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            score = str(parsed.get("SCORE", "")).strip().upper()
            if score in _VERDICTS:
                return _VERDICTS[score], method
    matches = _SCORE_RE.findall(text)
    if matches:
        return _VERDICTS[matches[-1].upper()], "regex"
    return "UNPARSEABLE", "none"


def candidate_token_ids(loaded: LoadedModel) -> tuple[list[int], list[int]]:
    """First-token ids of the PASS and FAIL spellings a model might emit as the SCORE value."""

    def first_ids(words: Sequence[str]) -> list[int]:
        ids = set()
        for word in words:
            encoded = loaded.tokeniser(word, add_special_tokens=False)["input_ids"]
            if encoded:
                ids.add(int(encoded[0]))
        return sorted(ids)

    pass_ids = first_ids(["PASS", " PASS", "Pass", " Pass"])
    fail_ids = first_ids(["FAIL", " FAIL", "Fail", " Fail"])
    if set(pass_ids) & set(fail_ids):
        raise ValueError("PASS and FAIL share a first token; the continuous score is undefined")
    return pass_ids, fail_ids


class _Recorder:
    """A logits processor that keeps log-probabilities of a few candidate tokens at every step."""

    def __init__(self, token_ids: list[int]) -> None:
        self.index = torch.tensor(token_ids, dtype=torch.long)
        self.steps: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        log_probs = torch.log_softmax(scores.float(), dim=-1)
        self.steps.append(log_probs[:, self.index.to(scores.device)].cpu())
        return scores


def _decode(loaded: LoadedModel, token_ids: Sequence[int]) -> str:
    # No "clean-up" post-processing: it is meant for WordPiece and would alter BPE text.
    return str(
        loaded.tokeniser.decode(
            list(token_ids), skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    )


def score_step(loaded: LoadedModel, generated: Sequence[int], text: str) -> int | None:
    """Index of the generated token that begins the SCORE value, or None if absent."""
    matches = list(_SCORE_PREFIX_RE.finditer(text))
    if not matches:
        return None
    offset = matches[-1].end()
    low, high = 0, len(generated)
    while low < high:  # smallest k whose decoded prefix extends beyond the SCORE prefix
        mid = (low + high) // 2
        decoded = _decode(loaded, generated[: mid + 1])
        if len(decoded) > offset:
            high = mid
        else:
            low = mid + 1
    return low if low < len(generated) else None


_ATTENTION_BYTES_PER_ENTRY = 6  # bf16 scores + fp32 softmax workspace, conservatively


def _attention_bytes(batch: int, longest_prompt: int, n_heads: int) -> float:
    return float(batch) * n_heads * longest_prompt**2 * _ATTENTION_BYTES_PER_ENTRY


def _pack(lengths: list[int], config: LynxConfig) -> list[list[int]]:
    """Length-sorted batches under three limits: tokens (KV cache), batch size and prefill
    attention memory. A single sequence always forms a batch on its own, whatever its length."""
    budget = config.attention_budget_gb * 1e9
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    batches: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for i in order:
        new_longest = max(longest, lengths[i])
        size = len(current) + 1
        too_big = (
            (new_longest + config.max_new_tokens) * size > config.token_budget
            or size > config.max_batch
            or _attention_bytes(size, new_longest, config.n_heads) > budget
        )
        if current and too_big:
            batches.append(current)
            current, new_longest = [], lengths[i]
        current.append(i)
        longest = new_longest
    if current:
        batches.append(current)
    return batches


def judge_batch(
    loaded: LoadedModel,
    prompts: list[list[int]],
    config: LynxConfig,
    pass_ids: list[int],
    fail_ids: list[int],
    min_new_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """``min_new_tokens`` (H2-parity only) forces a fixed generation length; None in the study."""
    from transformers import LogitsProcessorList

    pad = loaded.tokeniser.pad_token_id
    pad_id = int(pad) if pad is not None else int(loaded.tokeniser.eos_token_id)
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, prompt in enumerate(prompts):
        ids[row, width - len(prompt) :] = torch.tensor(prompt)
        mask[row, width - len(prompt) :] = 1
    recorder = _Recorder(pass_ids + fail_ids)
    eos = loaded.model.generation_config.eos_token_id
    with torch.inference_mode():
        output = hf_generate(
            loaded.model,
            input_ids=ids.to(loaded.device),
            attention_mask=mask.to(loaded.device),
            max_new_tokens=config.max_new_tokens,
            min_new_tokens=min_new_tokens,
            max_length=None,  # Lynx's generation_config sets 4096; max_new_tokens governs
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad_id,
            eos_token_id=eos,
            logits_processor=LogitsProcessorList([recorder]),
        )
    stops = set(eos if isinstance(eos, list) else [eos])
    log_probs = torch.stack(recorder.steps, dim=1) if recorder.steps else None  # [B, steps, C]
    n_pass = len(pass_ids)
    candidates = pass_ids + fail_ids
    results = []
    for row, tokens in enumerate(output[:, width:].tolist()):
        cut = next((k for k, t in enumerate(tokens) if t in stops), None)
        generated = tokens if cut is None else tokens[:cut]
        text = _decode(loaded, generated)
        verdict, method = parse_verdict(text)
        step = score_step(loaded, generated, text)
        p_fail, status = float("nan"), "no_score_token"
        if step is not None and log_probs is not None:
            if generated[step] not in candidates:
                status = "score_token_not_candidate"
            else:
                lp = log_probs[row, step]
                lse_pass = torch.logsumexp(lp[:n_pass], dim=0)
                lse_fail = torch.logsumexp(lp[n_pass:], dim=0)
                p_fail = float(torch.sigmoid(lse_fail - lse_pass))
                status = "ok"
        results.append(
            {
                "raw_output": text,
                "n_prompt_tokens": len(prompts[row]),
                "n_generated": len(generated),
                "stopped": cut is not None,
                "verdict": verdict,
                "parse_method": method,
                "p_fail": p_fail,
                "score_status": status,
            }
        )
    return results


def run_lynx(
    loaded: LoadedModel, items: Sequence[JudgeItem], out_dir: Path, config: LynxConfig
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    pass_ids, fail_ids = candidate_token_ids(loaded)
    manifest = {
        "model_key": loaded.spec.key,
        "revision": loaded.resolved_revision,
        "precision": loaded.precision,
        "prompt": "model-card template (verbatim)",
        "decoding": "greedy",
        "max_new_tokens": config.max_new_tokens,
        "pass_token_ids": pass_ids,
        "fail_token_ids": fail_ids,
        "context_limit": config.context_limit,
    }
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{out_dir} holds Lynx outputs from a different configuration")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    done = load_judgements(out_dir)
    finished = set(done["example_id"]) if not done.empty else set()
    encoded: list[tuple[JudgeItem, list[int]]] = []
    excluded = []
    for item in items:
        if item.example_id in finished:
            continue
        text = render_chat(loaded.tokeniser, loaded.spec, build_prompt(item))
        prompt_ids = list(loaded.tokeniser(text, add_special_tokens=False)["input_ids"])
        if len(prompt_ids) + config.max_new_tokens > config.context_limit:
            excluded.append({"example_id": item.example_id, "n_prompt_tokens": len(prompt_ids)})
            continue
        encoded.append((item, prompt_ids))
    if excluded:
        (out_dir / "excluded_over_length.json").write_text(
            json.dumps(excluded, indent=2), encoding="utf-8"
        )
    log.info(
        "Lynx: %d pending, %d already done, %d over length",
        len(encoded),
        len(finished),
        len(excluded),
    )

    chunk_index = len(list(out_dir.glob("chunk_*.parquet")))
    records: list[dict[str, Any]] = []
    judged, generated_tokens = 0, 0
    run_start = last_flush = time.perf_counter()

    def flush() -> None:
        nonlocal chunk_index, records, last_flush
        if not records:
            return
        pd.DataFrame.from_records(records).to_parquet(
            out_dir / f"chunk_{chunk_index:06d}.parquet", index=False
        )
        chunk_index += 1
        records = []
        last_flush = time.perf_counter()
        elapsed = last_flush - run_start
        log.info(
            "Lynx: %d/%d judged (%.1f generated tok/s, %.1f items/min overall)",
            judged,
            len(encoded),
            generated_tokens / elapsed,
            60 * judged / elapsed,
        )

    for batch in _pack([len(p) for _, p in encoded], config):
        outputs = judge_batch(loaded, [encoded[i][1] for i in batch], config, pass_ids, fail_ids)
        trim_gpu_cache()
        for i, result in zip(batch, outputs, strict=True):
            records.append({"example_id": encoded[i][0].example_id, **result})
            generated_tokens += int(result["n_generated"])
        judged += len(batch)
        if (
            len(records) >= config.flush_items
            or time.perf_counter() - last_flush >= config.flush_seconds
        ):
            flush()
    flush()
    return load_judgements(out_dir)


def load_judgements(out_dir: Path) -> pd.DataFrame:
    chunks = sorted(out_dir.glob("chunk_*.parquet"))
    if not chunks:
        return pd.DataFrame(columns=["example_id"])
    frame = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True)
    return frame.drop_duplicates("example_id", keep="last").reset_index(drop=True)


def summary(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "n": len(frame),
        "verdicts": frame["verdict"].value_counts().to_dict(),
        "parse_methods": frame["parse_method"].value_counts().to_dict(),
        "score_status": frame["score_status"].value_counts().to_dict(),
        "truncated": int((~frame["stopped"]).sum()),
        "mean_generated_tokens": float(np.mean(frame["n_generated"])),
    }
