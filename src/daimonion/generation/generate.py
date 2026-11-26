"""Self mode: let a model answer questions, keeping the exact token ids it produced.

Batches are left-padded (required for batched generation); Hugging Face derives position ids from
the attention mask, so padding does not shift positions. Decoding is greedy. Each answer is cut at
the first end-of-turn/end-of-sequence token, which is excluded â€” the answer tokens are exactly the
tokens the model chose, never re-tokenised text.

Results are appended chunk by chunk so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from daimonion.data.schema import Question
from daimonion.logsetup import get_logger
from daimonion.models.encoding import EncodedInput, encode_self_prompt
from daimonion.models.loading import LoadedModel, hf_generate, trim_gpu_cache
from daimonion.models.prompts import PromptTemplate

log = get_logger(__name__)


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 64
    batch_size: int = 16
    chunk_size: int = 256


def stop_token_ids(loaded: LoadedModel) -> list[int]:
    configured = loaded.model.generation_config.eos_token_id
    ids = set(configured if isinstance(configured, list) else [configured])
    if loaded.tokeniser.eos_token_id is not None:
        ids.add(int(loaded.tokeniser.eos_token_id))
    ids.discard(None)
    return sorted(int(i) for i in ids)


def _left_pad(
    prompts: Sequence[EncodedInput], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(p.n_tokens for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        ids[row, width - prompt.n_tokens :] = torch.tensor(prompt.input_ids, dtype=torch.long)
        mask[row, width - prompt.n_tokens :] = 1
    return ids.to(device), mask.to(device)


def _cut(new_tokens: list[int], stops: set[int]) -> tuple[list[int], bool]:
    for index, token in enumerate(new_tokens):
        if token in stops:
            return new_tokens[:index], True
    return new_tokens, False


def generate_batch(
    loaded: LoadedModel,
    prompts: Sequence[EncodedInput],
    config: GenerationConfig,
    min_new_tokens: int | None = None,
) -> list[tuple[tuple[int, ...], bool]]:
    """Greedy answers for a batch of self-mode prompts: (answer token ids, stopped naturally).

    ``min_new_tokens`` (H2-parity only) forces a fixed generation length; None in the study.
    """
    stops = stop_token_ids(loaded)
    pad_id = loaded.tokeniser.pad_token_id
    pad = int(pad_id) if pad_id is not None else stops[0]
    ids, mask = _left_pad(prompts, pad, loaded.device)
    with torch.inference_mode():
        output = hf_generate(
            loaded.model,
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=config.max_new_tokens,
            min_new_tokens=min_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad,
            eos_token_id=stops,
        )
    new = output[:, ids.shape[1] :].tolist()
    return [
        (tuple(tokens), finished) for tokens, finished in (_cut(row, set(stops)) for row in new)
    ]


def generate_answers(
    loaded: LoadedModel,
    template: PromptTemplate,
    questions: Sequence[Question],
    out_dir: Path,
    config: GenerationConfig,
) -> pd.DataFrame:
    """Generate (resumably) and return one row per question with prompt and answer token ids."""
    if template.mode != "self":
        raise ValueError("generate_answers requires a self-mode template")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_key": loaded.spec.key,
        "revision": loaded.resolved_revision,
        "precision": loaded.precision,
        "template_id": template.template_id,
        "template_hash": template.content_hash,
        "max_new_tokens": config.max_new_tokens,
        "decoding": "greedy",
        "stop_token_ids": stop_token_ids(loaded),
    }
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{out_dir} holds generations from a different configuration")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    done = load_generations(out_dir)
    finished_ids = set(done["question_id"]) if not done.empty else set()
    pending = [q for q in questions if q.question_id not in finished_ids]
    prompts = {
        q.question_id: encode_self_prompt(
            loaded.tokeniser, loaded.spec, template, q.context, q.question
        )
        for q in pending
    }
    ordered = sorted(pending, key=lambda q: (prompts[q.question_id].n_tokens, q.question_id))
    log.info("%d/%d questions pending", len(ordered), len(questions))

    chunk_index = len(list(out_dir.glob("chunk_*.parquet")))
    for start in range(0, len(ordered), config.chunk_size):
        chunk = ordered[start : start + config.chunk_size]
        records: list[dict[str, Any]] = []
        for b in range(0, len(chunk), config.batch_size):
            batch = chunk[b : b + config.batch_size]
            answers = generate_batch(loaded, [prompts[q.question_id] for q in batch], config)
            trim_gpu_cache()
            for question, (answer_ids, finished) in zip(batch, answers, strict=True):
                prompt = prompts[question.question_id]
                records.append(
                    {
                        "question_id": question.question_id,
                        "prompt_ids": list(prompt.input_ids),
                        "answer_ids": list(answer_ids),
                        "text": str(
                            loaded.tokeniser.decode(list(answer_ids), skip_special_tokens=True)
                        ).strip(),
                        "stopped": finished,
                    }
                )
        pd.DataFrame.from_records(records).to_parquet(
            out_dir / f"chunk_{chunk_index:06d}.parquet", index=False
        )
        chunk_index += 1
        log.info("generated %d/%d", min(start + config.chunk_size, len(ordered)), len(ordered))
    return load_generations(out_dir)


def load_generations(out_dir: Path) -> pd.DataFrame:
    chunks = sorted(out_dir.glob("chunk_*.parquet"))
    if not chunks:
        return pd.DataFrame(columns=["question_id", "prompt_ids", "answer_ids", "text", "stopped"])
    frame = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True)
    return frame.drop_duplicates("question_id", keep="last").reset_index(drop=True)
