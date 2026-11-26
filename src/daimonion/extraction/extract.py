"""The shared extraction engine for both modes.

Input: examples already encoded to token ids with a known answer span (``EncodedInput``) — produced
by ``encode_reader`` in reader mode or by generation in self mode. Output: a feature-store segment
with hidden states at the requested positions for every decoder layer, plus per-example scalar
"extras" computed in the same forward pass:

- answer-token log-probability / entropy statistics (the logprob baseline), and
- in reader mode, the reader's own verbal verdict P(yes) at the final position.

Determinism: examples are sorted by length and packed greedily under a fixed token budget, so batch
composition depends only on the data — never on run history (no adaptive out-of-memory halving).
Right padding is used; positions are explicit indices, so padding never shifts what is read.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from daimonion.features.store import SegmentSpec, SegmentWriter
from daimonion.logsetup import get_logger
from daimonion.models.capture import HiddenStateCapture, build_position_tensors, decoder_layers
from daimonion.models.encoding import EncodedInput
from daimonion.models.loading import LoadedModel, trim_gpu_cache
from daimonion.models.positions import SINGLE_POSITIONS, PositionName, resolve
from daimonion.models.prompts import PromptTemplate

log = get_logger(__name__)

_YES = ("Yes", "yes", "YES")
_NO = ("No", "no", "NO")


@dataclass(frozen=True)
class ExtractionItem:
    example_id: str
    encoded: EncodedInput


def model_fingerprint(loaded: LoadedModel, template: PromptTemplate) -> str:
    tok = loaded.tokeniser
    tokeniser_blob = tok.backend_tokenizer.to_str() if hasattr(tok, "backend_tokenizer") else ""
    parts: dict[str, Any] = {
        "hf_id": loaded.spec.hf_id,
        "revision": loaded.resolved_revision,
        "precision": loaded.precision,
        "template_id": template.template_id,
        "template_hash": template.content_hash,
        "tokenizer_hash": hashlib.sha256(tokeniser_blob.encode("utf-8")).hexdigest(),
        "chat_template_hash": hashlib.sha256(str(tok.chat_template).encode("utf-8")).hexdigest(),
        "chat_template_kwargs": loaded.spec.chat_template_kwargs,
    }
    n_layers = len(decoder_layers(loaded.model))
    if n_layers != loaded.spec.num_layers:
        # A model kept to its first n decoder layers; full models keep their original fingerprint.
        parts["decoder_layers"] = n_layers
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def feature_key(fingerprint: str, input_ids: Sequence[int]) -> str:
    payload = fingerprint.encode("ascii") + np.asarray(input_ids, dtype=np.int64).tobytes()
    return hashlib.sha256(payload).hexdigest()


def pack_batches(
    lengths: npt.NDArray[np.int64], rows: npt.NDArray[np.int64], token_budget: int
) -> list[npt.NDArray[np.int64]]:
    """Deterministically pack rows (sorted by length, then row) into padded batches."""
    order = rows[np.lexsort((rows, lengths[rows]))]
    batches: list[npt.NDArray[np.int64]] = []
    current: list[int] = []
    longest = 0
    for row in order:
        n = int(lengths[row])
        if n > token_budget:
            raise ValueError(f"Row {row} has {n} tokens, above the token budget {token_budget}")
        if current and max(longest, n) * (len(current) + 1) > token_budget:
            batches.append(np.asarray(current, dtype=np.int64))
            current, longest = [], 0
        current.append(int(row))
        longest = max(longest, n)
    if current:
        batches.append(np.asarray(current, dtype=np.int64))
    return batches


def _first_token_ids(loaded: LoadedModel, words: tuple[str, ...]) -> list[int]:
    ids = set()
    for word in words:
        encoded = loaded.tokeniser(word, add_special_tokens=False)["input_ids"]
        if encoded:
            ids.add(int(encoded[0]))
    return sorted(ids)


def _environment() -> dict[str, str]:
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": platform.python_version(),
    }


class Extractor:
    def __init__(
        self,
        loaded: LoadedModel,
        template: PromptTemplate,
        positions: Sequence[PositionName],
        token_budget: int = 8192,
        max_tokens: int = 4096,
    ) -> None:
        if template.mode == "self" and "final" in positions:
            raise ValueError("The 'final' position exists only in reader mode")
        self.loaded = loaded
        self.template = template
        self.positions = tuple(positions)
        self.singles = tuple(p for p in self.positions if p in SINGLE_POSITIONS)
        self.with_mean = "answer_mean" in self.positions
        self.token_budget = token_budget
        self.max_tokens = max_tokens
        self.fingerprint = model_fingerprint(loaded, template)
        self._yes = _first_token_ids(loaded, _YES)
        self._no = _first_token_ids(loaded, _NO)

    def segment_root(self, features_dir: Path, segment_id: str) -> Path:
        return features_dir / self.fingerprint / segment_id

    def build_keys(
        self, items: Sequence[ExtractionItem]
    ) -> tuple[pd.DataFrame, list[ExtractionItem], list[dict[str, Any]]]:
        kept: list[ExtractionItem] = []
        excluded: list[dict[str, Any]] = []
        for item in items:
            if item.encoded.n_tokens > self.max_tokens:
                excluded.append(
                    {
                        "example_id": item.example_id,
                        "reason": "over_length",
                        "n_tokens": item.encoded.n_tokens,
                    }
                )
                continue
            kept.append(item)
        records = []
        for row, item in enumerate(kept):
            pos = resolve(item.encoded)
            records.append(
                {
                    "row": row,
                    "example_id": item.example_id,
                    "feature_key": feature_key(self.fingerprint, item.encoded.input_ids),
                    "n_tokens": item.encoded.n_tokens,
                    "answer_start": item.encoded.answer_start,
                    "answer_end": item.encoded.answer_end,
                    "pos_pre_answer": pos.pre_answer,
                    "pos_answer_last": pos.answer_last,
                    "pos_final": pos.final,
                }
            )
        return pd.DataFrame.from_records(records), kept, excluded

    def run(self, items: Sequence[ExtractionItem], features_dir: Path, segment_id: str) -> Path:
        keys, kept, excluded = self.build_keys(items)
        if keys.empty:
            raise ValueError("No examples left to extract after exclusions")
        model = self.loaded.model
        spec = SegmentSpec(
            positions=self.positions,
            layers=tuple(range(len(decoder_layers(model)))),
            hidden_size=self.loaded.spec.hidden_size,
            manifest={
                "model_key": self.loaded.spec.key,
                "hf_id": self.loaded.spec.hf_id,
                "revision": self.loaded.resolved_revision,
                "precision": self.loaded.precision,
                "template_id": self.template.template_id,
                "template_hash": self.template.content_hash,
                "mode": self.template.mode,
                "fingerprint": self.fingerprint,
                "segment_id": segment_id,
                "decoder_layers": len(decoder_layers(model)),
                "token_budget": self.token_budget,
                "max_tokens": self.max_tokens,
                "n_excluded": len(excluded),
                "environment": _environment(),
            },
        )
        root = self.segment_root(features_dir, segment_id)
        writer = SegmentWriter(root, spec, keys)
        (root / "excluded.json").write_text(json.dumps(excluded, indent=2), encoding="utf-8")

        lengths = keys["n_tokens"].to_numpy(dtype=np.int64)
        pending = writer.pending_rows()
        batches = pack_batches(lengths, pending, self.token_budget)
        log.info(
            "%s: %d/%d rows pending in %d batches",
            segment_id,
            len(pending),
            len(keys),
            len(batches),
        )
        pad_id = self.loaded.tokeniser.pad_token_id
        pad_id = int(pad_id) if pad_id is not None else int(self.loaded.tokeniser.eos_token_id)

        with HiddenStateCapture(model) as capture, torch.inference_mode():
            for done, batch_rows in enumerate(batches, start=1):
                self._run_batch(batch_rows, kept, capture, writer, pad_id)
                trim_gpu_cache()
                if done % 25 == 0 or done == len(batches):
                    log.info("%s: batch %d/%d", segment_id, done, len(batches))
        writer.finalise()
        return root

    def _run_batch(
        self,
        rows: npt.NDArray[np.int64],
        kept: Sequence[ExtractionItem],
        capture: HiddenStateCapture,
        writer: SegmentWriter,
        pad_id: int,
    ) -> None:
        device = self.loaded.device
        encoded = [kept[int(r)].encoded for r in rows]
        seq_len = max(e.n_tokens for e in encoded)
        input_ids = torch.full((len(rows), seq_len), pad_id, dtype=torch.long)
        attention = torch.zeros((len(rows), seq_len), dtype=torch.long)
        for i, enc in enumerate(encoded):
            input_ids[i, : enc.n_tokens] = torch.tensor(enc.input_ids, dtype=torch.long)
            attention[i, : enc.n_tokens] = 1
        input_ids, attention = input_ids.to(device), attention.to(device)

        resolved = [resolve(e) for e in encoded]
        singles = [[p.single(name) for name in self.singles] for p in resolved]
        means = [(p.mean_start, p.mean_end) for p in resolved] if self.with_mean else None
        single_index, mean_weights = build_position_tensors(singles, means, seq_len, device)
        capture.set_batch(single_index, mean_weights)

        output = self.loaded.model.model(
            input_ids=input_ids, attention_mask=attention, use_cache=False
        )
        captured = capture.result.cpu().numpy()  # [L, B, n_single (+1), D]

        features: dict[str, npt.NDArray[np.float32]] = {}
        for slot, name in enumerate(self.singles):
            features[name] = captured[:, :, slot, :]
        if self.with_mean:
            features["answer_mean"] = captured[:, :, len(self.singles), :]
        extras = self._extras(output.last_hidden_state, encoded, resolved)
        writer.write(rows, {p: features[p] for p in self.positions}, extras)

    def _extras(
        self, last_hidden: torch.Tensor, encoded: list[EncodedInput], resolved: list[Any]
    ) -> pd.DataFrame:
        """Answer-token log-prob/entropy and (reader mode) verbal P(yes), via lm_head."""
        lm_head = self.loaded.model.get_output_embeddings()
        records = []
        for i, (enc, pos) in enumerate(zip(encoded, resolved, strict=True)):
            # State at t predicts token t+1, so answer tokens [s, e) are predicted from [s-1, e-1).
            predictors = last_hidden[i, enc.answer_start - 1 : enc.answer_end - 1]
            logits = lm_head(predictors).float()
            log_probs = torch.log_softmax(logits, dim=-1)
            targets = torch.tensor(
                enc.input_ids[enc.answer_start : enc.answer_end], device=logits.device
            )
            token_lp = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            entropy = -(log_probs.exp() * log_probs).sum(-1)
            record: dict[str, float | int] = {
                "n_answer_tokens": int(targets.numel()),
                "lp_mean": float(token_lp.mean()),
                "lp_min": float(token_lp.min()),
                "lp_sum": float(token_lp.sum()),
                "entropy_mean": float(entropy.mean()),
                "entropy_max": float(entropy.max()),
            }
            if self.template.mode == "reader":
                final_lp = torch.log_softmax(lm_head(last_hidden[i, pos.final]).float(), dim=-1)
                p_yes = final_lp[self._yes].exp().sum()
                p_no = final_lp[self._no].exp().sum()
                record["verbal_p_yes"] = float(p_yes / (p_yes + p_no))
            records.append(record)
        return pd.DataFrame.from_records(records)
