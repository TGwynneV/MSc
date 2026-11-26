from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from daimonion.extraction.extract import ExtractionItem, Extractor
from daimonion.features.store import Segment, StoreError
from daimonion.models.capture import HiddenStateCapture, build_position_tensors
from daimonion.models.encoding import encode_reader
from daimonion.models.prompts import READER_EVALUATIVE_V1

from .conftest import Tiny

pytestmark = pytest.mark.integration

ANSWERS = ["Paris.", "It was finished in 1889 by Gustave Eiffel.", "Berlin, obviously."]


def _encode(tiny: Tiny, answer: str) -> ExtractionItem:
    enc = encode_reader(
        tiny.loaded.tokeniser,
        tiny.spec,
        READER_EVALUATIVE_V1,
        "The Eiffel Tower is in Paris.",
        "Where?",
        answer,
    )
    return ExtractionItem(example_id=answer, encoded=enc)


def test_hooks_match_hf_hidden_states(tiny: Tiny) -> None:
    item = _encode(tiny, ANSWERS[1])
    ids = torch.tensor([item.encoded.input_ids])
    positions = [[0, item.encoded.answer_start, item.encoded.n_tokens - 1]]
    model = tiny.loaded.model
    with HiddenStateCapture(model) as capture, torch.inference_mode():
        index, _ = build_position_tensors(positions, None, ids.shape[1], ids.device)
        capture.set_batch(index, None)
        out = model.model(input_ids=ids, output_hidden_states=True)
    captured = capture.result  # [L, 1, 3, D]
    n_layers = tiny.spec.num_layers
    for layer in range(n_layers - 1):
        expected = out.hidden_states[layer + 1][0, positions[0]]
        torch.testing.assert_close(captured[layer, 0], expected.float())
    # The last HF entry is post-final-norm; ours is the pre-norm residual. Norming ours must match.
    last = model.model.norm(captured[n_layers - 1, 0])
    torch.testing.assert_close(last, out.hidden_states[n_layers][0, positions[0]].float())


def test_right_padded_batch_matches_single_examples(tiny: Tiny) -> None:
    items = [_encode(tiny, a) for a in ANSWERS]
    model = tiny.loaded.model
    pad = tiny.loaded.tokeniser.pad_token_id or 0
    seq_len = max(i.encoded.n_tokens for i in items)
    ids = torch.full((len(items), seq_len), pad)
    mask = torch.zeros_like(ids)
    for row, item in enumerate(items):
        ids[row, : item.encoded.n_tokens] = torch.tensor(item.encoded.input_ids)
        mask[row, : item.encoded.n_tokens] = 1
    singles = [[i.encoded.answer_end - 1] for i in items]
    means = [(i.encoded.answer_start, i.encoded.answer_end) for i in items]

    with HiddenStateCapture(model) as capture, torch.inference_mode():
        index, weights = build_position_tensors(singles, means, seq_len, ids.device)
        capture.set_batch(index, weights)
        model.model(input_ids=ids, attention_mask=mask)
        batched = capture.result.clone()
        for row, item in enumerate(items):
            one = torch.tensor([item.encoded.input_ids])
            index, weights = build_position_tensors(
                [singles[row]], [means[row]], one.shape[1], one.device
            )
            capture.set_batch(index, weights)
            model.model(input_ids=one)
            torch.testing.assert_close(capture.result[:, 0], batched[:, row], rtol=1e-4, atol=1e-4)


def test_extractor_writes_complete_resumable_segment(tiny: Tiny, tmp_path: Path) -> None:
    items = [_encode(tiny, a) for a in ANSWERS]
    extractor = Extractor(
        tiny.loaded,
        READER_EVALUATIVE_V1,
        ("pre_answer", "answer_last", "answer_mean", "final"),
        token_budget=512,
    )
    root = extractor.run(items, tmp_path, "unit")
    segment = Segment(root)
    assert segment.keys["example_id"].tolist() == ANSWERS
    assert segment.layers == [f"L{i + 1:02d}" for i in range(tiny.spec.num_layers)]
    for position in segment.positions:
        array = np.asarray(segment.load(position, segment.layers[-1]))
        assert array.shape == (len(ANSWERS), tiny.spec.hidden_size)
        assert np.isfinite(array).all()
    extras = segment.extras()
    assert {"lp_mean", "entropy_mean", "verbal_p_yes"} <= set(extras.columns)
    assert ((extras["verbal_p_yes"] >= 0) & (extras["verbal_p_yes"] <= 1)).all()

    # Re-running is a no-op resume; changing the configuration is refused.
    assert extractor.run(items, tmp_path, "unit") == root
    other = Extractor(tiny.loaded, READER_EVALUATIVE_V1, ("answer_last",), token_budget=512)
    other.fingerprint = extractor.fingerprint
    with pytest.raises(StoreError):
        other.run(items, tmp_path, "unit")


def test_gpu_cache_is_checked_after_every_batch(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(
        "daimonion.extraction.extract.trim_gpu_cache", lambda: calls.append(1) or False
    )
    items = [_encode(tiny, a) for a in ANSWERS]
    longest = max(i.encoded.n_tokens for i in items)
    extractor = Extractor(tiny.loaded, READER_EVALUATIVE_V1, ("final",), token_budget=longest)
    extractor.run(items, tmp_path, "trim")
    assert len(calls) == len(items)  # a budget of one longest row: one row per batch


def test_over_length_examples_are_excluded_not_truncated(tiny: Tiny, tmp_path: Path) -> None:
    items = [_encode(tiny, a) for a in ANSWERS]
    limit = min(i.encoded.n_tokens for i in items)
    extractor = Extractor(
        tiny.loaded, READER_EVALUATIVE_V1, ("answer_last",), token_budget=4096, max_tokens=limit
    )
    root = extractor.run(items, tmp_path, "limit")
    kept = Segment(root).keys
    assert (kept["n_tokens"] <= limit).all()
    assert len(kept) < len(items)
