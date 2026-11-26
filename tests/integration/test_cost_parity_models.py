"""H2-parity on a tiny model (CPU): a shortened model keeps the kept layers' states exactly,
fixed-length generation produces exactly the requested tokens, and the exogenous arm can read a
shallower layer than its probe's."""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd
import pytest
import torch

from daimonion.evaluation.benchmark import EndogenousArm, ExogenousArm, LynxArm, endogenous_fixed
from daimonion.evaluation.cost_parity import keep_first_layers
from daimonion.models.capture import HiddenStateCapture, build_position_tensors

from .conftest import Tiny
from .test_benchmark_arms import contexts, fake_probe

pytestmark = pytest.mark.integration


def test_a_shortened_model_reproduces_the_kept_layers(tiny_llama: Tiny) -> None:
    full = tiny_llama.loaded.model
    n = full.config.num_hidden_layers
    short = keep_first_layers(copy.deepcopy(full), 1)
    assert short.config.num_hidden_layers == 1
    assert len(short.model.layers) == 1
    ids = torch.tensor([[1, 15, 27, 99, 4]])
    index, _ = build_position_tensors([[0, 1, 2, 3, 4]], None, ids.shape[1], ids.device)
    captured = []
    for model in (full, short):  # the study's own capture: hooks, before the final normalisation
        with HiddenStateCapture(model, [0]) as capture, torch.inference_mode():
            capture.set_batch(index, None)
            model.model(input_ids=ids)
            captured.append(capture.result.clone())
    assert torch.equal(captured[0], captured[1])  # layer 1 is identical without later layers
    assert n > 1
    with pytest.raises(ValueError, match="depth"):
        keep_first_layers(copy.deepcopy(full), n + 1)


def test_fixed_length_generation_is_exact(tiny_llama: Tiny) -> None:
    loaded = tiny_llama.loaded
    items = contexts(2)
    out = LynxArm(loaded).run_fixed(items, [7, 3])
    assert [r["n_generated"] for r in out] == [7, 3]
    probe = fake_probe(loaded.spec.hidden_size, "answer_mean", "L01")
    for probed in (False, True):
        seconds = endogenous_fixed(EndogenousArm(loaded, probe, probed=probed), items, [4, 2])
        assert len(seconds) == 2
        assert all(s > 0 for s in seconds)


def test_exogenous_arm_reads_an_overridden_layer(tiny_llama: Tiny) -> None:
    loaded = tiny_llama.loaded
    probe = fake_probe(loaded.spec.hidden_size, "final", "L19")  # deeper than the tiny model
    arm = ExogenousArm(loaded, probe, truncate=False, layer=0)
    scores = arm.run(pd.DataFrame(contexts(3)), 1)
    assert len(scores) == 3


def test_shortened_extraction_matches_the_full_model(tiny_llama: Tiny, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Quantisation ablation: features from a model kept to its first layers are those of the
    full model at those layers, under a fingerprint of their own."""
    import dataclasses

    import numpy as np

    from daimonion.extraction.extract import ExtractionItem, Extractor, model_fingerprint
    from daimonion.features.store import Segment
    from daimonion.models.encoding import encode_reader
    from daimonion.models.positions import ALL_POSITIONS
    from daimonion.models.prompts import READER_EVALUATIVE_V1

    full = tiny_llama.loaded
    shortened: Any = keep_first_layers(copy.deepcopy(full.model), 1)
    short = dataclasses.replace(full, model=shortened)
    items = [
        ExtractionItem(
            a,
            encode_reader(full.tokeniser, full.spec, READER_EVALUATIVE_V1, "Doc.", "Q?", a),
        )
        for a in ("Paris.", "It was 1889.")
    ]
    positions = ALL_POSITIONS
    segments = [
        Segment(Extractor(m, READER_EVALUATIVE_V1, positions, 512).run(items, tmp_path, name))
        for m, name in ((full, "full"), (short, "short"))
    ]
    assert segments[1].layers == ["L01"]
    assert segments[1].manifest["decoder_layers"] == 1
    for position in positions:
        np.testing.assert_array_equal(
            np.asarray(segments[0].load(position, "L01")),
            np.asarray(segments[1].load(position, "L01")),
        )
    assert model_fingerprint(short, READER_EVALUATIVE_V1) != model_fingerprint(
        full, READER_EVALUATIVE_V1
    )
