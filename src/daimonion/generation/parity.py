"""Verify that re-reading a model's own answer reproduces its generation-time hidden states.

This is the empirical basis of self mode: features are extracted by a single teacher-forced pass
over (prompt + generated ids), which is only legitimate if those states equal the ones the model had
while generating (up to floating-point noise from the key/value cache).

During generation, step 0 processes the prompt; step s >= 1 processes the token generated at step
s - 1, i.e. the answer token at position P + s - 1. So the pre-answer state comes from step 0 and
the state of answer token j comes from step j + 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from daimonion.models.capture import HiddenStateCapture, build_position_tensors
from daimonion.models.encoding import EncodedInput
from daimonion.models.loading import LoadedModel, hf_generate


@dataclass(frozen=True)
class ParityResult:
    n_answer_tokens: int
    n_compared: int
    min_cosine: float
    mean_cosine: float


def generation_reread_parity(
    loaded: LoadedModel, prompt: EncodedInput, max_new_tokens: int = 16
) -> ParityResult:
    model = loaded.model
    device = loaded.device
    ids = torch.tensor([prompt.input_ids], device=device)
    with torch.inference_mode():
        out = hf_generate(
            model,
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            min_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            output_hidden_states=True,
            return_dict_in_generate=True,
            pad_token_id=loaded.tokeniser.pad_token_id or 0,
        )
    generated = tuple(int(t) for t in out.sequences[0, prompt.n_tokens :].tolist())
    steps = out.hidden_states  # steps x (layers + 1) x [1, T_step, D]
    n_layers = loaded.spec.num_layers
    p = prompt.n_tokens
    # Positions observable during generation: pre-answer, then answer tokens 0..n-2.
    positions = [p - 1] + [p + j for j in range(len(generated) - 1)]

    answered = prompt.with_generated(generated)
    reread_ids = torch.tensor([answered.input_ids], device=device)
    with HiddenStateCapture(model) as capture, torch.inference_mode():
        index, _ = build_position_tensors([positions], None, reread_ids.shape[1], device)
        capture.set_batch(index, None)
        model.model(input_ids=reread_ids)
    reread = capture.result[:, 0]  # [L, n_positions, D]

    cosines = []
    for layer in range(n_layers - 1):  # the final HF entry is post-norm; compared elsewhere
        for slot, position in enumerate(positions):
            step, offset = (0, position) if slot == 0 else (slot, 0)
            during = steps[step][layer + 1][0, offset].float()
            cosines.append(
                torch.nn.functional.cosine_similarity(during, reread[layer, slot], dim=0)
            )
    values = torch.stack(cosines)
    return ParityResult(len(generated), len(positions), float(values.min()), float(values.mean()))
