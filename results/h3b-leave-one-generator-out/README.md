# H3b: cross-generator transfer (leave one generator out), RAGTruth reader mode

**Question.** Does a reader-mode probe trained on answers written by five RAGTruth generators
still detect hallucinations in answers written by a sixth generator it has never seen?

The plan is pre-registered in
[`configs/preregistration/h3b_leave_one_generator_out.yaml`](../../configs/preregistration/h3b_leave_one_generator_out.yaml).
It was committed at `5a12ee7` (2026-10-11 17:02 +0100), before any H3b probe was fitted.

## Result: supported, 6 of 6 generators

Each fold works as follows:

- The probe is selected by the full H1 procedure (nested grouped CV over every position × layer
  and C ∈ {0.01, 0.1, 1, 10}).
- It uses **only the other five generators' training answers** (about 12,575 answers).
- It is tested once on the held-out generator's 450 official test answers.

The decision rule has two parts:

- **Per generator:** the one-sided (1 − 0.05/6) ≈ 99.2% lower bound of AUROC must exceed 0.5.
  This is a grouped bootstrap (groups = source document) with 5,000 resamples and a Bonferroni
  correction across the six generators.
- **Overall:** H3b is supported if all six generators succeed.

| Held-out generator | Test prevalence | AUROC | Lower bound (99.2%) | Pass |
|---|---|---|---|---|
| GPT-3.5-turbo | 0.102 | 0.824 | 0.752 | ✅ |
| GPT-4 | 0.093 | 0.820 | 0.746 | ✅ |
| Llama-2-13B-chat | 0.460 | 0.897 | 0.860 | ✅ |
| Llama-2-70B-chat | 0.380 | 0.874 | 0.832 | ✅ |
| Llama-2-7B-chat | 0.502 | 0.832 | 0.785 | ✅ |
| Mistral-7B-instruct | 0.558 | 0.861 | 0.819 | ✅ |

### Secondary (reported, not tested)

These columns compare each fold's probe with the in-distribution reference: the frozen H1 probe
`5e660dc3…`, trained on all six generators' training answers. Both are scored on the same 450
answers.

- **Cost of transfer** = AUROC(fold probe) − AUROC(reference), with a paired grouped-bootstrap
  95% CI.
- **Retained** = (AUROC_fold − 0.5) / (AUROC_reference − 0.5).

| Held-out generator | Reference AUROC | Cost of transfer [95% CI] | Retained | Probe selected | Outer-CV estimate |
|---|---|---|---|---|---|
| GPT-3.5-turbo | 0.795 | +0.028 [−0.002, +0.059] | 110% | final/L19/C=0.01 | 0.878 |
| GPT-4 | 0.782 | +0.038 [+0.011, +0.066] | 113% | final/L18/C=0.01 | 0.882 |
| Llama-2-13B-chat | 0.911 | −0.014 [−0.023, −0.006] | 97% | final/L19/C=0.01 | 0.874 |
| Llama-2-70B-chat | 0.883 | −0.009 [−0.015, −0.003] | 98% | final/L19/C=0.01 | 0.877 |
| Llama-2-7B-chat | 0.855 | −0.023 [−0.039, −0.007] | 94% | final/L18/C=0.01 | 0.880 |
| Mistral-7B-instruct | 0.891 | −0.030 [−0.044, −0.017] | 92% | final/L17/C=0.01 | 0.876 |

### Reading

- **Transfer is strong.** Probes that never saw a generator score 0.82 to 0.90 on its answers.
  Every lower bound is far above chance, including for GPT-3.5 and GPT-4, whose test sets
  contain only about 42 to 46 hallucinations each.
- **For the Llama-2 and Mistral generators the cost is small.** Leaving the generator out loses
  0.9 to 3.0 AUROC points, keeping 92 to 98% of the signal.
- **For the two GPT generators the fold probe did better than the reference.** For GPT-4 the
  interval excludes zero. One possible explanation, which is **exploratory and not tested**: the
  reference, having seen GPT answers, may partly rely on "GPT-style answer → probably faithful",
  because GPT hallucinates rarely (about 14% of its training answers, against 49 to 68% for the
  others). That cue does not help rank GPT answers against each other. The generator-identity
  baseline in H1 (AUROC 0.736) shows such a cue exists.
- **The selection is stable.** Every fold independently chose position `final`, layer 17 to 19,
  C = 0.01, which is essentially the H1 probe. Every outer estimate (0.874 to 0.882) matches
  H1's 0.879.

### Caveats

- **These test answers overlap the H1 sealed test.** The RAGTruth test split includes H1's 900
  QA answers, 150 per generator. This was disclosed in the pre-registration, together with the
  fact that no per-generator result had been seen.
- **The GPT intervals are wide** because those test sets have few hallucinations, as anticipated
  in the pre-registration.

## Files

Each generator has a folder (e.g. `gpt-4-0613/`) containing:

| File | Contents |
|---|---|
| `result.json` | The fold's decision statistics, cost of transfer, retained share, and the full sealed-test metrics |
| `config.json`, `git.json`, `environment.json` | The run record |
| `selection_scores.csv` | Every nested-CV selection score for the fold |
| `predictions.parquet` | The 450 test answers' ids, labels, fold-probe score (`p_raw`, `p_calibrated`, `predicted`) and the reference's score (`p_reference`). No text. |
| `probe/` | The frozen fold probe (`probe.json`, `probe.safetensors`); its id is verified on load |
| `SOURCE` | The local run folder and artifact these were copied from |

The 12 sealed evaluations (six fold probes, each followed by the reference) are in
[`../sealed_test_log.jsonl`](../sealed_test_log.jsonl), under test sets
`ragtruth:test:generator=<name>`.

## Provenance

| Item | Value |
|---|---|
| Pre-registration and command committed | `5a12ee7`, 2026-10-11 17:02 +0100 |
| Runs (one per generator, sequential) | 2026-10-11 21:54 to 2026-10-12 about 05:50 +0100, all at `5a12ee7` |
| Reader model and features | `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f2…`, w8; segment `ragtruth-w8` (fingerprint `2684ca4468b02994`) |
| Reference | H1 probe `5e660dc32f47b7e0…` |

**`git.json` reports `"dirty": true` for every fold.** The only uncommitted change at the time
was `pyproject.toml`: the researcher's edits to its description and comments and the order of
the two PyTorch index entries. No source code, configuration read by the code, or dependency
differed from `5a12ee7`.

## Reproduce

Every reported number can be recomputed from the `predictions.parquet` files, together with the
`group_key` of each example in the prepared RAGTruth table.

The run itself was produced by:

```bash
uv run daimonion probe logo --model llama-3.1-8b --precision w8 --reference artifacts/probes/llama-3.1-8b-w8/reader-ragtruth/5e660dc32f47b7e0
```

Re-running it would refit the folds. The selection is deterministic, but each new artifact gets a
new id, because the id covers its creation time and run folder. The sealed-test guard then refuses
the new artifact on these test sets, since that would be a second look. This is deliberate.
