# H1 regime A: reader-mode probe vs Lynx-8B on RAGTruth test (QA)

This is the pre-registered primary endpoint for H1 (non-inferiority to the Lynx-8B judge). The
pre-registration is [`configs/preregistration/h1_regime_a.yaml`](../../configs/preregistration/h1_regime_a.yaml).
It was committed at `9fb8714` (2026-09-29 15:40:50 +0100), before any test-set evaluation.

## Result

| | AUROC | 95% CI (grouped bootstrap) |
|---|---|---|
| Probe (Llama-3.1-8B w8, reader mode, `final`/L19, C=0.01) | **0.8786** | [0.847, 0.906] |
| Lynx-8B (w8, continuous P(FAIL)) | **0.8796** | [0.849, 0.909] |

- **Sample:** n = 900, of which 160 are hallucinated (prevalence 0.178). Groups are `source_id`.
- **Difference (probe − Lynx):** −0.001. Two-sided 95% CI [−0.033, 0.030]. One-sided 95% lower bound **−0.028**.
- **Decision rule:** the probe is non-inferior if the one-sided lower bound is above −δ, with δ = 0.05. This uses a paired grouped bootstrap with 5,000 resamples.
- **Outcome:** **NON-INFERIOR.**

### Operating point (secondary, not part of the decision rule)

| | Threshold | TPR | FPR | Precision |
|---|---|---|---|---|
| Probe at its own threshold (Youden, fitted on inner out-of-fold predictions) | 0.443 | 0.675 | 0.107 | 0.578 |
| Lynx hard PASS/FAIL verdict | — | 0.869 | 0.151 | — |
| Probe at Lynx's FPR (0.151) | — | 0.744 | 0.151 | — |

The two methods rank answers equally well (same AUROC). At Lynx's own operating point, however,
Lynx catches more hallucinations than the probe does at the same false-positive rate.

Other probe test metrics: AUPRC 0.648, Brier score 0.104, ECE 0.082.

### In-distribution estimate and confound baselines (training pool only)

These come from nested grouped cross-validation on the RAGTruth training pool:

- n = 15,090 and 2,515 groups.
- Tasks: QA, Summary and Data2txt.
- Prevalence 0.445.
- Outer folds: 5, seed 0.

The baselines are scored on exactly the same outer folds as the probe.

| Detector | AUROC | 95% CI |
|---|---|---|
| **Probe** (`final`/L19) | **0.879** | [0.873, 0.885] |
| Answer–document word overlap | 0.793 | [0.786, 0.800] |
| Generator identity prior | 0.736 | [0.729, 0.743] |
| Reader log-probability of the answer | 0.712 | [0.702, 0.720] |
| Reader's verbal yes/no | 0.679 | [0.669, 0.689] |
| Answer length | 0.659 | [0.649, 0.668] |

The layer selection was stable. Every outer run chose position `final` with C = 0.01: three
outer runs chose L19 and two chose L18. The final refit chose L19.

**Not yet measured:** the cost comparison (H2). No claim about cost is made from these files.

## Files

| Folder | Contents | Source |
|---|---|---|
| `probe/` | Frozen probe artifact (`probe.json` metadata + fingerprint, `probe.safetensors` weights). Artifact id `5e660dc32f47b7e0…` | `artifacts/probes/llama-3.1-8b-w8/reader-ragtruth/5e660dc32f47b7e0/` |
| `fit/` | `result.json` (selection, outer estimate, calibration), `selection_scores.csv` (every Stage A/B inner score), `outer_predictions.parquet` (out-of-fold probe scores, 15,090 rows), run config/git/environment/log | `runs/20260929-152451-fit-reader-llama-3.1-8b-ragtruth` |
| `baselines/` | `baselines.csv` and run config/git/environment | `runs/20260929-172430-baselines-reader-llama-3.1-8b-ragtruth` |
| `sealed-test/` | `metrics.json`, `predictions.parquet` (900 rows: raw and calibrated scores, predicted label), run config/git/environment | `runs/20260929-171150-test-reader-llama-3.1-8b-ragtruth-QA` |
| `lynx/` | `judgements.parquet` (all 2,700 RAGTruth test rows: verdict, parse method, P(FAIL), token counts), `manifest.json` (revision, decoding, PASS/FAIL token ids) | `data/baselines/lynx-8b-w8/ragtruth-test/` |
| `comparison/` | `h1_result.json` (the non-inferiority decision) and run config/git/environment | `runs/20260929-171211-h1-ragtruth-ragtruth-test` |

Lynx's free-text reasoning (`raw_output`) is left out of `lynx/judgements.parquet` because it quotes
the source documents. Every other column is kept, and all 2,700 rows parsed successfully.


## Runtimes and timeline

Run directory names are UTC; the times below are in BST (+0100).

| Step | Time | Code commit | Working tree |
|---|---|---|---|
| Pre-registration committed | 15:40:50 | `9fb8714` | — |
| Probe fit (training pool only) | 16:24 → 17:47 | `9fb8714` | clean |
| Sealed test, run once (`retest: false`) | 18:11:53 | `a379611` | clean |
| H1 comparison | 18:12 | `a379611` | clean |
| Baselines re-run through versioned `probe baselines` command | 18:24 | `1a3be29` | clean |

Other:
- **Sealed-test log:** the single access to this test set is recorded in [`../sealed_test_log.jsonl`](../sealed_test_log.jsonl).
- **Models:**
  - Reader: `meta-llama/Llama-3.1-8B-Instruct` at revision `0e9e39f2…`, w8 precision.
  - Judge: `PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct` at revision `5523f869…`, w8 precision.
- **Features:** segment `data/features/2684ca4468b02994/ragtruth-w8` (17,790 rows, kept local).


## Reproduce

This needs the local feature store and the Lynx judgements. Run from the repository root:

```bash
uv run daimonion probe fit --model llama-3.1-8b --dataset ragtruth --precision w8 --mode reader
uv run daimonion probe baselines --model llama-3.1-8b --dataset ragtruth --precision w8
uv run daimonion probe test --artifact <artifact dir> --dataset ragtruth --split test --subset QA --note "reproduction"
uv run daimonion compare-lynx --predictions <test run>/predictions.parquet --dataset ragtruth --lynx-run ragtruth-test --delta 0.05
```

Re-evaluating **this same artifact** is permitted. The sealed-test log records it with
`retest: false`, because it reproduces the same numbers. Evaluating a **different** artifact on
this test set is refused unless `--allow-retest` is passed, and the log then records it with
`retest: true`.
