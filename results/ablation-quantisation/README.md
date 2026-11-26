# Quantisation ablation: does w8 change the primary endpoint?

**Question.** Every reported detection result used w8: the reader's weights stored as 8-bit
integers and expanded to bfloat16 on every forward pass. Does that change how well the H1 probe
detects hallucinations? This ablation repeats the primary endpoint (H1 regime A) with the reader's
hidden states computed at full precision (bfloat16). Everything else is held fixed.

The plan is pre-registered in
[`configs/preregistration/ablation_quantisation_h1a.yaml`](../../configs/preregistration/ablation_quantisation_h1a.yaml).
It was committed at `d381781` (2026-11-02 15:57 GMT), before any bf16 feature was extracted.

## Design

- **Features.** The 8B reader does not fit the 16 GB GPU at bf16. The probe reads layer 19, and a
  decoder layer's output depends only on the layers before it. So the reader kept only its first
  19 decoder layers, which compute exactly the bf16 states the full model would at those layers.
  This is tested on a small model in the test suite. All 17,790 RAGTruth items were extracted, as
  in H1, with none excluded.
- **Probe.** The H1 probe's configuration, held fixed rather than re-selected: position final,
  layer 19, C = 0.01. It was fitted by the H1 procedure restricted to that one configuration
  (nested grouped CV for an outer estimate, then a refit on all 15,090 training answers) and
  frozen.
- **Test.** The frozen bf16 probe was scored once on RAGTruth test QA (900 answers, 160
  hallucinated). These are the same items as H1-A's sealed test, and the look was declared in
  advance. The bf16 features carry their own fingerprint, so the test set has its own id in the
  sealed-test log.
- **Decision rule.** Equivalence by two one-sided tests at α = 0.05: the probes are equivalent if
  the 90% interval of AUROC(bf16) − AUROC(w8) lies within ±0.05, H1's margin. Paired grouped
  bootstrap (groups = source document), 5,000 resamples, seed 0.

## Result

### Primary

| | AUROC [95% CI] |
|---|---|
| bf16 probe (`a3b732d6f70f0293`) | 0.878 [0.845, 0.908] |
| w8 probe (H1, `5e660dc32f47b7e0`) | 0.879 [0.847, 0.906] |
| **Difference, bf16 − w8** | **−0.0005**; 90% CI [−0.008, +0.007]; 95% CI [−0.009, +0.008] |
| **Decision** | **Equivalent**: the 90% interval lies far inside ±0.05 |

### Secondary (reported, not tested)

| Measure | bf16 probe on bf16 features | w8 probe on w8 features (H1) | w8 probe on bf16 features, not refitted |
|---|---|---|---|
| Outer-CV AUROC (training pool) | 0.879 [0.873, 0.886] | 0.879 [0.873, 0.885] | — |
| Test AUROC | 0.878 | 0.879 | 0.876 [0.843, 0.906] |
| AUPRC (prevalence 0.178) | 0.652 | 0.648 | 0.645 |
| Brier score | 0.103 | 0.104 | 0.115 |
| Expected calibration error | 0.083 | 0.082 | 0.123 |
| TPR / FPR at the probe's own threshold | 0.706 / 0.112 | 0.675 / 0.107 | 0.756 / 0.155 |

**Feature agreement.** The cosine similarity between bf16 and w8 features at final / L19, per test
answer (n = 900): minimum 0.9951, 1st percentile 0.9969, median 0.9991.

## Reading

1. **w8 did not affect the primary endpoint.** The bf16 and w8 probes rank the 900 test answers
   almost identically. The difference is about a twentieth of a percentage point, and its interval
   is a sixth of the margin wide. Every outer fold also selected the same configuration at both
   precisions. As fixed in advance, the precision caveat on the detection results is narrowed
   accordingly.
2. **A probe can move between precisions for ranking, but not for calibrated probabilities.**
   Applied unchanged to bf16 features, the w8 probe ranks almost as well (0.876). Its calibrated
   probabilities shift, however: the calibration error rises from 0.08 to 0.12, and at its fixed
   threshold it flags more answers. A deployment that changes precision should refit the
   calibration, even if it keeps the probe.
3. **Scope, as fixed in advance.** This tests one probe configuration on one dataset. The feature
   agreement (cosine of 0.995 or above for every test answer at layer 19) speaks more broadly, but
   it does not show that w8 leaves every layer and every probe unaffected. The cost results are a
   separate matter: there w8 did matter, and H2-parity measured the comparison at bf16
   ([`../h2-cost/`](../h2-cost/README.md)).

## Files

| Path | Contents |
|---|---|
| `fit/` | The bf16 fit record (`result.json`, `selection_scores.csv`, `outer_predictions.parquet`, `run.log`, run configuration) |
| `probe/` | The frozen bf16 probe (its id is verified on load) |
| `sealed-test/` | `metrics.json` and `predictions.parquet` from the bf16 probe's single sealed evaluation |
| `equivalence/` | `equivalence.json`: the paired TOST against the H1 w8 predictions ([`../h1-regime-a/sealed-test/`](../h1-regime-a/sealed-test/)) |
| `secondary-w8-probe-on-bf16/` | The frozen w8 H1 probe scored on the bf16 features: a declared retest, logged with its ignored fingerprint key (`precision`) |
| `feature-agreement/` | `summary.json` and the per-answer `cosine.parquet` |
| `feature-segment-manifest.json` | The bf16 feature segment's manifest: fingerprint `464246065754424e`, 19 decoder layers, environment |

Both evaluations on the bf16 test set appear in [`../sealed_test_log.jsonl`](../sealed_test_log.jsonl).
The bf16 probe's is the first entry for that test set; the w8 probe's follows with
`retest: true`, as declared in the pre-registration.

## Provenance

| Item | Value |
|---|---|
| Pre-registration | `d381781` (2026-11-02 15:57 GMT) |
| Tooling | `43924d9` (2026-11-02 16:06 GMT) |
| bf16 extraction | 2026-11-02 16:08 to 16:35 GMT, at `43924d9` |
| Fit, sealed test, comparison, secondaries | 2026-11-02 16:35 to 16:38 GMT. The runs record `b822ff6`, which changed only `results/` after `43924d9` |
| Model | Llama-3.1-8B-Instruct @ `0e9e39f2…`, first 19 decoder layers, bf16 |

Every run's `git.json` reports `"dirty": true`. The only uncommitted change was the researcher's
metadata edits to `pyproject.toml`.

## Reproduce

```bash
uv run daimonion extract --model llama-3.1-8b --dataset ragtruth --mode reader --precision bf16 --keep-layers 19
uv run daimonion probe fit --model llama-3.1-8b --dataset ragtruth --precision bf16 --mode reader --keep-layers 19 --position final --layer L19 --c-grid 0.01
uv run daimonion probe test --artifact <bf16 probe> --dataset ragtruth --split test --subset QA --keep-layers 19
uv run daimonion compare-probes --a <bf16 test>/predictions.parquet --b results/h1-regime-a/sealed-test/predictions.parquet --dataset ragtruth --margin 0.05 --alpha 0.05
uv run daimonion probe test --artifact <H1 w8 probe> --dataset ragtruth --split test --subset QA --keep-layers 19 --features-precision bf16 --allow-retest
uv run daimonion probe feature-agreement --model llama-3.1-8b --dataset ragtruth --position final --layer L19 --precision-a w8 --precision-b bf16 --keep-layers-b 19 --split test --subset QA
```
