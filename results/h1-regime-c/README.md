# H1 regime C: the frozen probe against Lynx-8B on unseen datasets (HaluBench)

**Question.** Does the H1 reader-mode probe stay non-inferior to Lynx-8B on datasets it never
saw? The probe was trained only on RAGTruth and is applied frozen.

The plan is pre-registered in
[`configs/preregistration/h1_regime_c.yaml`](../../configs/preregistration/h1_regime_c.yaml).
It was committed at `470e2f6` (2026-10-14 21:01 +0100), before the probe was scored on any
HaluBench data.

## Result: not non-inferior on either test set; Lynx is clearly better

The decision rule:

- non-inferior if the difference AUROC(probe) − AUROC(Lynx) is credibly above −0.05;
- paired grouped bootstrap, 5,000 resamples;
- Holm across the two test sets, one-sided family-wise α = 0.05.

| Test set | n (hallucinated) | Probe AUROC | Lynx AUROC | Difference [95% CI] | Holm p | Non-inferior |
|---|---|---|---|---|---|---|
| FinanceBench | 1,000 (500) | **0.552** [0.517, 0.587] | 0.751 [0.721, 0.781] | **−0.199** [−0.244, −0.155] | 1.000 | ❌ |
| HaluEval (QA) | 10,000 (5,000) | **0.742** [0.732, 0.752] | 0.909 [0.903, 0.915] | **−0.167** [−0.176, −0.157] | 1.000 | ❌ |

Both intervals lie wholly below zero: Lynx is better, not merely "not shown to be equal".

**Secondary (not tested).** The probe's TPR at Lynx's own hard-label FPR:

| Test set | Lynx: TPR at FPR | Probe: TPR at that FPR |
|---|---|---|
| FinanceBench | 0.732 at 0.302 | 0.354 |
| HaluEval | 0.829 at 0.118 | 0.332 |

### Reading

1. **The probe is a specialist.** It has scored three ways on three kinds of data:

   | Data | Result |
   |---|---|
   | In domain (RAGTruth test, H1 regime A) | Matched Lynx (0.879 vs 0.880) |
   | Unseen writers within RAGTruth (H3b) | Transferred well (0.82–0.90) |
   | Unseen datasets (here) | Falls to 0.74, and to 0.55 on FinanceBench, close to chance |

   Transfer across generators and transfer across datasets are evidently different problems. The
   probe captures signal specific to RAGTruth's documents and kinds of error, not a
   dataset-independent notion of "unsupported".
2. **Lynx generalises.** It was trained on diverse sources, and it holds up exactly where the
   frozen probe does not.
3. **Together with H5:** a probe trained on the target task's own labels matched (H1-A) or beat
   (H5 vs Lynx on SQuAD) the judge. A probe moved, frozen, to a new domain does not. A probe needs
   labelled data from the domain it is used in. Regime B and H3a measure how much.

### Caveats

- **HaluBench's hallucinations are synthetic perturbations** of correct answers (FinanceBench
  by GPT-4o; HaluEval by ChatGPT). This was fixed in advance.
- **HaluBench is Lynx's home ground.** It was built by Lynx's authors (Ravi et al., 2024), with the
  same answer-perturbation approach they used to create Lynx's training data. This favours Lynx.
  Checked against the Lynx paper (Ravi et al., 2024, arXiv 2407.08488 v2): its account of the
  training data (Section 3.3) builds it from the training splits of RAGTruth, DROP, CovidQA and
  PubMedQA, and lists neither FinanceBench nor HaluEval. The paper never states that either was
  held out, however, and its introduction names FinanceBench among the datasets it sourced
  examples from. So FinanceBench and HaluEval were very probably, but not certainly, outside Lynx's
  training data. It qualifies the comparison. It cannot explain the probe's near-chance AUROC on
  FinanceBench.
- **HaluEval's hallucinated answers carry a known style and length cue,** which either method
  could exploit. This is reported, not corrected.

## Files

| Folder | Contents |
|---|---|
| `sealed-test-financebench/`, `sealed-test-halueval/` | `metrics.json` and `predictions.parquet` (ids, labels, probe scores) for the frozen probe, plus run records |
| `comparison/` | `results.json` (both non-inferiority tests, Holm, per-set AUROCs and TPR at Lynx's FPR) and run records |
| `lynx/` | `judgements.parquet` (the 11,000 items' verdicts, P(FAIL) and parse details; Lynx's reasoning text removed) and `manifest.json` |

The probe itself is the H1 artifact, already committed in
[`../h1-regime-a/probe/`](../h1-regime-a/probe/). The two evaluations are in
[`../sealed_test_log.jsonl`](../sealed_test_log.jsonl), under `halubench:test:FinanceBench:2684ca4468b02994` and
`halubench:test:halueval:2684ca4468b02994`, each with `retest: false`.

## Provenance

| Item | Value |
|---|---|
| Pre-registration and code | `470e2f6`, 2026-10-14 21:01 +0100 |
| Features | Llama-3.1-8B-Instruct @ `0e9e39f2…`, w8, reader-evaluative-v1. Segment `halubench-w8`: all 14,900 HaluBench items, inputs up to 8,192 tokens, none excluded |
| Probe | H1 artifact `5e660dc32f47b7e0…`, unchanged |
| Lynx | the HaluBench judgements of September 2026 (all 14,900 scored). No accuracy figure had been computed before this test |
| Sealed tests and comparison | 2026-10-15, at `470e2f6` |

Every run's `git.json` reports `"dirty": true`. The only uncommitted change was the
researcher's metadata edits to `pyproject.toml`; no source code or dependency differed.

## Reproduce

```bash
uv run daimonion extract --model llama-3.1-8b --dataset halubench --mode reader --max-tokens 8192 --token-budget 8192
uv run daimonion probe test --artifact artifacts/probes/llama-3.1-8b-w8/reader-ragtruth/5e660dc32f47b7e0 --dataset halubench --subset FinanceBench
uv run daimonion probe test --artifact artifacts/probes/llama-3.1-8b-w8/reader-ragtruth/5e660dc32f47b7e0 --dataset halubench --subset halueval
uv run daimonion compare-lynx-family --dataset halubench --lynx-run halubench-all --predictions FinanceBench=<run>/predictions.parquet --predictions HaluEval=<run>/predictions.parquet
```
