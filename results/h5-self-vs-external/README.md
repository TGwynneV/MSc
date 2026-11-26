# H5: self-knowledge vs external judgement on identical answers (SQuAD 2.0)

**Question (non-directional).** Take the same answers, written by Llama-3.1-8B. Does the generating
model's own hidden state (self mode, endogenous) detect its hallucinations better or worse than
detectors that read the finished answer from outside (reader mode, exogenous, and the Lynx judge)?

The plan is pre-registered in
[`configs/preregistration/h5_self_vs_external.yaml`](../../configs/preregistration/h5_self_vs_external.yaml).
It was committed at `fa46278` (2026-10-13 21:19 +0100), before any reader extraction, reader probe
fit or Lynx run on these answers.

## Design

- **Answers and labels:** the 31,926 SQuAD 2.0 answers and confirmatory rule labels from H4.
  Unlabelled answers are excluded. That leaves 19,264 training answers and 11,630 sealed-test
  answers, of which 5,685 are answerable (163 hallucinated).
- **Identical items:** each labelled answer also became a reader-mode example (document, question,
  generated answer, label) with the same ids, groups (Wikipedia article) and splits.

| Detector | What it reads | Trained on | Selected | Outer-CV AUROC |
|---|---|---|---|---|
| **S_self** | Llama's own states while answering (H4 probe, reused unchanged) | SQuAD training answers | answer_mean / L15 / C = 0.01 | 0.867 |
| S_early | Llama's state before the answer (H4-early probe, reused unchanged) | SQuAD training answers | pre_answer / L17 / C = 0.01 | 0.837 |
| **R_llama** | Llama reading its own finished answer | Same pool, H1 procedure | final / L23 / C = 0.01 | 0.872 [0.855, 0.887] |
| **R_qwen** | Qwen2.5-7B reading the answer (different family) | Same pool, H1 procedure | final / L22 / C = 0.01 | 0.888 [0.873, 0.903] |
| **J_lynx** | Lynx-8B, P(FAIL), model-card prompt | Not trained on SQuAD (zero-shot) | — | — |

The reader probes were selected stably. The Llama reader's outer folds chose final / L17–22, and
Qwen's chose final / L20–22. Lynx judged all 11,630 test answers with none unparseable (1,861 FAIL),
so no answer was excluded from the paired comparison.

**Decision rule.**

- **Population:** answerable test questions only, which removes the unanswerability shortcut found
  in H4.
- **Contrasts:** S_self − R_llama, S_self − R_qwen and S_self − J_lynx.
- **Inference:** paired grouped bootstrap (groups = article), 5,000 resamples, two-sided, Holm at
  family-wise α = 0.05.
- **Reporting:** each contrast's sign: self better, external better, or no detectable difference.

## Result

### Primary (answerable questions: 5,685 answers, 163 hallucinated)

| Contrast | Difference [95% CI] | p (two-sided) | Holm p | Decision |
|---|---|---|---|---|
| S_self − R_llama | −0.017 [−0.055, +0.017] | 0.338 | 0.676 | No detectable difference |
| S_self − R_qwen | −0.018 [−0.057, +0.020] | 0.342 | 0.676 | No detectable difference |
| S_self − J_lynx | **+0.166** [+0.115, +0.214] | 0.0004 | 0.0012 | **S_self better** |

### Every detector by stratum (secondary)

AUROC [95% CI], and AUPRC with its prevalence:

| Detector | Answerable (prevalence 0.029) | Unanswerable (prevalence 0.372) | All test answers (prevalence 0.204) |
|---|---|---|---|
| S_self | 0.803 [0.768, 0.832] · AUPRC 0.243 | 0.996 · 0.991 | 0.912 · 0.763 |
| S_early | 0.760 [0.725, 0.787] · 0.089 | 0.891 · 0.782 | 0.857 · 0.597 |
| R_llama | 0.820 [0.785, 0.851] · 0.154 | 0.993 · 0.983 | 0.917 · 0.759 |
| R_qwen | 0.821 [0.783, 0.854] · 0.181 | 0.996 · 0.991 | 0.929 · 0.801 |
| J_lynx | 0.636 [0.592, 0.682] · 0.055 | 0.572 · 0.526 | 0.640 · 0.376 |

Other contrasts on answerable questions (secondary, not tested):

| Contrast | Difference [95% CI] |
|---|---|
| R_llama − R_qwen (same vantage point, different model) | −0.001 [−0.024, +0.024] |
| S_self − S_early (after vs before the answer) | +0.043 [+0.015, +0.071] |
| S_early − R_llama | −0.060 [−0.092, −0.032] |
| S_early − R_qwen | −0.061 [−0.095, −0.030] |
| S_early − J_lynx | +0.123 [+0.066, +0.177] |
| R_llama − J_lynx | +0.183 [+0.133, +0.232] |
| R_qwen − J_lynx | +0.184 [+0.137, +0.232] |

On all test answers, R_qwen is slightly better than S_self (−0.017 [−0.023, −0.010]). On
unanswerable questions, S_self and both readers are almost perfect (0.993–0.996).

### Reading

1. **Generating the answer gives no detectable advantage over reading it.** The interpretation was
   fixed in advance: S_self − R_llama isolates the vantage point, because it is the same model on
   the same answers. That difference is −0.017, with an interval centred near zero. The model's
   states while writing an answer carry about as much error signal as its states while reading it
   back. A different model reading the answer (Qwen) does as well (R_llama − R_qwen = −0.001). With
   only 163 hallucinations, "no detectable difference" is not evidence of equality, as fixed in
   advance.
2. **Before the answer is written, the signal is weaker than after.** The pre-answer probe trails
   every after-the-answer probe by 0.04–0.06. Early warning costs some accuracy.
3. **Every trained probe beats Lynx by a wide margin** (+0.17 to +0.18), but the comparison is not
   like for like:
   - the probes were trained on 19,264 labelled SQuAD answers, while Lynx is zero-shot;
   - Lynx judges whether an answer is *supported* by the passage, but these labels record whether
     it is *correct*.

   On unanswerable questions Lynx is near chance (0.572): an invented answer copied from the
   passage is "supported". See the exploratory analysis below. H1 regime A is the like-for-like
   comparison with Lynx, and there the two tied.
4. **AUPRC (descriptive).** On answerable questions S_self has the highest AUPRC (0.243, against
   0.154 and 0.181 for the readers), although its AUROC is slightly lower. It ranks its most
   confident flags more precisely. This was not tested and rests on 163 positives.

### Exploratory analysis (post hoc)

[`exploratory-supported-yet-wrong/`](exploratory-supported-yet-wrong/README.md) asks whether
Lynx's misses are "supported but wrong" answers. It finds that this fully explains Lynx's failure
on unanswerable questions, but only part of its weakness on answerable ones.

## Files

| Path | Contents |
|---|---|
| `reader-fits/<R_llama, R_qwen>/` | Reader-probe fit records (`result.json`, `selection_scores.csv`, `outer_predictions.parquet`, `run.log`) and the frozen `probe/` (its id is verified on load) |
| `sealed-tests/<R_llama, R_qwen>/` | `metrics.json` and `predictions.parquet` (ids, labels, scores) from each reader probe's single sealed evaluation |
| `comparison/` | `comparison.json` (the Holm family, every detector and pairwise contrast per stratum) and `scores.parquet` (all five detectors' scores per test answer) |
| `lynx/` | `judgements.parquet` (all 11,630 test answers: verdict, P(FAIL), parse details; Lynx's reasoning removed) and `manifest.json` |
| `secondary/` | `auprc.py` and `auprc.json` (AUPRC with prevalence per stratum) |
| `derived_dataset_counts.json` | Size, hallucinations and answerable counts of the reader-mode dataset, per split |
| `exploratory-supported-yet-wrong/` | The post hoc "supported but wrong" analysis |

The self-probes' scores are those of H4, reused unchanged; their artifacts and sealed tests are in
[`../h4-self-mode/`](../h4-self-mode/README.md). The two reader probes are each logged once in
[`../sealed_test_log.jsonl`](../sealed_test_log.jsonl). Each has its own test-set id, because each
reader's features carry their own fingerprint.

## Provenance

| Item | Value |
|---|---|
| Pre-registration and tooling | `fa46278` (2026-10-13 21:19 +0100) |
| Reader extractions, reader probe fits, Lynx | Overnight 2026-10-13 to 14, at `fa46278` |
| Sealed tests and comparison | 2026-10-14 08:48 +0100, at `fa46278` |
| Models | Llama-3.1-8B-Instruct @ `0e9e39f2…` (generator and reader), Qwen2.5-7B-Instruct @ `a09a3545…` (reader), Lynx-8B @ `5523f869…`, all w8 |
| Features | segment `squad_v2-answers-llama-3.1-8b-w8` (Llama reader fingerprint `2684ca4468b02994`, Qwen `6376bceb1986dab9`); self features from H4 (`e507e98e6c823f22`) |

Every run's `git.json` reports `"dirty": true`. The only uncommitted change was the researcher's
metadata edits to `pyproject.toml`.

## Reproduce

```bash
uv run daimonion data derive-answers --model llama-3.1-8b --dataset squad_v2 --precision w8
uv run daimonion extract --model llama-3.1-8b --dataset squad_v2-answers-llama-3.1-8b --mode reader
uv run daimonion extract --model qwen2.5-7b --dataset squad_v2-answers-llama-3.1-8b --mode reader
uv run daimonion probe fit --model llama-3.1-8b --dataset squad_v2-answers-llama-3.1-8b --precision w8 --mode reader
uv run daimonion probe fit --model qwen2.5-7b --dataset squad_v2-answers-llama-3.1-8b --precision w8 --mode reader
uv run daimonion lynx --dataset squad_v2-answers-llama-3.1-8b --split test
uv run daimonion probe test --artifact <reader probe> --dataset squad_v2-answers-llama-3.1-8b   # once per reader
uv run daimonion compare-detectors --dataset squad_v2-answers-llama-3.1-8b --lynx-run squad_v2-answers-llama-3.1-8b-test --detector S_self=<H4 test>/predictions.parquet --detector S_early=<H4-early test>/predictions.parquet --detector R_llama=... --detector R_qwen=... --primary S_self:R_llama --primary S_self:R_qwen --primary S_self:J_lynx
```
