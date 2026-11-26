# H1 regime B and H3a: in-domain probes vs Lynx, and the cross-dataset transfer matrix

Both analyses are built on one set of probe fits. Each probe was trained by the full H1 procedure
*within* one HaluBench dataset. The plan is pre-registered in
[`configs/preregistration/h1b_h3a_in_domain_and_transfer.yaml`](../../configs/preregistration/h1b_h3a_in_domain_and_transfer.yaml),
committed at `dd4b2a5` (2026-10-16), before any probe was trained on HaluBench. Its dated
amendment of 2026-10-18 records the polarity-guard fix described under *Conduct* below.

## In-domain probes (nested grouped CV within each dataset)

HaluBench has no training split. Every item was therefore scored by a probe that never saw its
group (passage + question), and the final refit on the whole dataset is the frozen probe used in
the transfer matrix.

| Dataset | Items | Selected | In-domain AUROC (outer CV) |
|---|---|---|---|
| DROP | 1,000 | answer_last / L31 / C = 0.01 | 0.969 [0.960, 0.977] |
| covidQA | 1,000 | answer_mean / L13 / C = 0.1 | 0.984 [0.977, 0.991] |
| pubmedQA | 1,000 | final / L18 / C = 0.01 | 0.917 [0.901, 0.935] |
| FinanceBench | 1,000 | answer_last / L16 / C = 0.01 | 0.722 [0.690, 0.753] |
| HaluEval | 10,000 | answer_last / L12 / C = 0.01 | 0.998 [0.997, 0.999] ⚠️ |
| *RAGTruth (H1 probe)* | *15,090* | *final / L19 / C = 0.01* | *0.879 [0.873, 0.885]* |

⚠️ **HaluEval is artefact-dominated.** In an exploratory, post hoc check
([`exploratory_length_overlap_check.json`](exploratory_length_overlap_check.json)), **answer length
alone separates its classes with AUROC 0.970**: the median hallucinated answer is 58 characters,
against 12 for a faithful one, because ChatGPT wrote the fake answers on instruction. Length alone
scores 0.50–0.53 on DROP, covidQA, pubmedQA and FinanceBench, so their in-domain results are not
length effects.

## H1 regime B: in-domain probes vs Lynx on Lynx's source domains

The pre-registered test:

- **decision:** non-inferior if AUROC(probe) − AUROC(Lynx) is credibly above −0.05;
- **inference:** paired grouped bootstrap, 5,000 resamples;
- **multiplicity:** Holm across the three datasets, one-sided α = 0.05.

| Dataset | Probe | Lynx | Difference [95% CI] | Holm p | Non-inferior |
|---|---|---|---|---|---|
| DROP | **0.969** [0.960, 0.977] | 0.701 [0.668, 0.735] | **+0.268** [+0.232, +0.303] | 0.0006 | ✅ (probe better) |
| covidQA | 0.984 [0.977, 0.990] | 0.983 [0.974, 0.991] | +0.001 [−0.008, +0.011] | 0.0006 | ✅ |
| pubmedQA | **0.917** [0.899, 0.934] | 0.888 [0.866, 0.910] | **+0.029** [+0.008, +0.052] | 0.0006 | ✅ (probe better) |

**Secondary (descriptive; regime C already settled these datasets):**

- **FinanceBench:** 0.722 vs Lynx 0.751, difference −0.029 [−0.068, +0.011]. Not shown within
  the 0.05 margin.
- **HaluEval:** 0.998 vs 0.909, an artefact (see above).

**Reading.** Given in-domain training data, the probe matches or beats Lynx on all three of
Lynx's own source domains. This resolves regime C: the frozen probe's collapse out of domain
reflects **missing domain data, not a limitation of probing**. FinanceBench is the exception. With
in-domain data the probe rises from 0.552 (frozen, regime C) to 0.722, but it still trails Lynx
slightly.

## H3a: cross-dataset transfer (frozen probe trained on X, tested on Y)

Each cell is a sealed evaluation. A cell **transfers** if its AUROC is credibly above 0.5
(grouped bootstrap, 5,000 resamples, Holm across all 30 cells, one-sided α = 0.05).

| Trained on ↓ / tested on → | RAGTruth | DROP | covidQA | pubmedQA | FinanceBench | HaluEval |
|---|---|---|---|---|---|---|
| **RAGTruth** | *[0.879]* | 0.608 | 0.899 | 0.653 | 0.552 | 0.742 |
| **DROP** | 0.569 | *[0.969]* | 0.700 | 0.816 | 0.549 | 0.980 |
| **covidQA** | 0.792 | 0.572 | *[0.984]* | 0.773 | 0.546 | 0.981 |
| **pubmedQA** | 0.722 | 0.617 | 0.905 | *[0.917]* | 0.555 | 0.873 |
| **FinanceBench** | 0.645 | **0.397 ✗** | 0.829 | 0.813 | *[0.722]* | 0.784 |
| **HaluEval** | **0.460 ✗** | **0.529 ✗** | 0.910 | 0.651 | 0.558 | *[0.998]* |

*[Diagonal]* = in-domain estimate. RAGTruth is tested on its official test split (2,700); HaluBench
datasets are tested on all their items. **27 of 30 cells transfer**, and three do not:

| Cell | AUROC | Holm p |
|---|---|---|
| FinanceBench → DROP | 0.397 | 1.0 (below chance) |
| HaluEval → RAGTruth | 0.460 | 1.0 (below chance) |
| HaluEval → DROP | 0.529 | 0.155 |

**Retained share** (secondary) is (AUROC − 0.5) / (the target's in-domain AUROC − 0.5): how much
of the target's own in-domain signal a probe trained elsewhere recovers.

| Trained on ↓ / tested on → | RAGTruth | DROP | covidQA | pubmedQA | FinanceBench | HaluEval |
|---|---|---|---|---|---|---|
| RAGTruth | — | 0.23 | 0.82 | 0.37 | 0.23 | 0.49 |
| DROP | 0.18 | — | 0.41 | 0.76 | 0.22 | 0.96 |
| covidQA | 0.77 | 0.15 | — | 0.66 | 0.21 | 0.97 |
| pubmedQA | 0.58 | 0.25 | 0.84 | — | 0.25 | 0.75 |
| FinanceBench | 0.38 | −0.22 | 0.68 | 0.75 | — | 0.57 |
| HaluEval | −0.11 | 0.06 | 0.85 | 0.36 | 0.26 | — |

**Reading.**

1. **"Above chance" is a low bar.** Most transfer is partial. Typical cells keep a quarter to
   three quarters of the target's in-domain signal.
2. **Transfer depends on the pair.**
   - RAGTruth, covidQA and pubmedQA, all document-grounded QA with unsupported-content errors,
     share signal well (RAGTruth → covidQA keeps 82%).
   - **DROP and FinanceBench are islands.** No other source recovers more than about 25% of their
     in-domain signal. Both involve numbers, and their in-domain probes chose different positions
     and layers, which suggests that a perturbed number is detected by a different mechanism from
     unsupported text.
3. **Below-chance transfer is real.** The FinanceBench probe's error signal points the opposite way
   on DROP (0.397).
4. **The HaluEval artefact appears throughout.**
   - As a *target* it is easy (0.87–0.98 from most sources): its fabricated answers are long.
   - As a *source* it transfers worst (0.46 on RAGTruth): it learned length, not faithfulness.
   - HaluEval results should not carry weight in any headline.

## Conduct: the polarity guard and the re-run

The first matrix run (`h3a-first-run-stopped/`) stopped at its 22nd cell, FinanceBench → DROP. The
sealed-test polarity guard, which treats an AUROC below 0.4 as a flipped label convention, fired.
Below chance is a legitimate result under H3a's null, so the fix was:

- the guard is switched off for matrix cells and kept on for every confirmatory test;
- a stopped evaluation is now logged before the error is raised.

That stopped cell (0.397) had been computed but not logged. The fix and a dated amendment were
committed (`416dd30`) before the full 30-cell matrix was re-run from scratch. **All 21 cells
completed in the first run reproduced exactly**, and Holm was applied once, to the complete
re-run.

## Files

| Path | Contents |
|---|---|
| `fits/<dataset>/` | Within-dataset fit record (`result.json`, `selection_scores.csv`, `outer_predictions.parquet`), run record, and the frozen `probe/` (its id is verified on load) |
| `regime-b/primary/` | `results.json`: the pre-registered Holm family (DROP, covidQA, pubmedQA) vs Lynx |
| `regime-b/secondary/` | `results.json`: FinanceBench and HaluEval in-domain vs Lynx (descriptive) |
| `h3a-matrix/` | `matrix.json` (all 30 cells, Holm, retained shares, in-domain diagonal) and one `predictions__<train>__<test>.parquet` per cell (ids, labels, scores) |
| `h3a-first-run-stopped/` | Run record of the stopped first run |
| `exploratory_length_overlap_check.json` | Length-only and overlap-only AUROC per dataset (exploratory) |

Lynx's HaluBench judgements for FinanceBench and HaluEval are in
[`../h1-regime-c/lynx/`](../h1-regime-c/lynx/), and the RAGTruth probe in
[`../h1-regime-a/probe/`](../h1-regime-a/probe/). The sealed-test log
([`../sealed_test_log.jsonl`](../sealed_test_log.jsonl)) has 72 entries: the 21 first-run cells,
then the 30 cells of the re-run, each with a note naming this study.

## Provenance

| Item | Value |
|---|---|
| Pre-registration and code | `dd4b2a5` (2026-10-16 14:03 +0100) |
| Within-dataset fits | 2026-10-16, at `dd4b2a5` |
| Regime B comparisons and the first matrix run | 2026-10-18, at `dd4b2a5` |
| Polarity-guard fix and amendment | `416dd30` (2026-10-18 13:15 +0100) |
| Matrix re-run | 2026-10-18, at `416dd30` |
| Features | Llama-3.1-8B-Instruct @ `0e9e39f2…`, w8, reader-evaluative-v1; segments `ragtruth-w8` and `halubench-w8` (fingerprint `2684ca4468b02994`) |

Every run's `git.json` reports `"dirty": true`, solely because of the researcher's uncommitted
metadata edits to `pyproject.toml`.

## Reproduce

```bash
uv run daimonion probe fit --model llama-3.1-8b --dataset halubench --precision w8 --mode reader --pool-split test --subset DROP
uv run daimonion compare-lynx-family --dataset halubench --lynx-run halubench-all --predictions DROP=<fit run>/outer_predictions.parquet --predictions covidQA=... --predictions pubmedQA=...
uv run daimonion probe transfer-matrix --probe NAME=<artifact> ... --test NAME=<dataset>:<split>[:<subset>] ... --in-domain NAME=<fit run> ...
```
