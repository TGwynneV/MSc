# Descriptive curves: ROC for H1-A and precision-recall for H5

**Status: descriptive, post hoc** (9 December 2026). Made after every confirmatory result was known.
The scripts read only saved scores; no detector is refitted and no test is made. They were
committed at `b08393b` before they were run.

## H1-A: where the probe's and Lynx's ROC curves cross

On RAGTruth's 900 question-answering test answers the two detectors have equal AUROCs (0.879 and
0.880), yet at Lynx's own operating point (false-positive rate 15.1%) Lynx flags 86.9% of the
hallucinated answers and the probe 74.4%. The curves therefore cross. The figure shows where:

| Ahead by more than 0.005 in true-positive rate | False-positive rates |
|---|---|
| Probe | 0 to 0.096, and 0.476 to 0.971 |
| Lynx | 0.097 to 0.467 |

The probe ranks better among the answers it scores highest (low false-positive rates); Lynx is
ahead through the middle of the curve, which contains its own operating point.

## H5: where the endogenous probe's AUPRC lead lies

On SQuAD's answerable test questions (5,685 answers, 163 hallucinated, prevalence 0.029):

| Detector | AUPRC (average precision) | Precision at recall 0.10 | 0.25 | 0.50 | 0.75 |
|---|---|---|---|---|---|
| Endogenous probe | 0.243 | 0.588 | 0.360 | 0.135 | 0.064 |
| Llama exogenous probe | 0.154 | 0.340 | 0.204 | 0.123 | 0.078 |
| Qwen exogenous probe | 0.181 | 0.413 | 0.240 | 0.120 | 0.075 |
| Lynx | 0.055 | 0.118 | 0.062 | 0.048 | 0.038 |

The endogenous probe's lead is confined to the answers each detector flags most confidently (low
recall). By recall 0.5 the three probes are level, and at recall 0.75 the exogenous probes are
slightly ahead.

## Checks

Both scripts print their figures against the reported values; all matched (H1-A: AUROCs 0.879 and
0.880, Lynx's TPR 0.869 at FPR 0.151, the probe's TPR 0.744 at that FPR; H5: n = 5,685 with 163
hallucinated, and the four AUPRCs as average precision).

## Files

| Path | Contents |
|---|---|
| `_curves_common.py`, `h1a_roc.py`, `h5_pr.py` | The scripts |
| `fig_h1a_roc.pdf`, `.csv`, `.json` | The ROC figure, both curves on a common FPR grid, and the summary with the ranges above |
| `fig_h5_pr.pdf`, `.csv`, `.json` | The precision-recall figure, precision at fixed recall levels, and the summary |

## Reproduce

```bash
uv run python results/descriptive-curves/h1a_roc.py --predictions results/h1-regime-a/sealed-test/predictions.parquet --lynx-dir data/baselines/lynx-8b-w8/ragtruth-test --out results/descriptive-curves/fig_h1a_roc.pdf
uv run python results/descriptive-curves/h5_pr.py --detector "Endogenous probe=results/h4-self-mode/primary/h4/sealed-test/predictions.parquet" --detector "Llama exogenous probe=results/h5-self-vs-external/sealed-tests/R_llama/predictions.parquet" --detector "Qwen exogenous probe=results/h5-self-vs-external/sealed-tests/R_qwen/predictions.parquet" --strata data/processed/squad_v2-answers-llama-3.1-8b.parquet --lynx-dir data/baselines/lynx-8b-w8/squad_v2-answers-llama-3.1-8b-test --out results/descriptive-curves/fig_h5_pr.pdf
```
