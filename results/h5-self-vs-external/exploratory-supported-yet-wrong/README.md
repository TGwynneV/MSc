# Exploratory: are Lynx's misses in H5 "supported but wrong" answers?

**Status: exploratory, post hoc, descriptive only.** Run on 18 October 2026, after the H5 results were
known, on the H5 sealed-test answers (11,630 labelled SQuAD 2.0 validation answers by
Llama-3.1-8B). No model was run: the analysis reads the saved H5 scores
(`runs/20261014-074948-h5-squad_v2-answers-llama-3.1-8b/scores.parquet`) and Lynx's saved verdicts.
The full H5 write-up is still to come; this folder will sit inside it.

**Question.** Lynx judges whether an answer is *supported* by the passage; the H5 labels record
whether it is *correct*. A wrong answer copied from the passage is supported but wrong. If this
explains Lynx's weakness, Lynx should pass copied wrong answers about as often as correct ones, and
separate correct answers from copied wrong answers worse than from non-copied ones.

**Definition (fixed before running).** An answer is a *passage span* if its normalised text (the
grader's `normalise_answer`) occurs on word boundaries in the normalised passage. Abstentions are
never spans.

## Results

| Stratum | Group | n | Share that are spans | Lynx FAIL rate | Lynx mean P(FAIL) |
|---|---|---|---|---|---|
| Answerable | Correct | 5,522 | 0.89 | 0.049 | 0.053 |
| Answerable | Hallucinated, span | 96 | 1 | 0.208 | 0.208 |
| Answerable | Hallucinated, not span | 67 | 0 | 0.134 | 0.139 |
| Unanswerable | Correct (abstained) | 3,733 | 0 | 0.257 | 0.240 |
| Unanswerable | Hallucinated, span | 1,750 | 1 | 0.262 | 0.265 |
| Unanswerable | Hallucinated, not span | 462 | 0 | 0.314 | 0.315 |

AUROC, correct vs each kind of hallucination (95% grouped-bootstrap interval, 2,000 resamples):

| Stratum | Comparison | Lynx | Self-probe | Llama reader | Qwen reader |
|---|---|---|---|---|---|
| Answerable | Correct vs span | 0.665 [0.616, 0.705] | 0.777 [0.716, 0.823] | 0.791 [0.739, 0.834] | 0.801 [0.750, 0.843] |
| Answerable | Correct vs not span | 0.596 [0.508, 0.685] | 0.840 [0.793, 0.880] | 0.860 [0.832, 0.891] | 0.849 [0.807, 0.889] |
| Unanswerable | Correct vs span | 0.577 [0.529, 0.625] | 0.996 [0.994, 0.997] | 0.993 [0.982, 0.998] | 0.996 [0.994, 0.998] |
| Unanswerable | Correct vs not span | 0.556 [0.500, 0.617] | 0.997 [0.996, 0.998] | 0.996 [0.989, 0.999] | 0.997 [0.996, 0.998] |

**Follow-up, added after seeing the table above** (`passage_coverage.json`). This is the share of
each non-span hallucinated answer's words that occur in the passage:

| Stratum | Non-span hallucinations | Median coverage | Coverage ≥ 0.8 | Coverage = 1 |
|---|---|---|---|---|
| Answerable | 67 | 0.50 | 39% | 10% |
| Unanswerable | 462 | 0.92 | 74% | 41% |

## Reading (for the discussion chapter)

- **Unanswerable questions: consistent with "supported but wrong".** 79% of fabricated answers are
  verbatim passage spans, and most of the rest are drawn almost entirely from the passage. Lynx
  flags them at the same rate as correct abstentions (26% vs 26%). In effect it cannot tell a
  fabricated span from a correct "unanswerable". It also flags a quarter of correct abstentions as
  FAIL.
- **Answerable questions (H5's primary population): only partly consistent.**
  - 59% of the wrong answers (96 of 163) are verbatim spans, and Lynx passes 79% of them. That fits
    the explanation.
  - But Lynx also passes 87% of the non-span wrong answers, about half of whose words are not in the
    passage, and its AUROC is no better on them (0.596 vs 0.665; the intervals overlap). The
    hypothesis's second prediction therefore fails.
  - So "supported but wrong" explains why Lynx misses copied wrong answers, but not its weakness on
    answerable questions as a whole. Another factor is at work, for example that Lynx was trained on
    longer answers than these 4-token ones. That is untested.
- **The probes depend on span status much less.** On answerable questions they lose a little on
  copied wrong answers (self-probe 0.777 vs 0.840) and remain well above Lynx in both groups.

## Files

| File | Contents |
|---|---|
| `supported_yet_wrong.py`, `supported_yet_wrong.json` | The span analysis and its output |
| `passage_coverage.py`, `passage_coverage.json` | The follow-up coverage measure and its output |

Code at commit `5d10f54`. Both scripts are run from the repository root with the project environment,
for example: `uv run python results/h5-self-vs-external/exploratory-supported-yet-wrong/supported_yet_wrong.py out.json`.
