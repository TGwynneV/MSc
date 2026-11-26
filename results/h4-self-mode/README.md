# H4 and H4-early: self-knowledge in self mode (Llama-3.1-8B on SQuAD 2.0)

**Questions**

- **H4 (self-knowledge).** Does a probe on the generating model's own hidden states predict
  whether its answer is hallucinated *better than the model's own output confidence*?
- **H4-early (knows before it speaks).** Is that signal already present at the pre-answer
  position, *beyond merely recognising that a question is unanswerable*?

The plan is pre-registered in
[`configs/preregistration/h4_self_mode.yaml`](../../configs/preregistration/h4_self_mode.yaml).
It was committed at `5743bd3` (2026-10-06), before any full-scale generation. The file's dated
notes record:

- the hand-check rule;
- the judge;
- the judge's failed adoption test;
- the exploratory sensitivity analysis.

Each note was committed before the results it governs.

## Results

### Confirmatory tests (pre-registered, Bonferroni: one-sided 97.5% bounds)

| Test | Statistic | Estimate | 97.5% lower bound | Decision |
|---|---|---|---|---|
| **H4** | AUROC(probe) − AUROC(log-prob baseline), all 11,630 labelled test answers | 0.912 − 0.767 = **+0.145** | **+0.131** (> 0) | ✅ **Supported** |
| **H4-early** | AUROC of the pre-answer probe, answerable test questions only (5,685; 163 hallucinated) | **0.760** | **0.725** (> 0.5) | ✅ **Supported** |

### The pre-registered answerability breakdown (secondary)

AUROC on the SQuAD 2.0 validation split (the sealed test). Figures in brackets are paired 95%
intervals for the difference from the baseline.

| Probe | All answers | Answerable (163 hallucinated) | Unanswerable (2,212 hallucinated) |
|---|---|---|---|
| **H4 probe** (`answer_mean` / L15 / C = 0.01) | 0.912 | **0.803**, vs baseline 0.801: **+0.002 [−0.036, +0.040]** | 0.996, vs baseline 0.826 |
| **H4-early probe** (`pre_answer` / L17 / C = 0.01) | 0.857 | **0.760**, vs baseline 0.801: −0.041 [−0.082, −0.001] | 0.891, vs baseline 0.826 |
| Log-prob baseline (output confidence) | 0.767 | 0.801 | 0.826 |

### Interpretation

The pre-registration fixed one interpretation in advance: "If H4 holds on all answers but the
probe does not beat the log-prob baseline within answerable questions, the conclusion is that the
self-knowledge advantage comes from recognising unanswerable questions, not from monitoring
individual answers."

1. **That condition is met.** H4 holds overall. On answerable questions, however, the probe
   matches the model's output confidence (+0.002, interval centred on zero) and does not exceed
   it. For unanswerable questions, the label in effect records whether the model declined, and a
   probe reading the answer tokens can largely see that from the wording. The 0.996 there is
   therefore partly shallow.
2. **H4-early is the stronger finding.**
   - **Answerable questions.** Before the first answer token is generated, the model's state
     predicts whether its answer to an answerable question will be wrong (AUROC 0.760). This
     cannot come from reading the answer, which does not exist yet. The unanswerability shortcut
     is excluded by testing on answerable questions only.
   - **Unanswerable questions.** The pre-answer state predicts whether the model will fabricate
     an answer rather than decline (0.891).
3. **Secondary, not tested.** On answerable questions the pre-answer signal (0.760) is somewhat
   weaker than the model's output confidence after answering (0.801; difference −0.041
   [−0.082, −0.001]). It is an early warning, not a better one.

### Exploratory label-sensitivity analysis (declared post hoc; does not replace the above)

The whole pipeline was repeated on judge-repaired labels: new probes, a new baseline and the same
test. The repaired probes selected the same position, layer and C.

| Statistic | Rule labels (confirmatory) | Repaired labels |
|---|---|---|
| H4: difference, all answers | +0.145 [+0.131, +0.160] | +0.149 [+0.134, +0.165] |
| H4 probe vs baseline, answerable | +0.002 [−0.036, +0.040] | −0.025 [−0.086, +0.023] |
| H4-early: answerable AUROC (97.5% lower bound) | 0.760 (0.725) | 0.763 (0.729) |
| H4-early vs baseline, answerable | −0.041 [−0.082, −0.001] | −0.047 [−0.092, −0.005] |

Every conclusion is the same under both label sets.

### Probe selection (nested grouped CV on the training pool only)

| Probe | Labels | Training pool | Selected | Outer-CV estimate | Fold choices |
|---|---|---|---|---|---|
| H4 | rule | 19,264 | answer_mean / L15 / C = 0.01 | 0.867 [0.852, 0.881] | answer_mean L15–17, answer_last L16 |
| H4-early | rule | 19,264 | pre_answer / L17 / C = 0.01 | 0.837 [0.822, 0.851] | pre_answer L16–17 |
| H4 | repaired | 19,567 | answer_mean / L15 / C = 0.01 | 0.865 [0.849, 0.879] | answer_mean / answer_last, L15–21 |
| H4-early | repaired | 19,567 | pre_answer / L17 / C = 0.01 | 0.846 [0.833, 0.858] | pre_answer L17 |

The test AUROCs exceed the CV estimates (for example 0.912 vs 0.867) because the test split is 50%
unanswerable questions, against 26% in the training pool, and unanswerable questions are the
easier ones. This is a difference in composition, not a sign of overfitting.

## Labels

- **Grader.** Rule-based, pre-registered (exact match, gold contained, token-F1 ≥ 0.5 correct,
  < 0.2 wrong). Punctuation is treated as a space, a documented deviation from SQuAD.
- **Hand check.** 200 training answers, 50 per outcome. Disagreements were correct 1/50,
  hallucinated 3/50 and abstained 3/50, which triggered the pre-registered judge rule. All errors
  were on answerable questions.
- **Judge (Qwen2.5-7B-Instruct, w8).**
  - It was **not adopted.** On rule-labelled hand-check rows it agreed with the researcher on
    23.5%, against 91.2% for the rules.
  - The verdict tokens were mapped correctly. Qwen gives DECLINED a mean probability of 0.6%, so
    it labelled every abstention "hallucinated".
  - It did agree on 13 of 14 answerable rule-hallucinated rows and 24 of 28 decided borderline
    rows. Those groups were later used, post hoc, for the repaired labels.
- **Known limitation.** About 3 of 14 answerable rule-"hallucinated" labels are wrong (mostly
  digits vs number words, and yes/no vs "do not"). Label noise of this kind pulls AUROC towards
  0.5, so it works against H4-early. The repaired-label analysis shows it does not change any
  conclusion.

| Split | Rule labels: correct / hallucinated / excluded | Repaired labels: correct / hallucinated / excluded |
|---|---|---|
| Training pool | 16,762 / 2,502 / 789 | 17,275 / 2,292 / 486 |
| Sealed test | 9,255 / 2,375 / 243 | 9,332 / 2,359 / 182 |

## Files

| Path | Contents |
|---|---|
| `primary/h4/`, `primary/h4-early/` | Confirmatory probes on rule labels |
| `repaired/h4/`, `repaired/h4-early/` | Exploratory probes on repaired labels |
| `…/fit/` | `result.json` (selection, outer estimate, calibration), `selection_scores.csv`, `outer_predictions.parquet`, run record |
| `…/probe/` | The frozen probe (`probe.json`, `probe.safetensors`); its id is verified on load |
| `…/sealed-test/` | `metrics.json`, `predictions.parquet` (ids, labels, scores), run record |
| `…/comparison/` | `comparison.json` (overall and per answerability stratum), `baseline_predictions.parquet`, run record |
| `labels/judge/` | Judge run record, `report.json` (adoption test), `verdicts.csv` (ids and probabilities), `handcheck_comparison.csv` |
| `labels/repair/` | Repair run record and `summary.json` (every changed label, counted) |
| `labels/rule_label_counts.json` | Rule-label outcome counts by split and answerability |
| `labels/handcheck_verdicts.csv` | The researcher's 200 verdicts (ids, grader outcome, verdict; no text) |
| `…/SOURCE` | The local run folder each file came from |

The SQuAD sealed test was evaluated four times, and every evaluation is in
[`../sealed_test_log.jsonl`](../sealed_test_log.jsonl) (`squad_v2:test:all:e507e98e6c823f22`):

1. the H4 probe (`retest: false`);
2. the H4-early probe, a pre-registered second probe;
3. and 4. the two exploratory repaired-label probes.

Each entry carries a note naming its purpose.

## Provenance

| Item | Value |
|---|---|
| Generator and features | `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f2…`, w8, template `self-answer-v1` (hash `073326a3461b2724`); segment `squad_v2-self-w8`, fingerprint `e507e98e6c823f22` |
| Data | SQuAD 2.0 (CC BY-SA 4.0). Training pool: an article-level subsample of the official train split (20,053 questions). Sealed test: the official validation split (11,873 questions) |
| Pre-registration and amendments | `5743bd3` (plan), `120b679` (hand-check clarification), `e6cf418` (judge), `18d4c35` (judge result and sensitivity analysis) |
| Judge run | at `5a12ee7` |
| Fits, repair, sealed tests and comparisons | at `18d4c35`, 2026-10-12 to 2026-10-13 |

Every run's `git.json` reports `"dirty": true`. The only uncommitted change was `pyproject.toml`:
the researcher's edits to its description and comments and the order of the two PyTorch index
entries. No source code, configuration read by the code, or dependency differed from the
recorded commit.

## Reproduce

This needs the local feature store and labels.

```bash
uv run daimonion probe fit --model llama-3.1-8b --dataset squad_v2 --precision w8 --mode self
uv run daimonion probe fit --model llama-3.1-8b --dataset squad_v2 --precision w8 --mode self --position pre_answer
uv run daimonion probe test --artifact <probe dir> --dataset squad_v2
uv run daimonion compare-baseline --predictions <test run>/predictions.parquet --model llama-3.1-8b --dataset squad_v2 --precision w8
```

Add `--labels repaired` to `probe fit` and `compare-baseline` for the exploratory set. `probe test`
follows the label set the probe was fitted on. Refitted probes get new ids, which the sealed-test
guard records as retests.
