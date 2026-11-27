# H3c ("Test 2"): does endogenous signal transfer to a new dataset? (HaluEval QA)

**Question.** A self-mode (endogenous) probe was trained only on Llama-3.1-8B's SQuAD 2.0 answers,
then frozen. Does it still detect that model's hallucinations in its own answers to a different
dataset? On those same answers, how does it compare with frozen reader (exogenous) probes, the
model's own output confidence, and Lynx?

The plan is pre-registered in
[`configs/preregistration/h3c_self_mode_transfer_halueval.yaml`](../../configs/preregistration/h3c_self_mode_transfer_halueval.yaml).
It was committed at `cc82b6e` (2026-10-18), before any HaluEval answer was generated. Its dated
notes record:

- the exact repeated-passage count and the pre-run overlap check (`96da476`);
- the hand-check result (`6e8449d`);
- the exploratory corrected-label check (`8fb5396`).

Each note was committed before any detector was scored.

## Data and labels

Llama-3.1-8B (w8) answered all 10,000 HaluEval QA questions with the H4 prompt and greedy decoding.
The unchanged H4 grader then labelled the answers:

| Outcome | Answers |
|---|---|
| Correct (label 0) | 7,964 |
| Hallucinated (label 1) | 493 |
| Abstained (excluded) | 1,391 |
| Borderline (excluded) | 152 |

That leaves **8,457 labelled answers** (prevalence 5.8%), grouped by knowledge passage (9,936
groups). The pre-run check found **no HaluEval passage sharing a sentence** of 8 or more words with
SQuAD's training paragraphs.

**Hand check (pre-registered, before any scoring).** The researcher checked 100 answers:

| Grader's label | Disagreements | Rate (Wilson 95%) |
|---|---|---|
| Correct | 0 of 40 | 0% (0–8.8%) |
| Hallucinated | 12 of 40 (11 correct, 1 borderline) | 30% (18–45%) |
| Abstained | 0 of 10 | 0% (0–28%) |
| Borderline (not labels) | 5 correct, 1 hallucinated, 4 undecided | — |

The rule is **triggered**: the labels are reported as noisy. Eleven of the twelve errors were
correct answers graded wrong, in one of four patterns (the twelfth was borderline):

- a country name for a nationality gold answer (4), e.g. "United States" for "American";
- digits for number words (2);
- plural forms (3);
- paraphrase (2).

As pre-registered, there is no judge fallback, and the confirmatory tests use the rule labels. The
noise pulls every AUROC towards 0.5.

## Result

### Family A: transfer above chance (Holm, one-sided)

| Frozen endogenous probe | AUROC [95% CI] | Holm p | Decision |
|---|---|---|---|
| **S_self** (H4 probe, answer_mean / L15) | **0.673** [0.649, 0.697] | 0.0004 | ✅ Transfers |
| **S_early** (H4-early probe, pre_answer / L17) | **0.664** [0.641, 0.688] | 0.0004 | ✅ Transfers |

**H3c-a and H3c-early are supported.** The transfer is partial (see the in-domain reference
below).

### Family B: the endogenous probe against every other detector (Holm, two-sided)

All detectors were scored on the same 8,457 answers. No Lynx output was unparseable.

| Contrast | Difference [95% CI] | Holm p | Decision |
|---|---|---|---|
| S_self − R_llama (Llama reading the answer) | −0.036 [−0.061, −0.010] | 0.016 | **R_llama better** |
| S_self − R_qwen (Qwen reading the answer) | −0.000 [−0.027, +0.027] | 0.969 | No detectable difference |
| S_self − B_conf (output confidence) | **−0.131** [−0.159, −0.103] | 0.002 | **B_conf better** |
| S_self − J_lynx (Lynx) | −0.012 [−0.047, +0.023] | 0.969 | No detectable difference |

### Every detector (secondary)

| Detector | Trained on | AUROC [95% CI] | AUPRC (prevalence 0.058) | SQuAD, answerable (H4/H5) |
|---|---|---|---|---|
| S_self | SQuAD, frozen | 0.673 [0.649, 0.697] | 0.121 | 0.803 |
| S_early | SQuAD, frozen | 0.664 [0.641, 0.688] | 0.102 | 0.760 |
| R_llama | SQuAD, frozen | 0.710 [0.688, 0.732] | 0.121 | 0.820 |
| R_qwen | SQuAD, frozen | 0.674 [0.650, 0.698] | 0.133 | 0.821 |
| **B_conf** | SQuAD, frozen | **0.805** [0.784, 0.824] | **0.237** | 0.801 |
| J_lynx | Not trained on either | 0.686 [0.656, 0.714] | 0.169 | 0.636 |

### In-domain reference (secondary, fitted after every sealed evaluation)

Each reference probe was trained *within* HaluEval by the full H4 procedure: nested grouped CV, with
groups = knowledge passage.

| Probe | In-domain selection | In-domain AUROC (outer CV) | Frozen SQuAD probe | Cost of transfer [95% CI] | Retained share |
|---|---|---|---|---|---|
| All positions (vs S_self) | answer_mean / L14 / C = 0.01 | 0.867 [0.849, 0.883] | 0.673 | −0.193 [−0.220, −0.166] | 47% |
| Pre-answer only (vs S_early) | pre_answer / L22 / C = 0.01 | 0.806 [0.786, 0.825] | 0.664 | −0.141 [−0.168, −0.115] | 54% |

### Reading

1. **Endogenous signal transfers, but only about half of it.** Within HaluEval, the model's hidden
   states predict its errors well: 0.867, and 0.806 before the answer is written. That replicates
   H4 and H4-early on a second dataset. A probe trained on SQuAD recovers only 47–54% of that
   signal. This matches the reader-mode picture from H3a: probes are largely dataset-specific.
2. **Output confidence transfers almost perfectly; the hidden-state probes do not.**
   - The four-feature log-probability baseline scores the same on HaluEval as on SQuAD (0.805 vs
     0.801).
   - Every probe on 4,096-dimensional hidden states loses 0.10–0.15.
   - In domain, the hidden states beat output confidence (0.867 vs 0.805), as in H4. Across
     datasets, the simple signal generalises and the rich one does not.
3. **Endogenous vs exogenous.** Frozen, the endogenous probe is no better than either reader probe,
   and worse than the Llama reader. As in H5, generating the answer gives the probe no detectable
   advantage over reading it.
4. **Lynx** is applied zero-shot here, like every other detector, which removes H5's training
   asymmetry. On these answers it neither wins nor loses against the endogenous probe.

### Pre-specified span analysis (secondary)

262 of the 493 hallucinations (53%) are verbatim passage spans. Lynx flags 35% of them, 42% of the
non-span hallucinations, and 7% of correct answers. Every detector separates span hallucinations
from correct answers less well than non-span ones. For S_self the AUROC is 0.650 vs 0.700; for
B_conf, 0.742 vs 0.876. So copied-but-wrong answers are hard for every method here, not only for
Lynx. Full table: [`secondary/secondary.json`](secondary/secondary.json).

### Exploratory corrected-label check (post hoc; does not replace the above)

This check was specified after the hand check and before any scoring. A lenient re-grade
([`daimonion.generation.lenient`](../../src/daimonion/generation/lenient.py)) treats number words
and digits, nationalities and their countries, and singular and plural forms as equal. It changed
85 labels: 82 hallucinated → correct, and 3 → borderline. That leaves 408 hallucinations in 8,454
answers.

On the 40 hand-checked rule-hallucinated rows, agreement with the researcher rose from 28 to 36.
This is circular, because the rules were derived from those rows. The same saved scores were then
re-scored:

| Statistic | Rule labels (confirmatory) | Corrected labels | Same conclusion? |
|---|---|---|---|
| S_self vs chance | 0.673, transfers | 0.665, transfers | Yes |
| S_early vs chance | 0.664, transfers | 0.670, transfers | Yes |
| S_self − R_llama | −0.036, R_llama better | −0.051, R_llama better | Yes |
| S_self − R_qwen | −0.000, no difference | **−0.048, R_qwen better** | **No** |
| S_self − B_conf | −0.131, B_conf better | −0.135, B_conf better | Yes |
| S_self − J_lynx | −0.012, no difference | **−0.048, J_lynx better** | **No** |

With the fixable grading errors removed, Lynx and both reader probes improve (to about 0.713),
while the endogenous probe does not (0.673 → 0.665). The two changed conclusions move in the same
direction as the others: the frozen endogenous probe is the weakest detector here. One possible
reason, which is untested: the SQuAD training labels carried the same kind of grading error, so
the endogenous probe may have learned part of the grader's mistakes. Full output:
[`exploratory-corrected-labels/corrected_labels.json`](exploratory-corrected-labels/corrected_labels.json).

## Files

| Path | Contents |
|---|---|
| `sealed-tests/<detector>/` | `metrics.json`, `predictions.parquet` (ids, labels, scores) and the run record for each of the four sealed evaluations |
| `baseline-B_conf/` | `comparison.json` and `baseline_predictions.parquet`: the output-confidence baseline fitted on the SQuAD pool (19,264) and scored frozen on HaluEval |
| `comparison/` | `comparison.json` (families A and B, every detector and pairwise contrast) and `scores.parquet` (every detector's score per answer) |
| `in-domain-reference/<all-positions, pre_answer>/` | Within-HaluEval fit records (`result.json`, `selection_scores.csv`, `outer_predictions.parquet`) and the frozen `probe/` (its id is verified on load) |
| `secondary/` | `secondary.py` and `secondary.json`: AUPRC, transfer cost and retained share, SQuAD-to-HaluEval change, span breakdown |
| `exploratory-corrected-labels/` | `corrected_labels.py` and `corrected_labels.json` |
| `labels/` | `rule_label_counts.json` and `handcheck_verdicts.csv` (ids, grader outcome, researcher verdict; no text) |
| `lynx/` | `judgements.parquet` (verdict, P(FAIL), parse details; Lynx's reasoning removed) and `manifest.json` |
| `pre-run-overlap-check/` | The SQuAD–HaluEval overlap run (0 overlapping questions) |

The sealed-test log ([`../sealed_test_log.jsonl`](../sealed_test_log.jsonl), now 76 entries) holds
the four H3c evaluations:

- S_self first (`retest: false`), then S_early, declared as the pre-registered second artifact, on
  `halueval:none:all:e507e98e6c823f22`;
- R_llama and R_qwen, once each, on their own reader test sets.

## Provenance

| Item | Value |
|---|---|
| Pre-registration | `cc82b6e` (2026-10-18 15:35 +0100) |
| Pre-run notes and tooling | `96da476` (2026-10-18) |
| Generation, grading, extraction, Lynx | 2026-10-18 21:50 to 2026-10-19 00:44, at `96da476` |
| Hand-check result | `6e8449d` (2026-10-20 20:01 +0100) |
| Corrected-label specification | `8fb5396` (2026-10-20 20:05 +0100) |
| Sealed tests, comparisons, reference fits | 2026-10-20 20:05 to 20:55, at `8fb5396` |
| Models | Llama-3.1-8B-Instruct @ `0e9e39f2…` (generator and reader), Qwen2.5-7B-Instruct @ `a09a3545…` (reader), Lynx-8B @ `5523f869…`, all w8 |
| Features | segments `halueval-self-w8` (fingerprint `e507e98e6c823f22`) and `halueval-answers-llama-3.1-8b-w8` (`2684ca4468b02994` Llama, `6376bceb1986dab9` Qwen) |

Every run's `git.json` reports `"dirty": true`. The uncommitted changes were:

- the researcher's metadata edits to `pyproject.toml`;
- from 20:10, the then-untracked analysis scripts in this folder, which no run reads.

## Reproduce

```bash
uv run daimonion generate --model llama-3.1-8b --dataset halueval --split none
uv run daimonion label --model llama-3.1-8b --dataset halueval --precision w8 --split none --handcheck-quota correct=40 --handcheck-quota hallucinated=40 --handcheck-quota abstained=10 --handcheck-quota borderline=10
uv run daimonion extract --model llama-3.1-8b --dataset halueval --mode self
uv run daimonion data derive-answers --model llama-3.1-8b --dataset halueval --precision w8
uv run daimonion extract --model llama-3.1-8b --dataset halueval-answers-llama-3.1-8b --mode reader
uv run daimonion extract --model qwen2.5-7b --dataset halueval-answers-llama-3.1-8b --mode reader
uv run daimonion lynx --dataset halueval-answers-llama-3.1-8b --split none
uv run daimonion probe test --artifact <S_self> --dataset halueval --split none   # then S_early (--allow-retest), R_llama, R_qwen
uv run daimonion compare-baseline --predictions <S_self test>/predictions.parquet --model llama-3.1-8b --dataset halueval --precision w8 --fit-dataset squad_v2
uv run daimonion compare-detectors --dataset halueval-answers-llama-3.1-8b --split none --name h3c --detector S_self=... --detector S_early=... --detector R_llama=... --detector R_qwen=... --detector B_conf=<baseline_predictions.parquet> --lynx-run halueval-answers-llama-3.1-8b-none --versus-chance S_self --versus-chance S_early --primary S_self:R_llama --primary S_self:R_qwen --primary S_self:B_conf --primary S_self:J_lynx --primary-stratum all
uv run daimonion probe fit --model llama-3.1-8b --dataset halueval --precision w8 --mode self   # and --position pre_answer
```
