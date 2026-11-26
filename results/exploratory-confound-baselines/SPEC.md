# Exploratory confound baselines: specification

**Status: exploratory, post hoc.** Specified on 26 November 2026, after every confirmatory result
was known, and committed before any baseline below was fitted or scored. It supports no
confirmatory claim: it reports estimates and intervals only, with no tests and no decisions.

## Why

The methodology compares each probe with baselines built from a single cue that could stand in for
faithfulness. Until now these were run only for H1-A, and only on the training pool's
cross-validation folds. This analysis runs them for every study, on exactly the answers each probe
was scored on, so that every probe result can be read against the simpler cues.

## Baselines

As defined in `src/daimonion/baselines/trivial.py`. Each is a logistic regression (scikit-learn
defaults, `max_iter=2000`) on one feature set:

| Baseline | Features | Applies to |
|---|---|---|
| Length | log(1 + number of characters in the answer) | every study |
| Overlap | share of the answer's distinct words that occur in the document | every study |
| Generator | one-hot generator identity | RAGTruth in-domain only (H1-A); undefined for an unseen generator or dataset |
| Reader confidence | mean and minimum answer-token log-probability, mean and maximum entropy, from the reader's pass | exogenous probes |
| Verbal reply | log-odds of "yes" to the evaluative question, from the reader's pass | exogenous probes |

For the endogenous probes only length and overlap apply. The generator's own confidence is the
output-confidence baseline (B_conf), already reported in H4, H5 and H3c.

## Evaluations

Each baseline is fitted on exactly the rows the probe was trained on, frozen, and scored on exactly
the rows the probe was scored on.

| Study | Fitted on | Scored on | Probe scores compared |
|---|---|---|---|
| H1-A | RAGTruth train (15,090) | RAGTruth test, QA (900) | `h1-regime-a/sealed-test` |
| H1-B | outer out-of-fold scores on the probe's own five grouped folds (seed 0), within DROP, CovidQA, PubMedQA, FinanceBench and HaluEval | the same | `h1-regime-b-h3a/fits/<set>/outer_predictions` |
| H1-C | RAGTruth train (as H1-A) | HaluBench FinanceBench (1,000) and HaluEval (10,000) | `h1-regime-c/sealed-test-*` |
| H3b | the other five generators' RAGTruth training answers | the held-out generator's test answers (450) | `h3b-leave-one-generator-out/<generator>` |
| H4, H4-early, H5 (endogenous) | Llama's labelled SQuAD training answers (19,264) | Llama's SQuAD test answers (11,630): all, answerable (5,685) and unanswerable (5,945) | `h4-self-mode/primary/*/sealed-test`, `h5-self-vs-external/comparison` |
| H5 readers | as above, from each reader's pass (Llama, Qwen) | as above | `h5-self-vs-external/comparison` |
| H3c | as H4 (and as H5 for the reader baselines), frozen | Llama's labelled HaluEval answers (8,457) | `h3c-self-mode-transfer/comparison` |

## Reporting

- Each baseline's AUROC with a 95% grouped-bootstrap interval (groups as in the study; 5,000
  resamples, seed 0).
- The paired difference, probe minus baseline, with its 95% paired grouped-bootstrap interval.
- No p-values, corrections or decisions.

## Interpretation fixed in advance

- A probe whose difference from a baseline has an interval including zero cannot be told apart from
  that single cue on those answers, and is reported as such.
- Answer length is already known to separate HaluEval's classes (AUROC 0.970, exploratory,
  `h1-regime-b-h3a/exploratory_length_overlap_check.json`). Results on HaluEval are read in that light.
- A baseline above a probe is reported as found; it does not change any confirmatory decision.
