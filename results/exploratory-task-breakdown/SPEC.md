# Exploratory task breakdown of RAGTruth transfer results: specification

**Status: exploratory, post hoc.** Specified on 27 November 2026, after every confirmatory result
was known, and committed before any number below was computed. It supports no confirmatory claim:
it reports estimates and intervals only, with no tests and no decisions.

## Why

RAGTruth's three tasks differ sharply in how often their answers are hallucinated (test split:
data-to-text 0.64, summarisation 0.23, question answering 0.18). A detector that only recognised
the task would therefore rank answers better than chance when the tasks are pooled (Dubanowska et
al., 2025). H1-A avoids this by testing on question answering alone. Two results pool the tasks:

- **H3b**: each probe is scored on the withheld generator's 450 test answers, 150 from each task;
- **H3a, RAGTruth as the target**: each of the five HaluBench probes is scored on RAGTruth's full
  test split, 2,700 answers, 900 from each task.

This analysis asks how much of those pooled results could come from the task alone.

## What is computed

All scores are the saved raw probe scores (`p_raw`); nothing is refitted except the task-only
baseline.

1. **Per-task AUROC.** For each H3b probe (on its withheld generator's test answers) and each H3a
   probe with RAGTruth as the target, the probe's AUROC within each task, with a 95% grouped
   bootstrap interval (groups = source document; 5,000 resamples, seed 0).
2. **Task-only baseline.** A logistic regression (scikit-learn defaults, `max_iter=2000`) on a
   one-hot encoding of the task alone. For H3b it is fitted on the other five generators' training
   answers, as the H3b probe was, and scored on the withheld generator's test answers. For the H3a
   RAGTruth column it is fitted on RAGTruth's training answers and scored on its test split. Its
   pooled AUROC is reported with a 95% grouped-bootstrap interval, and the paired difference,
   pooled probe minus task-only baseline, with its 95% paired grouped-bootstrap interval.

The H3b reference probe (the H1-A probe, `p_reference` in each H3b predictions file) is broken
down by task in the same way, so that each withheld-generator probe can be read against it.

## Minimum counts (fixed in advance)

A per-task AUROC is reported only where the task's answers contain at least 10 hallucinated and
10 faithful answers. Otherwise only the counts are reported. On the H3b test answers this rule is
expected to exclude, at least, GPT-3.5-turbo's and GPT-4's question-answering and summarisation
answers (between 1 and 6 hallucinations each).

## Interpretation fixed in advance

- If a probe's per-task AUROCs are well above 0.5 where they can be estimated, its pooled result
  does not rest on recognising the task.
- If the task-only baseline approaches or exceeds a pooled probe AUROC, that pooled result is read
  as largely explicable by the task.
- Nothing here changes a confirmatory decision.
