# Results

This folder holds a curated, version-controlled copy of every finding the dissertation reports.
The full run directories (`runs/`), feature store (`data/`) and artifacts (`artifacts/`) stay
local because of their size.

Each finding folder contains:

- the files that support its headline numbers;
- a provenance table naming the source run directory, the code commit, and whether the working tree was clean;
- a reproduce section.

These files hold only example IDs, labels, scores and metrics. They contain no dataset text
(documents, questions, answers or judge reasoning).

## Findings

| Hypothesis | Finding | Headline | Status |
|---|---|---|---|
| H1, regime A (primary, pre-registered) | [`h1-regime-a/`](h1-regime-a/README.md) | Probe AUROC 0.879 vs Lynx-8B 0.880 on RAGTruth test QA (n = 900); one-sided 95% lower bound of the difference −0.028 > −0.05 | **Non-inferior** |
| H1 regime B, in-domain probes vs Lynx on Lynx's source domains (pre-registered) | [`h1-regime-b-h3a/`](h1-regime-b-h3a/README.md) | DROP 0.969 vs 0.701, covidQA 0.984 vs 0.983, pubmedQA 0.917 vs 0.888 | **Non-inferior on all three** (probe better on DROP and pubmedQA) |
| H1 regime C, frozen probe on unseen data (pre-registered) | [`h1-regime-c/`](h1-regime-c/README.md) | Frozen RAGTruth probe vs Lynx: FinanceBench 0.552 vs 0.751, HaluEval 0.742 vs 0.909 | **Not non-inferior** (Lynx better on both) |
| H2 cost, and H2-parity at full precision (both pre-registered) | [`h2-cost/`](h2-cost/README.md) | At bf16 (H2-parity, the figure to lead with): exogenous probe 1.9% of Lynx's latency [1.6, 2.2] and 3.6% of its energy at batch size one; endogenous probe adds 0.006% of Lynx's latency (bound 0.06%), indistinguishable from zero. At w8 (H2): 0.91% and 5.2%; w8 slowed Lynx about 3x but the probe about 1.7x | **Supported at both precisions**; w8 overstated the latency saving by about half |
| H3a cross-dataset transfer (pre-registered) | [`h1-regime-b-h3a/`](h1-regime-b-h3a/README.md) | 27 of 30 frozen-probe cells credibly above chance, but mostly partial; numerical datasets (DROP, FinanceBench) are islands; HaluEval is artefact-dominated | **Supported for 27/30 cells** (qualified) |
| H3b cross-generator transfer (pre-registered) | [`h3b-leave-one-generator-out/`](h3b-leave-one-generator-out/README.md) | Probes trained without a generator score AUROC 0.82–0.90 on its RAGTruth test answers; every Bonferroni-corrected lower bound > 0.5 | **Supported (6 of 6)** |
| H3c ("Test 2") self-mode transfer to a new dataset (pre-registered) | [`h3c-self-mode-transfer/`](h3c-self-mode-transfer/README.md) | Frozen SQuAD self-probes score 0.673 and 0.664 on Llama's own HaluEval answers (47-54% of the in-domain signal); output confidence transfers far better (0.805); labels noisy (12/40 hand-check errors), corrected-label check consistent | **Transfer supported (2/2)**; self-probe not better than any comparator |
| H4 / H4-early, self-knowledge (pre-registered) | [`h4-self-mode/`](h4-self-mode/README.md) | H4: self-probe beats output confidence overall (+0.145, bound +0.131) but not within answerable questions (+0.002), so the advantage comes from recognising unanswerable questions. H4-early: pre-answer AUROC on answerable questions 0.760 (bound 0.725). Robust to label repair. | **Both supported** (H4 qualified, as pre-registered) |
| H5 self vs reader vs Lynx on identical answers (pre-registered) | [`h5-self-vs-external/`](h5-self-vs-external/README.md) | Answerable SQuAD questions: self-probe 0.803 vs Llama reader 0.820 and Qwen reader 0.821 (no detectable difference); vs Lynx 0.636 (self-probe better, +0.166; Lynx zero-shot) | **No vantage-point advantage**; probes beat zero-shot Lynx |
| Late-reported pre-registered secondaries (2026-11-26) | [`late-secondaries/`](late-secondaries/README.md) | H1-A on RAGTruth Summary 0.845 vs Lynx 0.753 and Data2txt 0.858 vs 0.701; H1-C Lynx AUPRC; H2 latency vs prompt length and one-off costs; H3c further contrasts | Secondary, not tested |
| Confound baselines for every study (exploratory, specified at `fa42ff4`) | [`exploratory-confound-baselines/`](exploratory-confound-baselines/README.md) | H1-A probe beats every baseline on the sealed test (best: word overlap 0.810, +0.068 [0.036, 0.101]); failed transfers cannot be told apart from single cues; SQuAD unanswerable solved by word overlap (0.993) | Exploratory |
| Task breakdown of H3b and the H3a RAGTruth column (exploratory, specified at `784c170`) | [`exploratory-task-breakdown/`](exploratory-task-breakdown/README.md) | H3b open models beat a task-only baseline by 0.09–0.22 with within-task signal; GPT-4 fold cannot be told apart from it; of the H3a probes on RAGTruth, only CovidQA and PubMedQA carry signal within each task | Exploratory |
| Quantisation ablation on the primary endpoint (pre-registered) | [`ablation-quantisation/`](ablation-quantisation/README.md) | H1-A repeated with bf16 reader states: AUROC 0.878 vs 0.879 at w8; difference −0.0005, 90% CI [−0.008, +0.007] within ±0.05; features agree at cosine ≥ 0.995 | **Equivalent**: w8 did not affect the primary endpoint |

## Sealed test sets

[`sealed_test_log.jsonl`](sealed_test_log.jsonl) is a copy of the log that records every
evaluation on a sealed test set. Each entry records:

- the time;
- the test set id;
- the artifact id;
- whether the evaluation was a retest;
- the note.

One entry means the test set was evaluated exactly once. A second entry with `retest: true` is
a different artifact on the same test set. Every such entry so far is declared in a
pre-registration and named in its note:

- H3b's in-distribution reference;
- H4-early, the second pre-registered probe on the SQuAD test;
- the two exploratory label-sensitivity probes.
- the quantisation ablation's secondary, the frozen w8 H1 probe scored on bf16 features.
