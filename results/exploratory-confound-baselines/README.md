# Exploratory confound baselines for every study

**Exploratory, post hoc.** Specified in [`SPEC.md`](SPEC.md), committed at `fa42ff4`
(2026-11-26 15:35 UTC) before any baseline was fitted. Run on 2026-11-26 with
[`confound_baselines.py`](confound_baselines.py); full output in
[`confound_baselines.csv`](confound_baselines.csv) / [`.json`](confound_baselines.json). No tests,
no decisions: AUROCs with 95% grouped-bootstrap intervals (5,000 resamples, seed 0) and paired
probe − baseline differences.

Each baseline was fitted on exactly the probe's training rows, frozen and scored on exactly the
probe's test rows. Every probe AUROC recomputed here matches its published value.

## Headlines

| Study | Strongest baseline | Probe | Probe − strongest baseline [95%] |
|---|---|---|---|
| H1-A, RAGTruth test QA (n = 900) | word overlap 0.810 | 0.879 | +0.068 [+0.036, +0.101] |
| H1-B, DROP (out-of-fold) | reader confidence 0.792 | 0.969 | +0.177 [+0.149, +0.206] |
| H1-B, CovidQA | verbal reply 0.927 | 0.984 | +0.057 [+0.043, +0.072] |
| H1-B, PubMedQA | verbal reply 0.882 | 0.917 | +0.035 [+0.019, +0.052] |
| H1-B, FinanceBench | verbal reply 0.550 | 0.722 | +0.172 [+0.129, +0.217] |
| H1-B, HaluEval | **length 0.970** | 0.998 | +0.028 [+0.025, +0.032] |
| H1-C, FinanceBench (frozen) | verbal reply 0.552 | 0.552 | +0.000 [−0.029, +0.029] |
| H1-C, HaluEval (frozen) | **length 0.970** | 0.742 | **−0.228** [−0.239, −0.217] |
| H3b, GPT-3.5-turbo held out | overlap 0.824 | 0.824 | −0.000 [−0.040, +0.038] |
| H3b, GPT-4 held out | overlap 0.803 | 0.820 | +0.017 [−0.044, +0.083] |
| H3b, the four open models | overlap 0.750–0.861 | 0.832–0.897 | +0.036 to +0.082, all above 0 |
| SQuAD, answerable (S_self) | length 0.514 | 0.803 | +0.289 [+0.211, +0.372] |
| SQuAD, unanswerable (S_self) | **overlap 0.993** | 0.996 | +0.003 [+0.000, +0.006] |
| SQuAD, answerable (R_llama) | Llama's verbal reply 0.767 | 0.820 | +0.053 [+0.022, +0.084] |
| H3c, HaluEval (S_self) | length 0.519 | 0.673 | +0.154 [+0.111, +0.197] |
| H3c, HaluEval (R_llama) | Llama's verbal reply 0.696 | 0.710 | +0.014 [−0.008, +0.036] |
| H3c, HaluEval (R_qwen) | Qwen's verbal reply 0.690 | 0.674 | −0.016 [−0.041, +0.009] |

## Reading (as fixed in SPEC.md)

- **The primary endpoint survives.** On the sealed H1-A test set the probe exceeds every baseline,
  including word overlap, the strongest, by 0.068 [0.036, 0.101].
- **In domain, every probe exceeds every baseline**, though on CovidQA and PubMedQA the reader's
  own yes/no reply comes close (0.927 and 0.882).
- **Where the probe failed to transfer, it cannot be told apart from single cues.** The frozen
  probe on FinanceBench equals the reader's verbal reply (0.552 vs 0.552). On HaluEval, answer
  length alone (0.970) beats both the frozen probe (0.742) and Lynx (0.909).
- **Two H3b folds cannot be told apart from word overlap:** GPT-3.5-turbo and GPT-4, the folds
  with the fewest hallucinations (46 and 42).
- **SQuAD's unanswerable questions are solved by word overlap alone (0.993),** since an abstention
  ("unanswerable") shares no words with the document. This bears directly on H4.
- **On HaluEval (H3c) the reader probes add nothing detectable over the reader's own yes/no reply.**
- **Stratum AUROCs below 0.5** (e.g. overlap 0.339 on answerable SQuAD questions) are not errors: each
  baseline's direction was fitted on the pooled training answers, and within one stratum the cue
  can point the other way.
