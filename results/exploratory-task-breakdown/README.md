# Exploratory: task breakdown of H3b and the H3a RAGTruth column

**Status: exploratory, post hoc** (27 November 2026). Specified in [`SPEC.md`](SPEC.md), committed
at `784c170` before anything was computed. It reports estimates and 95% grouped-bootstrap
intervals only (groups = source document; 5,000 resamples, seed 0), with no tests and no decisions.

**Question.** RAGTruth's tasks differ sharply in how often their answers are hallucinated
(data-to-text 0.64, summarisation 0.23, question answering 0.18 on the test split). H3b and the
H3a cells with RAGTruth as the target pool the three tasks. How much of those results could come
from recognising the task alone?

A per-task AUROC is reported only where a task has at least 10 hallucinated and 10 faithful
answers (fixed in advance). The task-only baseline is a logistic regression on the task alone,
fitted as the probe was (H3b: the other five generators' training answers; H3a: RAGTruth's
training answers).

## H3b: each probe on its withheld generator's 450 test answers

| Withheld generator | Task only | Probe (pooled) | Probe − task only | QA | Summary | Data-to-text |
|---|---|---|---|---|---|---|
| GPT-3.5-turbo | 0.758 | 0.824 | +0.065 [+0.021, +0.113] | (5 halluc.) | (4) | 0.636 [0.527, 0.737] |
| GPT-4 | 0.754 | 0.820 | +0.066 [−0.009, +0.145] | (1) | (6) | 0.554 [0.446, 0.655] |
| Llama-2-7B-chat | 0.710 | 0.832 | +0.122 [+0.072, +0.172] | 0.719 | 0.863 | 0.729 |
| Llama-2-13B-chat | 0.804 | 0.897 | +0.093 [+0.053, +0.133] | 0.850 | 0.724 | 0.683 [0.487, 0.852] |
| Llama-2-70B-chat | 0.742 | 0.874 | +0.132 [+0.086, +0.179] | 0.806 | 0.775 | 0.766 |
| Mistral-7B-instruct | 0.644 | 0.861 | +0.217 [+0.163, +0.272] | 0.892 | 0.764 | 0.654 |

The H1-A reference probe, broken down the same way, behaves alike; for GPT-3.5-turbo and GPT-4 it
too cannot be told apart from the task-only baseline (+0.037 [−0.026, +0.107] and +0.028
[−0.057, +0.118]). Full intervals for every cell are in `task_breakdown.json`.

## H3a: the five HaluBench probes on RAGTruth's 2,700 test answers

Task only: 0.728 [0.706, 0.748].

| Source probe | Pooled | Probe − task only | QA | Summary | Data-to-text |
|---|---|---|---|---|---|
| CovidQA | 0.792 | +0.065 [+0.038, +0.091] | 0.783 | 0.728 | 0.715 |
| PubMedQA | 0.722 | −0.006 [−0.035, +0.022] | 0.695 | 0.661 | 0.691 |
| FinanceBench | 0.645 | −0.082 [−0.108, −0.056] | 0.511 [0.458, 0.566] | 0.607 | 0.625 |
| DROP | 0.569 | −0.159 [−0.187, −0.131] | 0.425 [0.374, 0.478] | 0.503 [0.461, 0.547] | 0.535 [0.495, 0.574] |
| HaluEval | 0.460 | −0.268 [−0.306, −0.228] | 0.569 | 0.622 | 0.454 |

## Reading

- **H3b, open models: the pooled results do not rest on the task.** For all four, the probe
  exceeds the task-only baseline by 0.09 to 0.22, and every per-task AUROC that can be estimated
  lies above 0.5 (0.65 to 0.89).
- **H3b, GPT-3.5-turbo and GPT-4: the pooled results are largely explicable by the task.** Their
  question-answering and summarisation answers contain too few hallucinations to estimate a
  per-task AUROC. On data-to-text the probe reaches 0.636 and 0.554, and for GPT-4 it cannot be
  told apart from the task-only baseline. These are also the two folds that could not be told apart
  from word overlap (`../exploratory-confound-baselines/`).
- **H3a, RAGTruth as the target: only the CovidQA and PubMedQA probes carry signal within each
  task** (0.66 to 0.78). The DROP probe's pooled 0.569, which passed H3a, is at or below chance
  within every task, so it comes from how its scores differ between tasks, not from detecting
  hallucinations within one. The FinanceBench probe is at chance on question answering and about
  0.61 to 0.63 on the other two.
- No confirmatory decision changes.

## Files

| Path | Contents |
|---|---|
| `SPEC.md` | The specification, committed before the run |
| `task_breakdown.py` | The analysis (reads saved predictions and the processed RAGTruth table) |
| `task_breakdown.json` | Every estimate and interval, with counts per task |
| `run.log` | Console output of the run |

## Reproduce

```bash
uv run python results/exploratory-task-breakdown/task_breakdown.py
```
