# 🌬️ Daimonion: probing LLM hidden states for faithfulness hallucination

**MSc Data Science dissertation · University of Wolverhampton · 2026**

Large language models sometimes give answers that the document they were given does not support.
This project asks what a model's **hidden states** reveal about such *faithfulness hallucinations*,
and whether a simple linear **probe** on those states can detect them as well as a purpose-built
judge (Patronus **Lynx-8B**), at a fraction of the cost.

Every study was **pre-registered** before its test data were seen, and every reported number can be
traced to a committed run record.

---

## Findings at a glance

| | Finding | Key figures |
|---|---|---|
| ⚖️ | **In domain, the probe matches the judge** | AUROC 0.879 against Lynx-8B's 0.880 on RAGTruth's question-answering test answers; non-inferior by a margin fixed in advance |
| 🧭 | **It does not travel across datasets** | Frozen and moved to FinanceBench, the probe falls to 0.552 (Lynx: 0.751). A new *generator*, by contrast, costs only 0.009–0.030 |
| 🪞 | **The generator has no privileged self-knowledge** | On answerable questions, its own states add nothing measurable to its output confidence or to a model reading the finished answer. A weaker signal exists *before* it answers (0.760) |
| ⚡ | **Detection becomes very cheap** | At full precision, 1.90% of Lynx's latency and 3.6% of its energy per answer; a probe attached to the generator adds no measurable cost |

In short: a probe is an inexpensive monitor for a domain where labelled answers exist, not a general
replacement for a judge. The full results, study by study, are in [`results/`](results/README.md).

---

## Two ways of probing

| Dissertation term | Name in the code | Whose hidden states the probe reads |
|---|---|---|
| **Endogenous** probing | `self` | The **generator's**, while it writes its own answer |
| **Exogenous** probing | `reader` | A **reader** model's, as it reads an answer that is already written |

| Model | Role |
|---|---|
| Llama-3.1-8B-Instruct | Generator (endogenous) and principal reader (exogenous) |
| Qwen2.5-7B-Instruct | Second reader, from a different model family |
| Llama-3-Patronus-Lynx-8B-Instruct | The judge that the probes are compared with |

Datasets: RAGTruth, HaluBench (DROP, CovidQA, PubMedQA, FinanceBench, HaluEval), SQuAD 2.0 and
HaluEval QA.

---

## What's in the repository

| Path | Contents |
|---|---|
| [`results/`](results/README.md) | One folder per study: the result, its decision, the run records and the commands that reproduce it |
| [`configs/preregistration/`](configs/preregistration/) | The pre-registration of every confirmatory study; `git log` shows when each was fixed |
| [`src/daimonion/`](src/daimonion/) | The pipeline: data preparation, generation and labelling, hidden-state extraction, probes, comparators, statistics and the cost benchmark |
| [`tests/`](tests/) | Unit and integration tests |
| [`REPRODUCING.md`](REPRODUCING.md) | How to check the reported numbers, and how to repeat any study from the raw data |

The state of the repository that the submitted dissertation describes is tagged
[`submission`](https://github.com/TGwynneV/MSc/tree/submission).

---

## Getting started

**Requirements:** Windows or Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), and for the full
pipeline an NVIDIA GPU with 16 GB (the reported runs used an RTX 5080). The right PyTorch build is
chosen automatically: CUDA 13.0 on Windows, CPU on Linux.

```bash
uv sync                          # install the locked dependencies into .venv
uv run hf auth login             # once: Llama is gated, so accept Meta's licence on Hugging Face first
uv run daimonion diagnostics     # check the GPU, numeric precision and model access
```

`diagnostics` checks three things:

- **GPU and PyTorch:** that the installed build suits the GPU driver, and how much memory is free
- **Precision:** that the GPU computes correctly in each reduced-precision format used (bf16, fp16, int8, w8)
- **Model access:** that the Hugging Face token works and the Llama licence has been accepted

Then fetch the models and datasets at their pinned revisions:

```bash
uv run daimonion models download llama-3.1-8b qwen2.5-7b lynx-8b
uv run daimonion data prepare ragtruth halubench squad_v2 halueval
```

From there, [`REPRODUCING.md`](REPRODUCING.md) gives the order in which to run the studies, and each
study's README gives its exact commands. Run `uv run daimonion --help` to list every command.

> Datasets, model weights, extracted features and run outputs live under `data/` and `runs/`. They
> are never committed: each dataset and model has its own licence, and together they run to tens of
> gigabytes.

---

## Development

```bash
uv run ruff check . && uv run ruff format --check .   # lint and formatting
uv run mypy                                           # type check
uv run pytest                                         # tests on the CPU (as in CI)
uv run pytest -m gpu                                  # GPU tests (local only)
```
