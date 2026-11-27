# Reproducing the results

This guide explains how to check or reproduce every number reported in the dissertation. There are
two levels:

1. **Check the reported numbers** from the committed results, with no GPU and no model downloads.
2. **Reproduce a study from scratch**, from the raw datasets to its decision. This needs the GPU
   set-up below and, for most studies, several hours.

## What is in the repository

| Path | Contents |
|---|---|
| `configs/preregistration/` | One pre-registration per confirmatory study, committed before its data were seen. `git log` on a file shows when it and each amendment were fixed |
| `results/` | One folder per study: a README with the result, the decision, the files and a **Reproduce** section, plus the run records the numbers came from. [`results/README.md`](results/README.md) is the index |
| `results/sealed_test_log.jsonl` | A copy of the log of every evaluation on a sealed test set |
| `src/daimonion/` | The pipeline. Each stage is a command: `uv run daimonion --help` lists them |

Every run folder under `results/` holds `config.json` (the options), `git.json` (the commit, and
whether the working tree had uncommitted changes), `environment.json` (software and hardware) and
`run.log`. A `SOURCE` file names the original run directory under `runs/`, which is not committed.

## Level 1: check the reported numbers (no GPU)

```bash
uv sync
```

Then, for any study, open its README under `results/` and compare it with the run files beside it
(`metrics.json`, `comparison.json`, `results.json` and so on). The figures are rebuilt from the
committed files alone:

```bash
uv run python results/figures/make_figures.py
```

The three analyses added late re-score saved predictions, so they need no GPU of their own, but
they also read the prepared datasets under `data/`, which the pipeline below creates (for the
endogenous studies, only after the model has generated its answers). The confound-baseline script
also needs the extracted hidden-state features. Once those exist:

```bash
uv run python results/late-secondaries/late_secondaries.py
uv run python results/exploratory-task-breakdown/task_breakdown.py
uv run python results/exploratory-confound-baselines/confound_baselines.py
```

Each script writes a new run record and should reproduce its committed output exactly (bootstrap
seed 0).

## Level 2: reproduce a study from scratch

### Hardware and software

The reported runs used one NVIDIA RTX 5080 (16 GB) under Windows 11, Python 3.12, PyTorch 2.14
(CUDA 13.0) and Transformers 5.17, all pinned in `uv.lock`. A GPU with 16 GB is enough for every
study, because the models run with 8-bit weights (w8). Detection results should reproduce on other
hardware to within floating-point noise. Cost results (H2, H2-parity) are specific to the GPU and
should be compared as ratios, not as seconds or joules.

### Set-up (once)

```bash
uv sync
uv run hf auth login
uv run daimonion diagnostics
uv run daimonion models download llama-3.1-8b qwen2.5-7b lynx-8b
uv run daimonion data prepare ragtruth halubench squad_v2 halueval
```

Llama-3.1-8B is gated: accept Meta's licence on Hugging Face before signing in. `models download`
and `data prepare` fetch each model and dataset at the pinned revision and check every dataset
against its SHA-256 checksums. Weights are cached under `data/hf-hub`.

### Running the studies

Run the studies in the order of the table below. Later studies reuse earlier outputs: H1-C reuses
the H1-A probe; H5 and H3c reuse the H4 probes; H2 uses the frozen H1-A and H4 probes; the
quantisation ablation compares against H1-A. Each README's **Reproduce** section gives the exact
commands, and Appendix *Command sequences* of the dissertation explains each step.

| Order | Study | Folder |
|---|---|---|
| 1 | H1-A (the primary endpoint) | `results/h1-regime-a/` |
| 2 | H4 and H4-early | `results/h4-self-mode/` |
| 3 | H3b | `results/h3b-leave-one-generator-out/` |
| 4 | H5 | `results/h5-self-vs-external/` |
| 5 | H1-C | `results/h1-regime-c/` |
| 6 | H1-B and H3a | `results/h1-regime-b-h3a/` |
| 7 | H3c | `results/h3c-self-mode-transfer/` |
| 8 | H2, then H2-parity | `results/h2-cost/` |
| 9 | Quantisation ablation | `results/ablation-quantisation/` |
| 10 | Late secondaries, confound baselines, task breakdown | `results/late-secondaries/`, `results/exploratory-*/` |

### The sealed-test log

Each test set may be evaluated by one probe only. The live log is `runs/sealed_test_log.jsonl`,
which a fresh clone does not contain, so a reproduction starts with an empty log. Evaluating a
second, different probe on a test set already in the log is refused unless the evaluation is
declared with `--allow-retest`. The pre-registrations declared every such repeat, and the READMEs
of H1-A, H3c and the quantisation ablation show the flag where it is needed. Compare your log with the committed copy in `results/` to check
that your reproduction made the same evaluations.

### What should match

- **Selections and AUROCs:** the position, layer and $C$ each selection chose, and every AUROC, to
  the reported three decimal places, allowing for rare differences in the last place from GPU
  arithmetic.
- **Intervals and $p$-values:** identical for the same scores, because every bootstrap uses seed 0.
- **Lynx judgements:** greedy decoding, so identical verdicts on the same hardware and software.
- **Costs:** the ratios and decisions, not the absolute times.
