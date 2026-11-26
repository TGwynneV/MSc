# daimonion

A research system for studying **faithfulness hallucination** in large language models by probing their
internal (hidden) states. Built for an MSc Data Science dissertation.

It runs in two modes that share one engine:

- **Self mode** — a model generates its own answer and a lightweight probe reads that same model's hidden
  states, asking whether the model "knows before it speaks" that it is about to hallucinate.
- **Reader mode** — a fixed reader model reads an answer written by another model; used to compare
  probes against a generative judge (Patronus Lynx-8B) and to test transfer across generators.

## Setup (Windows, NVIDIA GPU)

Requires [uv](https://docs.astral.sh/uv/). All dependencies install into a repo-local `.venv`; the
PyTorch build is selected by platform (CUDA 13.0 on Windows, CPU on Linux), so no flags are needed.

```bash
uv sync
```

Gated models (Llama) require accepting Meta's licence on Hugging Face and logging in once:

```bash
uv run hf auth login
```

Model weights are cached inside the repository at `data/hf-hub` (override with `HF_HUB_CACHE`).

## Usage

```bash
uv run daimonion diagnostics    # verify GPU, precision support and model access
```

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest                   # CPU tests (default)
uv run pytest -m gpu            # GPU tests (local only)
```

Data, extracted features and run outputs live under `data/` and `runs/` and are never committed.
