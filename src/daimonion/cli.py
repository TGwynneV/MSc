"""Command-line interface: ``uv run daimonion <command>``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from daimonion.logsetup import configure_logging

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from daimonion.data.schema import Question
    from daimonion.features.store import Segment
    from daimonion.models.loading import LoadedModel
    from daimonion.probes.artifact import ProbeArtifact

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
console = Console()

_STYLE = {"pass": "green", "warn": "yellow", "fail": "bold red", "skip": "dim"}
Mode = Literal["reader", "self"]
_DEFAULT_TEMPLATE: dict[str, str] = {"reader": "reader-evaluative-v1", "self": "self-answer-v1"}


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    import logging

    configure_logging(logging.DEBUG if verbose else logging.INFO)


# --------------------------------------------------------------------------------------- helpers


def _limit_by_groups(frame: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """Whole groups only (never split a group), in a stable hashed order: reproducible subsets."""
    import hashlib

    if limit is None:
        return frame
    sizes = frame["group_key"].value_counts()
    order = sorted(sizes.index, key=lambda g: hashlib.sha256(str(g).encode()).hexdigest())
    chosen, total = [], 0
    for group in order:
        if total >= limit:
            break
        chosen.append(group)
        total += int(sizes[group])
    return frame[frame["group_key"].isin(set(chosen))].reset_index(drop=True)


def _segment_id(
    dataset: str, mode: str, precision: str, limit: int | None, keep_layers: int | None = None
) -> str:
    stem = f"{dataset}-self" if mode == "self" else dataset
    shortened = f"-first{keep_layers}" if keep_layers else ""
    return f"{stem}-{precision}{shortened}" + (f"-limit{limit}" if limit else "")


_KEEP_LAYERS_HELP = "Only the first N decoder layers (quantisation ablation; reader mode)"


def _load_model(model: str, precision: str | None) -> LoadedModel:
    from typing import cast

    from daimonion.models.loading import load_model
    from daimonion.models.registry import Precision, get_model

    spec = get_model(model)
    return load_model(spec, cast(Precision, precision or spec.default_precision))


def _self_questions(dataset: str, split: str, limit: int | None) -> list[Question]:
    import pandas as pd

    from daimonion.data.prepare import questions_path
    from daimonion.data.schema import questions_from_frame

    frame = pd.read_parquet(questions_path(dataset))
    if split != "all":
        frame = frame[frame["split"] == split].reset_index(drop=True)
    return questions_from_frame(_limit_by_groups(frame, limit))


# ----------------------------------------------------------------------------------- commands


@app.command()
def diagnostics(
    hub: Annotated[bool, typer.Option(help="Check Hugging Face login and model access.")] = True,
    load_check: Annotated[
        bool, typer.Option(help="Compare Llama-3.1-8B hidden states at w8 with a bf16 reference.")
    ] = False,
    throughput: Annotated[
        list[str] | None, typer.Option(help="Measure generation tokens/s for these model keys.")
    ] = None,
    parity: Annotated[
        list[str] | None,
        typer.Option(help="Check generation-vs-re-read hidden-state parity for these models."),
    ] = None,
    json_out: Annotated[Path | None, typer.Option("--json", help="Write results as JSON.")] = None,
) -> None:
    """Verify the GPU, numeric precision support, storage and model access."""
    from daimonion.diagnostics import checks_as_dicts, run_diagnostics

    checks = run_diagnostics(
        hub=hub,
        load_check=load_check,
        throughput=tuple(throughput or ()),
        parity=tuple(parity or ()),
    )
    table = Table(title="daimonion diagnostics")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail", overflow="fold")
    for check in checks:
        table.add_row(check.name, f"[{_STYLE[check.status]}]{check.status}[/]", check.detail)
    console.print(table)
    if json_out is not None:
        json_out.write_text(json.dumps(checks_as_dicts(checks), indent=2), encoding="utf-8")
    if any(c.status == "fail" for c in checks):
        raise typer.Exit(code=1)


models_app = typer.Typer(no_args_is_help=True, help="Manage model weights.")
app.add_typer(models_app, name="models")


@models_app.command("download")
def models_download(
    keys: Annotated[list[str], typer.Argument(help="Model keys, e.g. llama-3.1-8b lynx-8b")],
) -> None:
    """Download model weights and tokenisers at their pinned revisions."""
    from daimonion.models.loading import download_model
    from daimonion.models.registry import get_model

    for key in keys:
        path = download_model(get_model(key))
        console.print(f"[green]{key}[/] -> {path}")


data_app = typer.Typer(no_args_is_help=True, help="Download and prepare datasets.")
app.add_typer(data_app, name="data")


@data_app.command("prepare")
def data_prepare(
    keys: Annotated[list[str], typer.Argument(help="Dataset keys, e.g. ragtruth")],
    force: Annotated[bool, typer.Option(help="Rebuild even if already prepared.")] = False,
) -> None:
    """Download (pinned, checksum-verified), convert and validate datasets."""
    from daimonion.data.prepare import prepare

    for key in keys:
        report_file = prepare(key, force=force)
        console.print_json(data=json.loads(report_file.read_text(encoding="utf-8")))


@data_app.command("overlap")
def data_overlap(
    dataset: Annotated[str, typer.Option(help="Dataset whose questions' passages are checked")],
    against: Annotated[str, typer.Option(help="Reference dataset, e.g. squad_v2")],
    against_split: Annotated[
        str, typer.Option(help="Reference split: train | test | all")
    ] = "train",
    min_words: Annotated[int, typer.Option(help="Shortest sentence that counts")] = 8,
) -> None:
    """H3c: questions whose passage shares a verbatim sentence with the reference documents."""
    import pandas as pd

    from daimonion.data.overlap import overlapping
    from daimonion.data.prepare import questions_path
    from daimonion.evaluation.runs import Run

    target = pd.read_parquet(questions_path(dataset), columns=["question_id", "context"])
    reference = pd.read_parquet(questions_path(against), columns=["split", "context"])
    if against_split != "all":
        reference = reference[reference["split"] == against_split]
    if reference.empty:
        raise typer.BadParameter(f"{against} has no questions in split {against_split!r}")
    passages = dict(zip(target["question_id"], target["context"], strict=True))
    found = overlapping(passages, reference["context"].unique(), min_words=min_words)
    report = {
        "dataset": dataset,
        "against": f"{against}:{against_split}",
        "definition": f"a passage sentence of >= {min_words} words equals a reference sentence "
        "(lower-cased, whitespace collapsed)",
        "n_questions": len(passages),
        "n_reference_documents": int(reference["context"].nunique()),
        "n_overlapping_questions": len(found),
        "share_overlapping": len(found) / len(passages) if passages else 0.0,
    }
    run = Run(f"overlap-{dataset}-{against}", {"command": "data overlap", **report})
    run.save_json("overlap", report)
    run.save_frame(
        "overlapping_questions",
        pd.DataFrame(
            {"question_id": list(found), "n_shared_sentences": [len(v) for v in found.values()]}
        ),
    )
    console.print_json(data=report)
    console.print(f"[green]run[/] {run.path}")


@data_app.command("derive-answers")
def data_derive_answers(
    model: Annotated[str, typer.Option(help="Generator whose self-mode answers are used")],
    dataset: Annotated[str, typer.Option()],
    precision: Annotated[str, typer.Option()],
    force: Annotated[bool, typer.Option(help="Overwrite an existing derived dataset")] = False,
) -> None:
    """H5: a reader-mode dataset made of a generator's labelled self-mode answers."""
    import pandas as pd

    from daimonion.data.prepare import processed_path
    from daimonion.generation.pipeline import (
        answers_dataset_key,
        labelled_path,
        reader_examples_from_answers,
    )

    key = answers_dataset_key(dataset, model)
    out = processed_path(key)
    if out.exists() and not force:
        raise typer.BadParameter(f"{out} exists; reader features may depend on it (use --force)")
    labelled = pd.read_parquet(labelled_path(model, precision, dataset))
    if "rule_outcome" in labelled.columns:
        raise typer.BadParameter("The primary labels are judge-modified; expected rule labels")
    frame = reader_examples_from_answers(labelled, key)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    frame.to_parquet(partial, index=False)
    partial.replace(out)
    counts = {
        str(split): {str(k): int(v) for k, v in part["label"].value_counts().items()}
        for split, part in frame.groupby("split")
    }
    console.print_json(data={"dataset": key, "n": len(frame), "labels_by_split": counts})
    console.print(f"[green]derived dataset[/] {out}")


@app.command()
def generate(
    model: Annotated[str, typer.Option(help="Model key, e.g. llama-3.1-8b")],
    dataset: Annotated[str, typer.Option(help="Dataset with self-mode questions, e.g. squad_v2")],
    split: Annotated[str, typer.Option(help="train | test | none | all")] = "all",
    precision: Annotated[str | None, typer.Option(help="bf16 | fp16 | int8")] = None,
    max_new_tokens: Annotated[int, typer.Option()] = 64,
    batch_size: Annotated[int, typer.Option()] = 16,
    limit: Annotated[int | None, typer.Option(help="~N questions, whole groups")] = None,
) -> None:
    """Self mode, step 1: the model answers questions (greedy; exact token ids kept)."""
    from daimonion.generation.generate import GenerationConfig, generate_answers
    from daimonion.generation.pipeline import generations_dir
    from daimonion.models.prompts import SELF_ANSWER_V1

    questions = _self_questions(dataset, split, limit)
    loaded = _load_model(model, precision)
    out = generations_dir(model, loaded.precision, dataset + (f"-limit{limit}" if limit else ""))
    config = GenerationConfig(max_new_tokens=max_new_tokens, batch_size=batch_size)
    frame = generate_answers(loaded, SELF_ANSWER_V1, questions, out, config)
    console.print(f"[green]{len(frame)} answers[/] -> {out}")


@app.command()
def label(
    model: Annotated[str, typer.Option()],
    dataset: Annotated[str, typer.Option()],
    precision: Annotated[str, typer.Option()],
    split: Annotated[str, typer.Option(help="Must match `generate`")] = "all",
    limit: Annotated[int | None, typer.Option(help="Must match `generate`")] = None,
    f1_correct: Annotated[float, typer.Option()] = 0.5,
    f1_wrong: Annotated[float, typer.Option()] = 0.2,
    handcheck_quota: Annotated[
        list[str] | None,
        typer.Option(help="OUTCOME=N per hand-check stratum (repeatable); default 50 per outcome"),
    ] = None,
) -> None:
    """Self mode, step 2: grade the model's answers against gold answers."""
    import pandas as pd

    from daimonion.generation.generate import load_generations
    from daimonion.generation.pipeline import generations_dir, label_generations, labelled_path

    name = dataset + (f"-limit{limit}" if limit else "")
    existing = labelled_path(model, precision, name)
    if existing.exists() and "rule_outcome" in pd.read_parquet(existing).columns:
        raise typer.BadParameter(
            f"{existing} holds judge-reviewed labels; relabelling would discard them. "
            "Move it aside first if that is really intended."
        )
    generations = load_generations(generations_dir(model, precision, name))
    if generations.empty:
        raise typer.BadParameter("No generations found; run `daimonion generate` first")
    questions = _self_questions(dataset, split, limit)
    quotas: dict[str, int] | None = None
    if handcheck_quota:
        quotas = {}
        for spec in handcheck_quota:
            outcome, _, count = spec.partition("=")
            if not outcome or not count.isdigit() or outcome in quotas:
                raise typer.BadParameter(
                    f"--handcheck-quota must be OUTCOME=N, once each: {spec!r}"
                )
            quotas[outcome] = int(count)
    out = label_generations(
        questions,
        generations,
        model,
        precision,
        name,
        f1_correct,
        f1_wrong,
        handcheck_quotas=quotas,
    )
    console.print_json(data=json.loads(out.with_suffix(".labels.json").read_text(encoding="utf-8")))
    console.print(
        f"[green]labels[/] {out}\n[yellow]hand-check sheet[/] {out.with_suffix('.handcheck.csv')}"
    )


@app.command()
def judge(
    model: Annotated[str, typer.Option(help="Generator whose answers are judged")],
    dataset: Annotated[str, typer.Option()],
    precision: Annotated[str, typer.Option(help="Generator precision (as in `label`)")],
    judge_model: Annotated[str, typer.Option(help="Different-family judge")] = "qwen2.5-7b",
    judge_precision: Annotated[str | None, typer.Option()] = None,
    handcheck: Annotated[
        Path | None,
        typer.Option(help="Completed hand-check sheet (default: *.handcheck.completed.csv)"),
    ] = None,
    token_budget: Annotated[int, typer.Option()] = 16384,
) -> None:
    """Self mode: answer-equivalence judge on answers the rules cannot confirm (pre-registered)."""
    import pandas as pd

    from daimonion.evaluation.runs import Run
    from daimonion.generation.judge import (
        JUDGE_TEMPLATE_ID,
        VERDICT_OUTCOME,
        adoption_test,
        apply_judge,
        in_scope,
        judge_answers,
        template_hash,
    )
    from daimonion.generation.pipeline import NO_LABEL, labelled_path

    path = labelled_path(model, precision, dataset)
    labelled = pd.read_parquet(path)
    if "rule_outcome" in labelled.columns:  # re-run: start again from the rule labels
        labelled = labelled.assign(outcome=labelled["rule_outcome"], label=labelled["rule_label"])
        labelled = labelled.drop(columns=["rule_outcome", "rule_label", "label_source"])
    sheet_path = handcheck or path.with_suffix(".handcheck.completed.csv")
    sheet = pd.read_csv(sheet_path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    if "human_verdict" not in sheet.columns or (sheet["human_verdict"].str.strip() == "").any():
        raise typer.BadParameter(f"{sheet_path} is not a completed hand check")

    scope = labelled[in_scope(labelled)]
    loaded = _load_model(judge_model, judge_precision)
    run = Run(
        f"judge-{model}-{dataset}",
        {
            "command": "judge",
            "labels": str(path),
            "judge_model": judge_model,
            "judge_hf_id": loaded.spec.hf_id,
            "judge_revision": loaded.resolved_revision,
            "judge_precision": loaded.precision,
            "template_id": JUDGE_TEMPLATE_ID,
            "template_hash": template_hash(),
            "n_in_scope": len(scope),
            "in_scope_by_split": scope["split"].value_counts().to_dict(),
            "handcheck": str(sheet_path),
        },
    )
    verdicts = judge_answers(loaded, scope, token_budget=token_budget)
    run.save_frame("verdicts", verdicts)

    checked = sheet[["example_id", "human_verdict"]].merge(
        scope[["example_id", "outcome"]], on="example_id"
    )
    judge_outcome = verdicts.set_index("example_id")["verdict"].map(VERDICT_OUTCOME)
    checked["judge_outcome"] = checked["example_id"].map(judge_outcome)
    run.save_frame("handcheck_comparison", checked)
    report: dict[str, object] = {
        "adoption": adoption_test(checked),
        "verdicts_by_rule_outcome": pd.crosstab(
            scope["outcome"], verdicts["verdict"].to_numpy()
        ).to_dict(),
    }
    if report["adoption"]["adopted"]:  # type: ignore[index]
        final = apply_judge(labelled, verdicts, NO_LABEL)
        partial = path.with_name(path.name + ".partial")
        final.to_parquet(partial, index=False)
        partial.replace(path)
        report["final_label_counts"] = {
            split: part["outcome"].value_counts().to_dict()
            for split, part in final.groupby("split")
        }
    run.save_json("report", report)
    console.print_json(data=report)
    console.print(f"[green]run[/] {run.path}")


@app.command("repair-labels")
def repair_labels_cmd(
    model: Annotated[str, typer.Option()],
    dataset: Annotated[str, typer.Option()],
    precision: Annotated[str, typer.Option()],
    judge_run: Annotated[Path, typer.Option(help="Run folder of a `judge` run (its verdicts)")],
    force: Annotated[bool, typer.Option(help="Overwrite existing repaired labels")] = False,
) -> None:
    """Exploratory: write judge-repaired self-mode labels beside the primary (rule) labels."""
    import pandas as pd

    from daimonion.evaluation.runs import Run
    from daimonion.generation.judge import REPAIR_OUTCOMES, repair_labels
    from daimonion.generation.pipeline import NO_LABEL, labelled_path, repaired_path

    primary = pd.read_parquet(labelled_path(model, precision, dataset))
    if "rule_outcome" in primary.columns:
        raise typer.BadParameter("The primary labels are already judge-modified")
    out = repaired_path(model, precision, dataset)
    if out.exists() and not force:
        raise typer.BadParameter(f"{out} exists; probes may depend on it (use --force)")
    verdicts = pd.read_parquet(judge_run / "verdicts.parquet")
    repaired = repair_labels(primary, verdicts, NO_LABEL)
    changed = repaired["label"].to_numpy() != primary["label"].to_numpy()
    run = Run(
        f"repair-labels-{model}-{dataset}",
        {
            "command": "repair-labels",
            "labels": str(labelled_path(model, precision, dataset)),
            "judge_run": str(judge_run),
            "repair_outcomes": list(REPAIR_OUTCOMES),
            "output": str(out),
        },
    )
    summary = {
        "n_repaired_by_judge": int((repaired["label_source"] == "judge").sum()),
        "n_labels_changed": int(changed.sum()),
        "changes": pd.crosstab(
            primary.loc[changed, "outcome"], repaired.loc[changed, "outcome"]
        ).to_dict(),
        "label_counts": {
            str(split): {
                name: {
                    str(k): int(v) for k, v in table.loc[part.index, "label"].value_counts().items()
                }
                for name, table in (("primary", primary), ("repaired", repaired))
            }
            for split, part in primary.groupby("split")
        },
    }
    partial = out.with_name(out.name + ".partial")
    repaired.to_parquet(partial, index=False)
    partial.replace(out)
    run.save_json("summary", summary)
    console.print_json(data=summary)
    console.print(f"[green]repaired labels[/] {out}\n[green]run[/] {run.path}")


@app.command()
def extract(
    model: Annotated[str, typer.Option(help="Model key, e.g. llama-3.1-8b")],
    dataset: Annotated[str, typer.Option(help="Prepared dataset key, e.g. ragtruth")],
    mode: Annotated[str, typer.Option(help="reader | self")] = "reader",
    precision: Annotated[str | None, typer.Option(help="bf16 | fp16 | int8")] = None,
    token_budget: Annotated[int, typer.Option(help="Max padded tokens per batch")] = 8192,
    max_tokens: Annotated[int, typer.Option(help="Exclude (never truncate) longer inputs")] = 4096,
    limit: Annotated[int | None, typer.Option(help="~N examples, whole groups")] = None,
    keep_layers: Annotated[int | None, typer.Option(help=_KEEP_LAYERS_HELP)] = None,
) -> None:
    """Extract hidden states for every layer at the analysis positions.

    With ``--keep-layers N`` the model keeps only its first N decoder layers, so an 8B model fits
    at bf16. Layers 1..N are exactly those of the full model; the answer-token statistics computed
    through the output head are not the full model's and must not be used as baselines.
    """
    import pandas as pd

    from daimonion.config import get_paths
    from daimonion.data.prepare import processed_path
    from daimonion.extraction.extract import Extractor
    from daimonion.extraction.reader import extract_reader
    from daimonion.generation.generate import load_generations
    from daimonion.generation.pipeline import generations_dir, self_items
    from daimonion.models.positions import ALL_POSITIONS
    from daimonion.models.prompts import get_template

    if mode not in _DEFAULT_TEMPLATE:
        raise typer.BadParameter("mode must be 'reader' or 'self'")
    template = get_template(_DEFAULT_TEMPLATE[mode])
    if keep_layers is None:
        loaded = _load_model(model, precision)
    else:
        from daimonion.evaluation.cost_parity import load_shortened
        from daimonion.models.registry import get_model

        if mode != "reader" or precision not in ("bf16", "w8"):
            raise typer.BadParameter("--keep-layers needs --mode reader and --precision bf16|w8")
        loaded = load_shortened(get_model(model), precision, keep_layers)
    segment_id = _segment_id(dataset, mode, loaded.precision, limit, keep_layers)
    if mode == "reader":
        frame = _limit_by_groups(pd.read_parquet(processed_path(dataset)), limit)
        root = extract_reader(
            loaded, template, frame, segment_id, ALL_POSITIONS, token_budget, max_tokens
        )
    else:
        name = dataset + (f"-limit{limit}" if limit else "")
        generations = load_generations(generations_dir(model, loaded.precision, name))
        positions = tuple(p for p in ALL_POSITIONS if p != "final")
        extractor = Extractor(loaded, template, positions, token_budget, max_tokens)
        root = extractor.run(self_items(generations), get_paths().features, segment_id)
    console.print(f"[green]segment[/] {root}")


@app.command()
def lynx(
    dataset: Annotated[str, typer.Option(help="ragtruth | halubench | halueval")],
    split: Annotated[str, typer.Option(help="train | test | none | all")] = "all",
    precision: Annotated[str | None, typer.Option(help="bf16 | fp16 | int8")] = None,
    token_budget: Annotated[int, typer.Option(help="(prompt + 600) x batch size")] = 20000,
    max_batch: Annotated[int, typer.Option()] = 32,
    limit: Annotated[int | None, typer.Option(help="~N items, whole groups")] = None,
) -> None:
    """Run the Lynx judge baseline (resumable; outputs under data/baselines)."""
    import pandas as pd

    from daimonion.baselines.lynx import JudgeItem, LynxConfig, run_lynx, summary
    from daimonion.config import get_paths
    from daimonion.data.prepare import processed_path

    frame = pd.read_parquet(processed_path(dataset))
    if split != "all":
        frame = frame[frame["split"] == split].reset_index(drop=True)
    frame = _limit_by_groups(frame, limit)
    items = []
    for row in frame.itertuples(index=False):
        meta = json.loads(str(row.meta))
        question = meta.get("judge_question") or (
            "" if pd.isna(row.question) else str(row.question)
        )
        context = meta.get("judge_document") or str(row.context)
        items.append(JudgeItem(str(row.example_id), str(question), str(context), str(row.answer)))

    loaded = _load_model("lynx-8b", precision)
    name = f"{dataset}-{split}" + (f"-limit{limit}" if limit else "")
    out = get_paths().data / "baselines" / f"lynx-8b-{loaded.precision}" / name
    config = LynxConfig(token_budget=token_budget, max_batch=max_batch)
    result = run_lynx(loaded, items, out, config)
    console.print_json(data=summary(result))
    console.print(f"[green]judgements[/] {out}")


probe_app = typer.Typer(no_args_is_help=True, help="Train and evaluate probes.")
app.add_typer(probe_app, name="probe")


@probe_app.command("sweep")
def probe_sweep_cmd(
    model: Annotated[str, typer.Option(help="Model key the segment was extracted with")],
    dataset: Annotated[str, typer.Option(help="Dataset key")],
    precision: Annotated[str, typer.Option(help="Precision the segment was extracted at")],
    mode: Annotated[str, typer.Option(help="reader | self")] = "reader",
    folds: Annotated[int, typer.Option(help="Grouped CV folds")] = 5,
    c: Annotated[float, typer.Option("--c", help="Inverse L2 strength")] = 1.0,
    n_boot: Annotated[int, typer.Option(help="Grouped bootstrap resamples")] = 1000,
    limit: Annotated[int | None, typer.Option(help="Must match the extraction's --limit")] = None,
) -> None:
    """Descriptive per-layer sweep on the training pool only (sealed test rows are never used)."""
    import numpy as np
    import pandas as pd

    from daimonion.baselines.trivial import baseline_features
    from daimonion.data.prepare import processed_path
    from daimonion.data.splits import grouped_kfold
    from daimonion.evaluation.plots import plot_layer_sweep
    from daimonion.evaluation.runs import Run
    from daimonion.extraction.reader import aligned_frame, find_segment
    from daimonion.generation.pipeline import NO_LABEL, labelled_path
    from daimonion.probes.sweep import baseline_scores, probe_sweep

    if mode not in _DEFAULT_TEMPLATE:
        raise typer.BadParameter("mode must be 'reader' or 'self'")
    template = _DEFAULT_TEMPLATE[mode]
    segment = find_segment(model, _segment_id(dataset, mode, precision, limit), template)
    if mode == "reader":
        source = _limit_by_groups(pd.read_parquet(processed_path(dataset)), limit)
    else:
        name = dataset + (f"-limit{limit}" if limit else "")
        source = pd.read_parquet(labelled_path(model, precision, name))
    frame = aligned_frame(source, segment)
    in_pool = frame["split"].isin(["train", "none"]).to_numpy() & (
        frame["label"].to_numpy() != NO_LABEL
    )
    pool = np.flatnonzero(in_pool).astype(np.int64)
    cv = grouped_kfold(frame, n_splits=folds, seed=0, rows=pool)

    config = {
        "command": "probe sweep",
        "mode": mode,
        "model": model,
        "dataset": dataset,
        "precision": precision,
        "template": template,
        "segment": str(segment.root),
        "segment_manifest": segment.manifest,
        "folds": folds,
        "C": c,
        "n_boot": n_boot,
        "limit": limit,
        "pool": "split in {train, none} and labelled",
        "n_pool": len(pool),
    }
    run = Run(f"sweep-{mode}-{model}-{dataset}", config)
    result = probe_sweep(segment, frame, cv, C=c, n_boot=n_boot)
    extras = segment.extras().drop(columns="row")
    baselines = baseline_scores(baseline_features(frame, extras), frame, cv, n_boot=n_boot)
    table = pd.concat([result.table, baselines], ignore_index=True)
    run.save_frame("sweep", table)
    run.save_frame("oof_predictions", result.oof)
    plot_layer_sweep(
        table, f"{model} / {dataset} ({mode}, {precision})", run.path / "sweep.png", folds
    )
    console.print(result.table.sort_values("auroc", ascending=False).head(5).to_string(index=False))
    console.print(baselines.to_string(index=False))
    console.print(f"[green]run[/] {run.path}")


def _training_pool(
    frame: pd.DataFrame, pool_split: str | None, subset: str | None
) -> tuple[np.ndarray, str]:
    """Row positions of the labelled training pool, and a description for the run record.

    By default the pool is every labelled row in the train or none splits. Datasets with no
    training split (HaluBench) train within ``pool_split``, optionally within one ``subset``.
    """
    import numpy as np

    from daimonion.generation.pipeline import NO_LABEL

    splits = [pool_split] if pool_split else ["train", "none"]
    mask = frame["split"].isin(splits).to_numpy() & (frame["label"].to_numpy() != NO_LABEL)
    description = "split in {" + ", ".join(splits) + "}, labelled"  # as recorded before
    if subset is not None:
        mask &= frame["subset"].to_numpy() == subset
        description += f", subset {subset}"
    return np.flatnonzero(mask).astype(np.int64), description


_LABEL_SETS = ("primary", "repaired")
_LABELS_HELP = "Self mode: primary (rule) labels, or the exploratory judge-repaired labels"


def _label_suffix(labels: str) -> str:
    if labels not in _LABEL_SETS:
        raise typer.BadParameter(f"--labels must be one of {_LABEL_SETS}")
    return "" if labels == "primary" else f"-{labels}"


def _aligned_for(
    model: str,
    dataset: str,
    precision: str,
    mode: str,
    limit: int | None,
    labels: str = "primary",
    keep_layers: int | None = None,
) -> tuple[Segment, pd.DataFrame]:
    """(segment, row-aligned frame) for a model/dataset/mode: reader examples or self labels."""
    import pandas as pd

    from daimonion.data.prepare import processed_path
    from daimonion.extraction.reader import aligned_frame, find_segment
    from daimonion.generation.pipeline import labelled_path, repaired_path

    _label_suffix(labels)
    segment = find_segment(
        model, _segment_id(dataset, mode, precision, limit, keep_layers), _DEFAULT_TEMPLATE[mode]
    )
    if mode == "reader":
        if labels != "primary":
            raise typer.BadParameter("Repaired labels exist only for self mode")
        source = _limit_by_groups(pd.read_parquet(processed_path(dataset)), limit)
    else:
        name = dataset + (f"-limit{limit}" if limit else "")
        path = (labelled_path if labels == "primary" else repaired_path)(model, precision, name)
        if not path.exists():
            raise typer.BadParameter(f"No {labels} labels at {path}")
        source = pd.read_parquet(path)
    return segment, aligned_frame(source, segment)


@probe_app.command("fit")
def probe_fit(
    model: Annotated[str, typer.Option()],
    dataset: Annotated[str, typer.Option()],
    precision: Annotated[str, typer.Option()],
    mode: Annotated[str, typer.Option(help="reader | self")] = "reader",
    outer_splits: Annotated[int, typer.Option()] = 5,
    inner_splits: Annotated[int, typer.Option()] = 3,
    top_k: Annotated[int, typer.Option()] = 3,
    positions: Annotated[
        list[str] | None,
        typer.Option("--position", help="Restrict selection to these positions (repeatable)"),
    ] = None,
    labels_set: Annotated[str, typer.Option("--labels", help=_LABELS_HELP)] = "primary",
    pool_split: Annotated[
        str | None,
        typer.Option(
            help="Train within this split instead of {train, none} (e.g. test for HaluBench)"
        ),
    ] = None,
    subset: Annotated[
        str | None, typer.Option(help="Restrict the training pool to one subset")
    ] = None,
    limit: Annotated[int | None, typer.Option(help="Must match the extraction's --limit")] = None,
    layers: Annotated[
        list[str] | None,
        typer.Option("--layer", help="Restrict selection to these layers, e.g. L19 (repeatable)"),
    ] = None,
    c_grid: Annotated[
        list[float] | None,
        typer.Option("--c-grid", help="Replace the C grid, e.g. 0.01 (repeatable)"),
    ] = None,
    keep_layers: Annotated[int | None, typer.Option(help=_KEEP_LAYERS_HELP)] = None,
) -> None:
    """Nested grouped CV on the training pool; saves a frozen, fingerprinted probe artifact."""
    import numpy as np

    from daimonion.config import get_paths
    from daimonion.evaluation.protocol import NestedCV, ProtocolConfig
    from daimonion.evaluation.runs import Run, git_state
    from daimonion.probes.artifact import build_artifact, save_artifact

    segment, frame = _aligned_for(model, dataset, precision, mode, limit, labels_set, keep_layers)
    if positions and not set(positions) <= set(segment.positions):
        raise typer.BadParameter(f"--position must be among {segment.positions}")
    if layers and not set(layers) <= set(segment.layers):
        raise typer.BadParameter(f"--layer must be among {segment.layers}")
    if c_grid is not None and (not c_grid or any(c <= 0 for c in c_grid)):
        raise typer.BadParameter("--c-grid values must be positive")
    restricted = ("-" + "+".join(positions) if positions else "") + _label_suffix(labels_set)
    restricted += "-" + "+".join(layers) if layers else ""
    restricted += "-C" + "+".join(f"{c:g}" for c in c_grid) if c_grid else ""
    restricted = (f"-first{keep_layers}" if keep_layers else "") + restricted
    restricted = (f"-{subset}" if subset else "") + restricted
    labels = frame["label"].to_numpy()
    pool, pool_description = _training_pool(frame, pool_split, subset)
    if len(pool) == 0:
        raise typer.BadParameter(f"The training pool is empty ({pool_description})")
    config = ProtocolConfig(
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        top_k=top_k,
        positions=tuple(positions) if positions else None,
        layers=tuple(layers) if layers else None,
        C_grid=tuple(c_grid) if c_grid else ProtocolConfig.C_grid,
    )
    run = Run(
        f"fit-{mode}-{model}-{dataset}{restricted}",
        {
            "command": "probe fit",
            "model": model,
            "dataset": dataset,
            "precision": precision,
            "mode": mode,
            "limit": limit,
            "labels": labels_set,
            "pool": pool_description,
            "protocol": config.__dict__,
            "segment": str(segment.root),
            "keep_layers": keep_layers,
            "n_pool": len(pool),
        },
    )
    result = NestedCV(segment, frame, pool.astype(np.int64), config).run()
    training = {
        "dataset": dataset + (f"-limit{limit}" if limit else ""),
        "mode": mode,
        "labels": labels_set,
        "pool": pool_description,
        "subset": subset,
        "n": len(pool),
        "prevalence": float(labels[pool].mean()),
        "n_groups": int(frame["group_key"].iloc[pool].nunique()),
        "segment_id": segment.manifest.get("segment_id"),
    }
    artifact = build_artifact(
        result, segment, training, {"git": git_state(get_paths().root), "run": str(run.path)}
    )
    target = (
        get_paths().root
        / "artifacts"
        / "probes"
        / f"{model}-{precision}"
        / f"{mode}-{training['dataset']}{restricted}"
    )
    saved = save_artifact(artifact, target)
    run.save_frame("selection_scores", result.scores)
    run.save_frame("outer_predictions", result.outer_frame(frame))
    run.save_json(
        "result",
        {
            "artifact": str(saved),
            "artifact_id": artifact.artifact_id,
            "final": str(result.final_candidate),
            "chosen_per_run": {k: str(v) for k, v in result.chosen_per_run.items()},
            "outer_estimate": artifact.estimate,
            "calibration": artifact.calibration.__dict__,
            "threshold": artifact.threshold,
        },
    )
    console.print(
        f"final probe: [bold]{result.final_candidate}[/]  outer AUROC {result.outer_estimate}"
    )
    console.print(f"chosen per outer run: {[str(c) for c in result.chosen_per_run.values()]}")
    console.print(f"[green]artifact[/] {saved}\n[green]run[/] {run.path}")


@probe_app.command("logo")
def probe_logo(
    model: Annotated[str, typer.Option()],
    precision: Annotated[str, typer.Option()],
    reference: Annotated[Path, typer.Option(help="In-distribution reference artifact (H1 probe)")],
    dataset: Annotated[str, typer.Option()] = "ragtruth",
    held_out: Annotated[
        list[str] | None,
        typer.Option("--held-out", help="Generators to hold out (repeatable; default: all)"),
    ] = None,
    family_alpha: Annotated[float, typer.Option(help="Split across all generators")] = 0.05,
    n_boot: Annotated[int, typer.Option()] = 5000,
) -> None:
    """H3b: leave one generator out; full nested CV per fold, sealed test on the held-out one."""
    import numpy as np
    import pandas as pd

    from daimonion.config import get_paths
    from daimonion.evaluation.metrics import auroc
    from daimonion.evaluation.protocol import NestedCV, ProtocolConfig
    from daimonion.evaluation.runs import Run, git_state
    from daimonion.evaluation.sealed import SealedTestSet
    from daimonion.evaluation.stats import grouped_bootstrap, paired_grouped_bootstrap
    from daimonion.generation.pipeline import NO_LABEL
    from daimonion.probes.artifact import build_artifact, load_artifact, save_artifact

    segment, frame = _aligned_for(model, dataset, precision, "reader", None)
    generators = sorted(frame["generator"].dropna().unique())
    targets = held_out or generators
    if not set(targets) <= set(generators):
        raise typer.BadParameter(f"--held-out must be among {generators}")
    ref_artifact = load_artifact(reference)
    labels = frame["label"].to_numpy(dtype=np.int64)
    split, gen = frame["split"].to_numpy(), frame["generator"].to_numpy()
    groups = frame["group_key"].to_numpy(dtype=object)
    alpha = family_alpha / len(generators)  # Bonferroni across all generators, not just targets

    for held in targets:
        pool = np.flatnonzero((split == "train") & (gen != held) & (labels != NO_LABEL))
        test = np.flatnonzero((split == "test") & (gen == held) & (labels != NO_LABEL))
        config = ProtocolConfig()
        run = Run(
            f"logo-{model}-{dataset}-{held}",
            {
                "command": "probe logo",
                "model": model,
                "dataset": dataset,
                "precision": precision,
                "held_out": held,
                "protocol": config.__dict__,
                "segment": str(segment.root),
                "n_pool": len(pool),
                "n_test": len(test),
                "reference": str(reference),
                "reference_artifact_id": ref_artifact.artifact_id,
                "alpha_one_sided": alpha,
                "n_boot": n_boot,
            },
        )
        result = NestedCV(segment, frame, pool.astype(np.int64), config).run()
        training = {
            "dataset": dataset,
            "mode": "reader",
            "pool": f"official train split, generators other than {held}, labelled",
            "held_out_generator": held,
            "n": len(pool),
            "prevalence": float(labels[pool].mean()),
            "n_groups": int(pd.unique(groups[pool]).size),
            "segment_id": segment.manifest.get("segment_id"),
        }
        artifact = build_artifact(
            result, segment, training, {"git": git_state(get_paths().root), "run": str(run.path)}
        )
        target = get_paths().root / "artifacts" / "probes" / f"{model}-{precision}"
        saved = save_artifact(artifact, target / f"reader-{dataset}-logo" / held)
        sealed = SealedTestSet(dataset, "test", f"generator={held}", frame, test.astype(np.int64))
        metrics, preds = sealed.evaluate(
            artifact, segment, note=f"H3b fold probe, {held} held out (pre-registered)"
        )
        ref_metrics, ref_preds = sealed.evaluate(
            ref_artifact,
            segment,
            allow_retest=True,
            note=f"H3b in-distribution reference, {held} held out (pre-registered)",
        )
        y, g = labels[test], groups[test]
        fold_p, ref_p = preds["p_raw"].to_numpy(), ref_preds["p_raw"].to_numpy()
        bound = grouped_bootstrap(auroc, y, fold_p, g, n_boot=n_boot, alpha=2 * alpha)
        cost = paired_grouped_bootstrap(auroc, y, fold_p, ref_p, g, n_boot=n_boot, alpha=0.05)
        summary = {
            "held_out": held,
            "artifact": str(saved),
            "artifact_id": artifact.artifact_id,
            "selected": str(result.final_candidate),
            "outer_estimate": artifact.estimate,
            "n_test": len(test),
            "prevalence": float(y.mean()),
            "auroc": bound.estimate,
            "auroc_one_sided_lower": bound.low,
            "success": bound.low > 0.5,
            "fold_metrics": metrics,
            "reference_auroc": float(ref_metrics["auroc"]),
            "cost_of_transfer": cost.estimate,
            "cost_of_transfer_ci95": (cost.low, cost.high),
            "retained_share": (bound.estimate - 0.5) / (float(ref_metrics["auroc"]) - 0.5),
        }
        run.save_json("result", summary)
        run.save_frame("selection_scores", result.scores)
        run.save_frame("predictions", preds.assign(p_reference=ref_p))
        console.print_json(data={k: v for k, v in summary.items() if k != "fold_metrics"})
        console.print(f"[green]run[/] {run.path}")


@probe_app.command("transfer-matrix")
def probe_transfer_matrix(
    probes: Annotated[
        list[str], typer.Option("--probe", help="NAME=artifact directory (one matrix row each)")
    ],
    tests: Annotated[
        list[str], typer.Option("--test", help="NAME=dataset:split[:subset] (one column each)")
    ],
    in_domain: Annotated[
        list[str] | None,
        typer.Option("--in-domain", help="NAME=fit run folder or AUROC (the diagonal)"),
    ] = None,
    note: Annotated[str, typer.Option()] = "H3a transfer matrix cell (pre-registered)",
    family_alpha: Annotated[float, typer.Option(help="Holm family-wise alpha")] = 0.05,
    n_boot: Annotated[int, typer.Option()] = 5000,
) -> None:
    """H3a: every frozen probe on every other dataset; Holm across the cells (AUROC > 0.5)."""
    import numpy as np

    from daimonion.evaluation.compare import transfer_family
    from daimonion.evaluation.metrics import auroc
    from daimonion.evaluation.runs import Run
    from daimonion.evaluation.sealed import SealedTestSet
    from daimonion.evaluation.stats import grouped_p_at_most
    from daimonion.generation.pipeline import NO_LABEL
    from daimonion.probes.artifact import load_artifact

    def named(specs: list[str], what: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for spec in specs:
            name, _, value = spec.partition("=")
            if not name or not value or name in out:
                raise typer.BadParameter(
                    f"--{what} must be NAME=value with a unique NAME: {spec!r}"
                )
            out[name] = value
        return out

    probe_paths, test_specs = named(probes, "probe"), named(tests, "test")
    diagonal: dict[str, float] = {}
    for name, value in named(in_domain or [], "in-domain").items():
        try:
            diagonal[name] = float(value)
        except ValueError:
            result = json.loads((Path(value) / "result.json").read_text(encoding="utf-8"))
            diagonal[name] = float(result["outer_estimate"]["auroc"])
    run = Run(
        "transfer-matrix",
        {
            "command": "probe transfer-matrix",
            "probes": probe_paths,
            "tests": test_specs,
            "in_domain": diagonal,
            "note": note,
            "family_alpha": family_alpha,
            "n_boot": n_boot,
        },
    )
    loaded: dict[tuple[str, str, str], tuple[Segment, pd.DataFrame]] = {}
    cells: list[dict[str, object]] = []
    for train_name, artifact_path in probe_paths.items():
        artifact = load_artifact(Path(artifact_path))
        fp = artifact.fingerprint
        for test_name, spec in test_specs.items():
            if test_name == train_name:
                continue  # the diagonal is the in-domain estimate, never the training data
            dataset, split, *rest = spec.split(":")
            subset = rest[0] if rest else None
            key = (str(fp["model_key"]), dataset, str(fp["precision"]))
            if key not in loaded:
                loaded[key] = _aligned_for(key[0], dataset, key[2], str(fp["mode"]), None)
            segment, frame = loaded[key]
            mask = (frame["split"].to_numpy() == split) & (frame["label"].to_numpy() != NO_LABEL)
            if subset is not None:
                mask &= frame["subset"].to_numpy() == subset
            rows = np.flatnonzero(mask).astype(np.int64)
            sealed = SealedTestSet(dataset, split, subset, frame, rows)
            metrics, preds = sealed.evaluate(
                artifact,
                segment,
                allow_retest=True,
                note=f"{note}: {train_name} -> {test_name}",
                n_boot=n_boot,
                check_polarity=False,  # below chance is a legitimate transfer result
            )
            groups = frame["group_key"].to_numpy(dtype=object)[rows]
            p = grouped_p_at_most(auroc, preds["label"], preds["p_raw"], groups, 0.5, n_boot=n_boot)
            run.save_frame(f"predictions__{train_name}__{test_name}", preds)
            cells.append(
                {
                    "train": train_name,
                    "test": test_name,
                    "artifact_id": artifact.artifact_id,
                    "n": len(rows),
                    "prevalence": metrics["prevalence"],
                    "auroc": metrics["auroc"],
                    "auroc_ci95": (metrics["auroc_low"], metrics["auroc_high"]),
                    "p_at_most_chance": p,
                }
            )
            log_line = f"{train_name} -> {test_name}: AUROC {metrics['auroc']:.3f}"
            console.print(log_line)
    matrix = transfer_family(cells, diagonal, alpha=family_alpha)
    run.save_json("matrix", matrix)
    console.print(f"[green]run[/] {run.path}")


@probe_app.command("baselines")
def probe_baselines(
    model: Annotated[str, typer.Option()],
    dataset: Annotated[str, typer.Option()],
    precision: Annotated[str, typer.Option()],
    mode: Annotated[str, typer.Option(help="reader | self")] = "reader",
    outer_splits: Annotated[int, typer.Option(help="Must match `probe fit`")] = 5,
    seed: Annotated[int, typer.Option(help="Must match `probe fit`")] = 0,
    n_boot: Annotated[int, typer.Option()] = 1000,
    limit: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Confound baselines on exactly the outer folds `probe fit` uses (training pool only)."""
    import numpy as np

    from daimonion.baselines.trivial import baseline_features
    from daimonion.data.splits import grouped_kfold
    from daimonion.evaluation.runs import Run
    from daimonion.generation.pipeline import NO_LABEL
    from daimonion.probes.sweep import baseline_scores

    segment, frame = _aligned_for(model, dataset, precision, mode, limit)
    labels = frame["label"].to_numpy()
    pool = np.flatnonzero(frame["split"].isin(["train", "none"]).to_numpy() & (labels != NO_LABEL))
    folds = grouped_kfold(frame, outer_splits, seed, rows=pool.astype(np.int64))
    run = Run(
        f"baselines-{mode}-{model}-{dataset}",
        {
            "command": "probe baselines",
            "model": model,
            "dataset": dataset,
            "precision": precision,
            "mode": mode,
            "outer_splits": outer_splits,
            "seed": seed,
            "n_pool": len(pool),
        },
    )
    extras = segment.extras().drop(columns="row")
    table = baseline_scores(baseline_features(frame, extras), frame, folds, n_boot=n_boot)
    run.save_frame("baselines", table)
    console.print(table.to_string(index=False))
    console.print(f"[green]run[/] {run.path}")


@probe_app.command("test")
def probe_test(
    artifact_path: Annotated[Path, typer.Option("--artifact", help="Directory of a saved probe")],
    dataset: Annotated[str, typer.Option()],
    split: Annotated[str, typer.Option()] = "test",
    subset: Annotated[str | None, typer.Option(help="e.g. QA for RAGTruth regime A")] = None,
    allow_retest: Annotated[bool, typer.Option(help="Recorded in the sealed-test log")] = False,
    note: Annotated[str, typer.Option()] = "",
    labels_set: Annotated[
        str | None, typer.Option("--labels", help="Default: the label set the probe was fitted on")
    ] = None,
    limit: Annotated[
        int | None, typer.Option(help="Smoke tests only; must match extraction")
    ] = None,
    keep_layers: Annotated[int | None, typer.Option(help=_KEEP_LAYERS_HELP)] = None,
    features_precision: Annotated[
        str | None,
        typer.Option(
            help="Score features of THIS precision with a probe trained at another (quantisation "
            "ablation, secondary); needs --allow-retest and is recorded in the log"
        ),
    ] = None,
) -> None:
    """Evaluate a frozen probe on a sealed test set (every evaluation is logged)."""
    import numpy as np

    from daimonion.evaluation.runs import Run
    from daimonion.evaluation.sealed import SealedTestSet
    from daimonion.generation.pipeline import NO_LABEL
    from daimonion.probes.artifact import load_artifact

    artifact = load_artifact(artifact_path)
    fp = artifact.fingerprint
    fitted_on = str(artifact.training.get("labels", "primary"))  # older artifacts: rule labels
    labels_set = labels_set or fitted_on
    if labels_set != fitted_on:
        raise typer.BadParameter(
            f"This probe was fitted on {fitted_on} labels; testing it on {labels_set} labels "
            "would mix label sets"
        )
    ignore: tuple[str, ...] = ()
    if features_precision is not None and features_precision != fp["precision"]:
        if not allow_retest:
            raise typer.BadParameter("--features-precision needs --allow-retest (it is logged)")
        ignore = ("precision",)
    segment, frame = _aligned_for(
        str(fp["model_key"]),
        dataset,
        features_precision or str(fp["precision"]),
        str(fp["mode"]),
        limit,
        labels_set,
        keep_layers,
    )
    mask = (frame["split"].to_numpy() == split) & (frame["label"].to_numpy() != NO_LABEL)
    if subset is not None:
        mask &= frame["subset"].to_numpy() == subset
    rows = np.flatnonzero(mask).astype(np.int64)
    if len(rows) == 0:
        raise typer.BadParameter("No rows match the requested test set")
    sealed = SealedTestSet(dataset, split, subset, frame, rows)
    name = f"test-{fp['mode']}-{fp['model_key']}-{dataset}-{subset or 'all'}"
    run = Run(
        name + _label_suffix(labels_set),
        {
            "command": "probe test",
            "artifact": str(artifact_path),
            "artifact_id": artifact.artifact_id,
            "dataset": dataset,
            "split": split,
            "subset": subset,
            "labels": labels_set,
            "allow_retest": allow_retest,
            "note": note,
            "keep_layers": keep_layers,
            "features_precision": features_precision,
            "segment": str(segment.root),
        },
    )
    metrics, predictions = sealed.evaluate(
        artifact, segment, allow_retest=allow_retest, note=note, ignore=ignore
    )
    run.save_json("metrics", metrics)
    run.save_frame("predictions", predictions)
    console.print_json(data=metrics)
    console.print(f"[green]run[/] {run.path}")


@app.command("compare-lynx")
def compare_lynx(
    predictions: Annotated[Path, typer.Option(help="predictions.parquet from a `probe test` run")],
    dataset: Annotated[str, typer.Option(help="Dataset the predictions belong to")],
    lynx_run: Annotated[str, typer.Option(help="Lynx output folder, e.g. ragtruth-test")],
    delta: Annotated[float, typer.Option(help="Pre-registered non-inferiority margin")] = 0.05,
    n_boot: Annotated[int, typer.Option()] = 5000,
    lynx_precision: Annotated[str, typer.Option()] = "w8",
) -> None:
    """H1: paired non-inferiority comparison of a sealed probe evaluation against Lynx."""
    import pandas as pd

    from daimonion.baselines.lynx import load_judgements
    from daimonion.config import get_paths
    from daimonion.data.prepare import processed_path
    from daimonion.evaluation.compare import compare_to_judge
    from daimonion.evaluation.runs import Run

    preds = pd.read_parquet(predictions)
    examples = pd.read_parquet(processed_path(dataset))[["example_id", "group_key", "label"]]
    frame = preds[["example_id", "p_raw"]].merge(examples, on="example_id", how="left")
    if frame["group_key"].isna().any() or not (frame["label"] == preds["label"]).all():
        raise typer.BadParameter("Predictions do not match the dataset's examples/labels")
    lynx_dir = get_paths().data / "baselines" / f"lynx-8b-{lynx_precision}" / lynx_run
    run = Run(
        f"h1-{dataset}-{lynx_run}",
        {
            "command": "compare-lynx",
            "predictions": str(predictions),
            "dataset": dataset,
            "lynx": str(lynx_dir),
            "delta": delta,
            "n_boot": n_boot,
        },
    )
    result = compare_to_judge(
        frame, frame["p_raw"].to_numpy(), load_judgements(lynx_dir), delta=delta, n_boot=n_boot
    )
    run.save_json("h1_result", result)
    console.print_json(data=result)
    console.print(f"[green]run[/] {run.path}")


@app.command("compare-lynx-family")
def compare_lynx_family(
    dataset: Annotated[str, typer.Option(help="Dataset the predictions belong to")],
    lynx_run: Annotated[str, typer.Option(help="Lynx output folder, e.g. halubench-all")],
    predictions: Annotated[
        list[str],
        typer.Option("--predictions", help="NAME=predictions.parquet of a `probe test` run"),
    ],
    delta: Annotated[float, typer.Option(help="Pre-registered non-inferiority margin")] = 0.05,
    family_alpha: Annotated[float, typer.Option(help="Holm family-wise alpha")] = 0.05,
    n_boot: Annotated[int, typer.Option()] = 5000,
    lynx_precision: Annotated[str, typer.Option()] = "w8",
) -> None:
    """H1 regimes B/C: non-inferiority to Lynx on several test sets, Holm across them."""
    import pandas as pd

    from daimonion.baselines.lynx import load_judgements
    from daimonion.config import get_paths
    from daimonion.data.prepare import processed_path
    from daimonion.evaluation.compare import compare_to_judge, non_inferiority_family
    from daimonion.evaluation.runs import Run

    examples = pd.read_parquet(processed_path(dataset))[["example_id", "group_key", "label"]]
    lynx_dir = get_paths().data / "baselines" / f"lynx-8b-{lynx_precision}" / lynx_run
    judgements = load_judgements(lynx_dir)
    sources: dict[str, str] = {}
    frames: dict[str, pd.DataFrame] = {}
    for spec in predictions:
        name, _, path = spec.partition("=")
        if not name or not path or name in frames:
            raise typer.BadParameter(
                f"--predictions must be NAME=path with a unique NAME: {spec!r}"
            )
        preds = pd.read_parquet(path)
        frame = preds[["example_id", "p_raw"]].merge(examples, on="example_id", how="left")
        if frame["group_key"].isna().any() or not (frame["label"] == preds["label"]).all():
            raise typer.BadParameter(f"{name}: predictions do not match the dataset's examples")
        frames[name], sources[name] = frame, path
    run = Run(
        f"h1-family-{dataset}-{lynx_run}",
        {
            "command": "compare-lynx-family",
            "dataset": dataset,
            "lynx": str(lynx_dir),
            "predictions": sources,
            "delta": delta,
            "family_alpha": family_alpha,
            "n_boot": n_boot,
        },
    )
    results = {
        name: compare_to_judge(
            frame, frame["p_raw"].to_numpy(), judgements, delta=delta, n_boot=n_boot
        )
        for name, frame in frames.items()
    }
    family = non_inferiority_family(results, alpha=family_alpha)
    run.save_json("results", {"family": family, "per_test_set": results})
    console.print_json(data=family)
    console.print(f"[green]run[/] {run.path}")


@app.command("compare-baseline")
def compare_baseline(
    predictions: Annotated[Path, typer.Option(help="predictions.parquet from a `probe test` run")],
    model: Annotated[str, typer.Option()],
    dataset: Annotated[str, typer.Option()],
    precision: Annotated[str, typer.Option()],
    mode: Annotated[str, typer.Option(help="reader | self")] = "self",
    baseline: Annotated[str, typer.Option(help="logprob | length | overlap | ...")] = "logprob",
    stratify: Annotated[
        str | None, typer.Option(help="Also report within each value of this column")
    ] = "answerable",
    alpha: Annotated[
        float, typer.Option(help="One-sided level (H4 pre-registration: 0.025)")
    ] = 0.025,
    n_boot: Annotated[int, typer.Option()] = 5000,
    labels_set: Annotated[str, typer.Option("--labels", help=_LABELS_HELP)] = "primary",
    fit_dataset: Annotated[
        str | None,
        typer.Option(
            help="Fit the baseline on THIS dataset's training pool (frozen transfer, H3c)"
        ),
    ] = None,
    limit: Annotated[
        int | None, typer.Option(help="Smoke tests only; must match extraction")
    ] = None,
) -> None:
    """H4 / H4-early: a sealed probe evaluation versus a baseline fitted on the training pool.

    With ``--fit-dataset`` the baseline is fitted on that dataset's training pool and scored,
    frozen, on this dataset's test rows (H3c).
    """
    import numpy as np
    import pandas as pd

    from daimonion.baselines.trivial import baseline_features
    from daimonion.evaluation.compare import compare_to_baseline
    from daimonion.evaluation.runs import Run
    from daimonion.generation.pipeline import NO_LABEL
    from daimonion.probes.sweep import frozen_baseline_scores, transferred_baseline_scores

    test_config = predictions.parent / "config.json"
    if test_config.exists():  # the `probe test` run that produced the predictions
        tested_on = json.loads(test_config.read_text(encoding="utf-8")).get("labels", "primary")
        if tested_on != labels_set:
            raise typer.BadParameter(
                f"These predictions were scored on {tested_on} labels, not {labels_set}"
            )
    segment, frame = _aligned_for(model, dataset, precision, mode, limit, labels_set)
    preds = pd.read_parquet(predictions)
    position = pd.Series(np.arange(len(frame)), index=frame["example_id"])
    if not set(preds["example_id"]) <= set(position.index):
        raise typer.BadParameter("Predictions contain examples that are not in this segment")
    test_rows = position.loc[preds["example_id"]].to_numpy(dtype=np.int64)
    labels = frame["label"].to_numpy(dtype=np.int64)
    if not np.array_equal(labels[test_rows], preds["label"].to_numpy(dtype=np.int64)):
        raise typer.BadParameter("Prediction labels do not match the dataset's labels")
    features = baseline_features(frame, segment.extras().drop(columns="row"))
    if baseline not in features:
        raise typer.BadParameter(f"--baseline must be one of {sorted(features)}")
    if fit_dataset is None:
        in_pool = frame["split"].isin(["train", "none"]).to_numpy() & (labels != NO_LABEL)
        pool = np.flatnonzero(in_pool).astype(np.int64)
        base_scores = frozen_baseline_scores(
            {baseline: features[baseline]}, labels, pool, test_rows
        )
        scores = base_scores[baseline]
    else:
        if fit_dataset == dataset:
            raise typer.BadParameter("--fit-dataset must differ from --dataset")
        fit_segment, fit_frame = _aligned_for(model, fit_dataset, precision, mode, None, labels_set)
        fit_labels = fit_frame["label"].to_numpy(dtype=np.int64)
        in_pool = fit_frame["split"].isin(["train", "none"]).to_numpy() & (fit_labels != NO_LABEL)
        pool = np.flatnonzero(in_pool).astype(np.int64)
        fit_features = baseline_features(fit_frame, fit_segment.extras().drop(columns="row"))
        if baseline not in fit_features:
            raise typer.BadParameter(f"{fit_dataset} has no {baseline!r} baseline features")
        scores = transferred_baseline_scores(
            fit_features[baseline][pool], fit_labels[pool], features[baseline][test_rows]
        )
    probe_scores = preds["p_raw"].to_numpy(dtype=np.float64)
    y = labels[test_rows]
    groups = frame["group_key"].to_numpy(dtype=object)[test_rows]

    strata: dict[str, np.ndarray] = {"all": np.ones(len(test_rows), dtype=bool)}
    if stratify is not None:
        if stratify not in frame.columns:
            raise typer.BadParameter(f"No column {stratify!r} to stratify by")
        values = frame[stratify].to_numpy()[test_rows]
        for value in sorted(pd.unique(values), key=str):
            strata[f"{stratify}={value}"] = values == value

    run = Run(
        f"versus-{baseline}-{mode}-{model}-{dataset}{_label_suffix(labels_set)}",
        {
            "command": "compare-baseline",
            "predictions": str(predictions),
            "model": model,
            "dataset": dataset,
            "precision": precision,
            "mode": mode,
            "labels": labels_set,
            "baseline": baseline,
            "baseline_fit": (
                "logistic regression fitted on the training pool, scored on test rows"
                if fit_dataset is None
                else f"logistic regression fitted on {fit_dataset}'s training pool, scored "
                f"frozen on {dataset}'s test rows"
            ),
            "fit_dataset": fit_dataset or dataset,
            "n_pool": len(pool),
            "stratify": stratify,
            "alpha_one_sided": alpha,
            "n_boot": n_boot,
        },
    )
    result: dict[str, object] = {}
    for name, mask in strata.items():
        if len(np.unique(y[mask])) < 2:
            result[name] = {"n": int(mask.sum()), "skipped": "only one label value"}
            continue
        result[name] = compare_to_baseline(
            y[mask], groups[mask], probe_scores[mask], scores[mask], alpha=alpha, n_boot=n_boot
        )
    run.save_json("comparison", {"baseline": baseline, "strata": result})
    run.save_frame(
        "baseline_predictions",
        pd.DataFrame({"example_id": preds["example_id"], "label": y, "baseline_score": scores}),
    )
    console.print_json(data=result)
    console.print(f"[green]run[/] {run.path}")


@app.command("compare-detectors")
def compare_detectors_cmd(
    dataset: Annotated[str, typer.Option(help="Dataset the items belong to, e.g. a derived one")],
    detectors: Annotated[
        list[str],
        typer.Option(
            "--detector",
            help="NAME=predictions.parquet of a `probe test` run, or the "
            "baseline_predictions.parquet of a `compare-baseline` run",
        ),
    ],
    primary: Annotated[
        list[str], typer.Option("--primary", help="Primary contrast A:B (repeatable)")
    ],
    versus_chance: Annotated[
        list[str] | None,
        typer.Option(help="Detector tested against AUROC 0.5: a separate Holm family (H3c)"),
    ] = None,
    split: Annotated[str, typer.Option(help="Test split: test, or none for HaluEval")] = "test",
    name: Annotated[str, typer.Option(help="Run-name prefix, e.g. h5 or h3c")] = "h5",
    lynx_run: Annotated[
        str | None, typer.Option(help="Lynx output folder, e.g. <dataset>-test")
    ] = None,
    lynx_name: Annotated[str, typer.Option()] = "J_lynx",
    lynx_precision: Annotated[str, typer.Option()] = "w8",
    stratify: Annotated[str | None, typer.Option()] = "answerable",
    primary_stratum: Annotated[str, typer.Option()] = "answerable=True",
    family_alpha: Annotated[float, typer.Option(help="Holm family-wise alpha")] = 0.05,
    n_boot: Annotated[int, typer.Option()] = 5000,
) -> None:
    """H5 / H3c: detectors compared on identical test items, Holm across the primary contrasts."""
    import pandas as pd

    from daimonion.baselines.lynx import load_judgements
    from daimonion.config import get_paths
    from daimonion.data.prepare import processed_path
    from daimonion.evaluation.compare import compare_detectors, lynx_scores
    from daimonion.evaluation.runs import Run
    from daimonion.generation.pipeline import NO_LABEL

    examples = pd.read_parquet(processed_path(dataset))
    test = examples[(examples["split"] == split) & (examples["label"] != NO_LABEL)]
    test = test.reset_index(drop=True)
    labels = test.set_index("example_id")["label"]
    scores: dict[str, pd.Series] = {}
    sources: dict[str, str] = {}
    for spec in detectors:
        detector, _, path = spec.partition("=")
        if not detector or not path or detector in scores:
            raise typer.BadParameter(f"--detector must be NAME=path with a unique NAME: {spec!r}")
        preds = pd.read_parquet(path).set_index("example_id")
        column = "p_raw" if "p_raw" in preds else "baseline_score"
        if column not in preds:
            raise typer.BadParameter(f"{path} has neither p_raw nor baseline_score")
        missing = set(labels.index) - set(preds.index)
        if missing:
            raise typer.BadParameter(f"{detector} did not score {len(missing)} test items")
        if not (preds.loc[labels.index, "label"] == labels).all():
            raise typer.BadParameter(f"{detector}'s labels do not match the dataset's labels")
        scores[detector] = preds[column].astype(float)
        sources[detector] = path
    lynx_excluded: list[str] = []
    if lynx_run is not None:
        lynx_dir = get_paths().data / "baselines" / f"lynx-8b-{lynx_precision}" / lynx_run
        scores[lynx_name], lynx_excluded = lynx_scores(load_judgements(lynx_dir))
        sources[lynx_name] = str(lynx_dir)
    contrasts = [tuple(c.split(":", 1)) for c in primary]
    if any(len(c) != 2 for c in contrasts):
        raise typer.BadParameter("--primary must be A:B")

    run = Run(
        f"{name}-{dataset}",
        {
            "command": "compare-detectors",
            "dataset": dataset,
            "split": split,
            "detectors": sources,
            "versus_chance": list(versus_chance or ()),
            "primary": primary,
            "primary_stratum": primary_stratum,
            "family_alpha": family_alpha,
            "n_boot": n_boot,
            "n_test": len(test),
            "lynx_unparseable_excluded": len(lynx_excluded),
        },
    )
    result = compare_detectors(
        test,
        scores,
        [(a, b) for a, b in contrasts],
        primary_stratum,
        stratify=stratify,
        family_alpha=family_alpha,
        n_boot=n_boot,
        versus_chance=tuple(versus_chance or ()),
    )
    result["lynx_unparseable_excluded"] = lynx_excluded
    run.save_json("comparison", result)
    aligned = test[["example_id", "label"]].copy()
    for detector, series in scores.items():
        aligned[detector] = aligned["example_id"].map(series)
    run.save_frame("scores", aligned)
    shown = {"primary": result["primary"], "n_items": result["n_items"]}
    if versus_chance:
        shown["versus_chance"] = result["versus_chance"]
    console.print_json(data=shown)
    console.print(f"[green]run[/] {run.path}")


@app.command("compare-probes")
def compare_probes(
    a: Annotated[Path, typer.Option("--a", help="predictions.parquet of a `probe test` run")],
    b: Annotated[Path, typer.Option("--b", help="predictions.parquet of another, same items")],
    dataset: Annotated[str, typer.Option(help="Dataset the predictions belong to")],
    margin: Annotated[float, typer.Option(help="Pre-registered equivalence margin")] = 0.05,
    alpha: Annotated[float, typer.Option(help="Level of each one-sided test")] = 0.05,
    n_boot: Annotated[int, typer.Option()] = 5000,
    name: Annotated[str, typer.Option(help="Run-name prefix")] = "equivalence",
) -> None:
    """Quantisation ablation: are two probes' AUROCs on identical items equivalent (TOST)?"""
    import numpy as np
    import pandas as pd

    from daimonion.data.prepare import processed_path
    from daimonion.evaluation.compare import equivalence
    from daimonion.evaluation.runs import Run

    first = pd.read_parquet(a).set_index("example_id")
    second = pd.read_parquet(b).set_index("example_id")
    if set(first.index) != set(second.index):
        raise typer.BadParameter("The two prediction files score different items")
    second = second.loc[first.index]
    if not (first["label"] == second["label"]).all():
        raise typer.BadParameter("The two prediction files disagree on labels")
    groups = pd.read_parquet(processed_path(dataset)).set_index("example_id")["group_key"]
    if not set(first.index) <= set(groups.index):
        raise typer.BadParameter(f"Predictions contain items that are not in {dataset}")
    run = Run(
        f"{name}-{dataset}",
        {
            "command": "compare-probes",
            "a": str(a),
            "b": str(b),
            "dataset": dataset,
            "margin": margin,
            "alpha_each_one_sided": alpha,
            "n_boot": n_boot,
        },
    )
    result = equivalence(
        first["label"].to_numpy(dtype=np.int64),
        groups.loc[first.index].to_numpy(dtype=object),
        first["p_raw"].to_numpy(dtype=np.float64),
        second["p_raw"].to_numpy(dtype=np.float64),
        margin=margin,
        alpha=alpha,
        n_boot=n_boot,
    )
    run.save_json("equivalence", result)
    console.print_json(data=result)
    console.print(f"[green]run[/] {run.path}")


@probe_app.command("feature-agreement")
def probe_feature_agreement(
    model: Annotated[str, typer.Option()],
    dataset: Annotated[str, typer.Option()],
    position: Annotated[str, typer.Option()],
    layer: Annotated[str, typer.Option(help="e.g. L19")],
    precision_a: Annotated[str, typer.Option()],
    precision_b: Annotated[str, typer.Option()],
    keep_layers_a: Annotated[int | None, typer.Option()] = None,
    keep_layers_b: Annotated[int | None, typer.Option()] = None,
    split: Annotated[str, typer.Option()] = "test",
    subset: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Per-item cosine similarity between the same features extracted under two conditions."""
    import numpy as np
    import pandas as pd

    from daimonion.evaluation.runs import Run

    seg_a, frame_a = _aligned_for(
        model, dataset, precision_a, "reader", None, "primary", keep_layers_a
    )
    seg_b, frame_b = _aligned_for(
        model, dataset, precision_b, "reader", None, "primary", keep_layers_b
    )
    mask = frame_a["split"].to_numpy() == split
    if subset is not None:
        mask &= frame_a["subset"].to_numpy() == subset
    ids = frame_a["example_id"][mask]
    row_b = pd.Series(np.arange(len(frame_b)), index=frame_b["example_id"])
    if not set(ids) <= set(row_b.index):
        raise typer.BadParameter("The second segment lacks some of the first's items")
    x = np.asarray(seg_a.load(position, layer), dtype=np.float32)[np.flatnonzero(mask)]
    y = np.asarray(seg_b.load(position, layer), dtype=np.float32)[row_b.loc[ids].to_numpy()]
    cosine = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    summary = {
        "n": len(cosine),
        "min": float(cosine.min()),
        "p01": float(np.quantile(cosine, 0.01)),
        "median": float(np.median(cosine)),
        "mean": float(cosine.mean()),
    }
    run = Run(
        f"feature-agreement-{model}-{dataset}-{position}-{layer}",
        {
            "command": "probe feature-agreement",
            "a": str(seg_a.root),
            "b": str(seg_b.root),
            "position": position,
            "layer": layer,
            "split": split,
            "subset": subset,
        },
    )
    run.save_json("summary", summary)
    run.save_frame("cosine", pd.DataFrame({"example_id": ids.to_numpy(), "cosine": cosine}))
    console.print_json(data=summary)
    console.print(f"[green]run[/] {run.path}")


bench_app = typer.Typer(no_args_is_help=True, help="H2: the cost benchmark.")
app.add_typer(bench_app, name="bench")

_H1_PROBE = "artifacts/probes/llama-3.1-8b-w8/reader-ragtruth/5e660dc32f47b7e0"
_H4_PROBE = "artifacts/probes/llama-3.1-8b-w8/self-squad_v2/1ed0d3095ae408c0"


def _checked_probe(path: Path, model: str, template: str) -> ProbeArtifact:
    from daimonion.probes.artifact import load_artifact

    artifact = load_artifact(path)
    fp = artifact.fingerprint
    expected = {"model_key": model, "precision": "w8", "template_id": template}
    if any(fp.get(k) != v for k, v in expected.items()):
        raise typer.BadParameter(f"{path} is not a w8 {model} probe on {template}: {fp}")
    return artifact


@bench_app.command("run")
def bench_run(
    pair: Annotated[str, typer.Option(help="exogenous | endogenous | both")] = "both",
    n_items: Annotated[int, typer.Option()] = 300,
    n_warmup: Annotated[int, typer.Option()] = 20,
    repeats: Annotated[int, typer.Option()] = 5,
    idle_seconds: Annotated[float, typer.Option()] = 30.0,
    seed: Annotated[int, typer.Option()] = 0,
    exogenous_probe: Annotated[Path, typer.Option(help="The H1 probe")] = Path(_H1_PROBE),
    endogenous_probe: Annotated[Path, typer.Option(help="The H4 probe")] = Path(_H4_PROBE),
    batch_sizes: Annotated[str, typer.Option(help="Comma-separated")] = "1,4,8,16,32",
    order: Annotated[str, typer.Option(help="Block order of arms A and B")] = "ABBAABBAAB",
    resume: Annotated[
        Path | None,
        typer.Option(help="Continue an interrupted `bench run` folder, skipping finished blocks"),
    ] = None,
) -> None:
    """Measure latency, throughput, energy and memory per arm (pre-registered: h2_cost.yaml).

    Each finished arm block is saved at once, so an interrupted run can be continued with
    ``--resume <run folder>`` and the same settings; finished blocks are not measured again.
    """
    import pandas as pd

    from daimonion.data.prepare import processed_path
    from daimonion.evaluation.benchmark import (
        EndogenousArm,
        ExogenousArm,
        LynxArm,
        NvmlMeter,
        select_ragtruth_items,
        select_squad_items,
    )
    from daimonion.evaluation.benchmark_run import (
        ArmSpec,
        finished_blocks,
        run_pair,
        save_block,
    )
    from daimonion.evaluation.runs import Run

    if pair not in ("exogenous", "endogenous", "both"):
        raise typer.BadParameter("--pair must be exogenous, endogenous or both")
    pairs = ["exogenous", "endogenous"] if pair == "both" else [pair]
    sizes = tuple(int(b) for b in batch_sizes.split(","))
    block_order = tuple(order)
    probe_e = _checked_probe(exogenous_probe, "llama-3.1-8b", "reader-evaluative-v1")
    probe_n = _checked_probe(endogenous_probe, "llama-3.1-8b", "self-answer-v1")

    selections = {}
    if "exogenous" in pairs:
        selections["exogenous"] = select_ragtruth_items(
            pd.read_parquet(processed_path("ragtruth")), n_items, n_warmup, seed
        )
    if "endogenous" in pairs:
        selections["endogenous"] = select_squad_items(
            pd.read_parquet(processed_path("squad_v2-answers-llama-3.1-8b")),
            n_items,
            n_warmup,
            seed,
        )
    config = {
        "command": "bench run",
            "preregistration": "configs/preregistration/h2_cost.yaml",
            "pairs": pairs,
            "n_items": n_items,
            "n_warmup": n_warmup,
            "repeats": repeats,
            "idle_seconds": idle_seconds,
            "seed": seed,
            "batch_sizes": list(sizes),
            "order": order,
            "exogenous_probe": probe_e.artifact_id,
            "endogenous_probe": probe_n.artifact_id,
            "items": {
                p: {"measured": list(m["example_id"]), "warmup": list(w["example_id"])}
                for p, (m, w) in selections.items()
            },
    }  # fmt: skip
    if resume is None:
        out_dir = Run(f"bench-{pair}", config).path
        done: frozenset[tuple[str, str, int]] = frozenset()
    else:
        saved = json.loads((resume / "config.json").read_text(encoding="utf-8"))
        changed = sorted(k for k in config if saved.get(k) != json.loads(json.dumps(config[k])))
        if changed:
            raise typer.BadParameter(f"--resume settings differ from the original run: {changed}")
        out_dir, done = resume, finished_blocks(resume)
        log_path = resume / "resumed.json"
        history = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
        history.append({"finished_blocks_before": sorted(map(list, done))})
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        console.print(f"resuming {resume}: {len(done)} arm blocks already finished")
    lynx = ArmSpec("J", "lynx-8b", ("judge",), False, lambda loaded, _v: LynxArm(loaded))
    specs = {
        "exogenous": ArmSpec(
            "E",
            "llama-3.1-8b",
            ("full", "truncated"),
            False,
            lambda loaded, v: ExogenousArm(loaded, probe_e, truncate=v == "truncated"),
        ),
        "endogenous": ArmSpec(
            "N",
            "llama-3.1-8b",
            ("plain", "probed"),
            True,
            lambda loaded, v: EndogenousArm(loaded, probe_n, probed=v == "probed"),
        ),
    }
    meter = NvmlMeter()
    for p in pairs:
        measured, warmup = selections[p]
        run_pair(
            p,
            specs[p],
            lynx,
            measured,
            warmup,
            meter,
            lambda key: _load_model(key, None),
            lambda block: save_block(out_dir, block),
            repeats=repeats,
            batch_sizes=sizes,
            idle_seconds=idle_seconds,
            order=block_order,
            done=done,
        )
    console.print(f"[green]run[/] {out_dir}")


@bench_app.command("analyse")
def bench_analyse(
    runs: Annotated[list[Path], typer.Option("--run", help="A `bench run` folder (repeatable)")],
    n_boot: Annotated[int, typer.Option()] = 5000,
) -> None:
    """The pre-registered H2 decision and estimates from one or more `bench run` folders."""
    import pandas as pd

    from daimonion.evaluation.benchmark_run import analyse_pair, load_parts, throughput_table
    from daimonion.evaluation.runs import Run

    items = pd.concat([load_parts(r, "items") for r in runs], ignore_index=True)
    blocks = pd.concat([load_parts(r, "blocks") for r in runs], ignore_index=True)
    if items.empty:
        raise typer.BadParameter("No finished blocks found in the given runs")
    run = Run("bench-analysis", {"command": "bench analyse", "runs": [str(r) for r in runs]})
    pairs = {p: analyse_pair(items, blocks, p, n_boot=n_boot) for p in sorted(set(items["pair"]))}
    result: dict[str, object] = dict(pairs)
    if len(pairs) == 2:  # H2 as a whole: supported if both tests are
        result["h2_supported"] = all(v["primary"]["cheaper"] for v in pairs.values())
    run.save_json("analysis", result)
    run.save_frame("throughput", throughput_table(blocks))
    console.print_json(data=result)
    console.print(f"[green]run[/] {run.path}")


def _h2_lengths(h2_run: Path) -> dict[str, dict[str, dict[str, int]]]:
    """Per pair and arm, each item's generated-token count in H2 (identical across repeats)."""
    from daimonion.evaluation.benchmark_run import load_parts

    items = load_parts(h2_run, "items")
    out: dict[str, dict[str, dict[str, int]]] = {}
    for (pair, arm, variant), part in items.groupby(["pair", "arm", "variant"]):
        if (arm, variant) in (("J", "judge"), ("N", "plain")):
            counts = part.groupby("example_id")["n_generated"].median()
            out.setdefault(str(pair), {})[str(arm)] = {str(k): int(v) for k, v in counts.items()}
    return out


@bench_app.command("parity")
def bench_parity(
    h2_run: Annotated[Path, typer.Option(help="The H2 `bench run` folder")],
    pair: Annotated[str, typer.Option(help="exogenous | endogenous | both")] = "both",
    n_items: Annotated[int, typer.Option()] = 60,
    n_warmup: Annotated[int, typer.Option()] = 10,
    repeats: Annotated[int, typer.Option()] = 3,
    idle_seconds: Annotated[float, typer.Option()] = 30.0,
    seed: Annotated[int, typer.Option()] = 0,
    exogenous_probe: Annotated[Path, typer.Option(help="The H1 probe")] = Path(_H1_PROBE),
    endogenous_probe: Annotated[Path, typer.Option(help="The H4 probe")] = Path(_H4_PROBE),
    resume: Annotated[Path | None, typer.Option(help="Continue an interrupted parity run")] = None,
) -> None:
    """H2-parity: bf16 and w8 costs on shortened models (pre-registered: h2p_cost_parity.yaml)."""
    import numpy as np
    import pandas as pd

    from daimonion.data.prepare import processed_path
    from daimonion.evaluation.benchmark import NvmlMeter
    from daimonion.evaluation.cost_parity import load_shortened, run_parity
    from daimonion.evaluation.runs import Run
    from daimonion.models.registry import get_model

    pairs = ["exogenous", "endogenous"] if pair == "both" else [pair]
    h2_config = json.loads((h2_run / "config.json").read_text(encoding="utf-8"))
    lengths = _h2_lengths(h2_run)
    rng = np.random.default_rng(seed)
    selections: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for p in pairs:
        source = "ragtruth" if p == "exogenous" else "squad_v2-answers-llama-3.1-8b"
        frame = pd.read_parquet(processed_path(source)).set_index("example_id", drop=False)
        measured = frame.loc[h2_config["items"][p]["measured"]]
        warmup = frame.loc[h2_config["items"][p]["warmup"][:n_warmup]]
        if p == "exogenous":
            length = (
                measured["context"].str.len()
                + measured["question"].fillna("").str.len()
                + measured["answer"].str.len()
            )
            strata = pd.qcut(length.rank(method="first"), 3, labels=False).to_numpy()
        else:
            strata = measured["answerable"].to_numpy().astype(int)
        values = sorted(set(strata))
        chosen: list[int] = []
        for value in values:
            rows = np.flatnonzero(strata == value)
            chosen += rng.choice(rows, size=n_items // len(values), replace=False).tolist()
        selections[p] = (measured.iloc[sorted(chosen)].reset_index(drop=True),
                         warmup.reset_index(drop=True))  # fmt: skip
    config = {
        "command": "bench parity",
        "preregistration": "configs/preregistration/h2p_cost_parity.yaml",
        "h2_run": str(h2_run),
        "pairs": pairs,
        "n_items": n_items,
        "n_warmup": n_warmup,
        "repeats": repeats,
        "idle_seconds": idle_seconds,
        "seed": seed,
        "items": {p: list(m["example_id"]) for p, (m, _) in selections.items()},
    }
    if resume is None:
        out_dir = Run(f"bench-parity-{pair}", config).path
    else:
        saved = json.loads((resume / "config.json").read_text(encoding="utf-8"))
        changed = sorted(k for k in config if saved.get(k) != json.loads(json.dumps(config[k])))
        if changed:
            raise typer.BadParameter(f"--resume settings differ from the original run: {changed}")
        out_dir = resume
    probes = {
        "exogenous": _checked_probe(exogenous_probe, "llama-3.1-8b", "reader-evaluative-v1"),
        "endogenous": _checked_probe(endogenous_probe, "llama-3.1-8b", "self-answer-v1"),
    }
    meter = NvmlMeter()
    for p in pairs:
        measured, warmup = selections[p]
        run_parity(
            p,
            measured,
            warmup,
            lengths[p],
            probes[p],
            meter,
            lambda key, precision, depth: load_shortened(get_model(key), precision, depth),
            out_dir,
            repeats=repeats,
            idle_seconds=idle_seconds,
        )
    console.print(f"[green]run[/] {out_dir}")


@bench_app.command("parity-analyse")
def bench_parity_analyse(
    run_dir: Annotated[Path, typer.Option("--run", help="The `bench parity` folder")],
    h2_run: Annotated[Path, typer.Option(help="The H2 `bench run` folder")],
    n_boot: Annotated[int, typer.Option()] = 5000,
) -> None:
    """The pre-registered H2-parity validation, bf16 ratios and decision."""
    from daimonion.evaluation.benchmark_run import load_parts
    from daimonion.evaluation.cost_parity import analyse_parity
    from daimonion.evaluation.runs import Run

    items = load_parts(run_dir, "items")
    blocks = load_parts(run_dir, "blocks")
    if items.empty:
        raise typer.BadParameter("No finished blocks found")
    lynx_lengths = {p: arms["J"] for p, arms in _h2_lengths(h2_run).items()}
    result = analyse_parity(items, blocks, load_parts(h2_run, "items"), lynx_lengths, n_boot)
    run = Run("bench-parity-analysis", {"command": "bench parity-analyse", "run": str(run_dir),
                                        "h2_run": str(h2_run)})  # fmt: skip
    run.save_json("analysis", result)
    console.print_json(data=result)
    console.print(f"[green]run[/] {run.path}")


if __name__ == "__main__":
    app()
