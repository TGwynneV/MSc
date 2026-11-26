"""H3c tooling: frozen cross-dataset baseline, split-none detector comparison with a chance family,
hand-check quotas, passage grouping and the passage-overlap check."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from daimonion.cli import app
from daimonion.config import get_paths
from daimonion.data.adapters.halueval import build_questions
from daimonion.data.overlap import overlapping, sentences
from daimonion.data.prepare import processed_path
from daimonion.features.store import SegmentSpec, SegmentWriter
from daimonion.generation.pipeline import handcheck_allocation, labelled_path

pytestmark = pytest.mark.unit

N_SOURCE, N_TARGET = 300, 200


def write_self_dataset(name: str, split: str, n: int, seed: int) -> pd.DataFrame:
    """Labelled self-mode answers and a segment (model 'tiny', w8) whose extras carry a signal."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "example_id": [f"{name}:{i}" for i in range(n)],
            "split": split,
            "label": labels,
            "answerable": True,
            "group_key": [f"{name}:g{i // 2}" for i in range(n)],
            "input_key": [f"{name}:in{i}" for i in range(n)],
            "dedup_key": [f"{name}:d{i}" for i in range(n)],
            "context": "The value is seven.",
            "answer": "seven",
        }
    )
    path = labelled_path("tiny", "w8", name)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    manifest = {"model_key": "tiny", "segment_id": f"{name}-self-w8"}
    manifest |= {"template_id": "self-answer-v1", "mode": "self", "fingerprint": "fp"}
    spec = SegmentSpec(positions=("pre_answer",), layers=(0,), hidden_size=4, manifest=manifest)
    keys = pd.DataFrame({"row": np.arange(n), "example_id": frame.example_id})
    writer = SegmentWriter(
        get_paths().features / "fp" / f"{name}-self-w8",
        spec,
        keys.assign(feature_key=frame.example_id),
    )
    weak = labels + rng.normal(0, 1.0, n)
    extras = pd.DataFrame(
        {"lp_mean": -weak, "lp_min": -weak, "entropy_mean": weak, "entropy_max": weak}
    )
    writer.write(np.arange(n), {"pre_answer": rng.normal(size=(1, n, 4))}, extras)
    writer.finalise()
    return frame


def write_predictions(frame: pd.DataFrame, path: Path, noise: float, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    score = frame["label"].to_numpy() + rng.normal(0, noise, len(frame))
    pd.DataFrame(
        {"example_id": frame.example_id, "label": frame.label, "p_raw": 1 / (1 + np.exp(-score))}
    ).to_parquet(path, index=False)
    return path


def invoke(args: list[str]) -> object:
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    return result


@pytest.fixture
def two_datasets(isolated_paths: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = write_self_dataset("src", "train", N_SOURCE, 0)
    target = write_self_dataset("tgt", "none", N_TARGET, 1)
    return source, target


def test_baseline_fitted_on_one_dataset_and_scored_frozen_on_another(
    two_datasets: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    _, target = two_datasets
    preds = write_predictions(target, tmp_path / "predictions.parquet", 0.3, 2)
    args = ["compare-baseline", "--predictions", str(preds), "--model", "tiny", "--dataset", "tgt"]
    args += ["--precision", "w8", "--fit-dataset", "src", "--n-boot", "200"]
    invoke(args)
    (run,) = get_paths().runs.glob("*-versus-logprob-self-tiny-tgt")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert config["fit_dataset"] == "src"
    assert config["n_pool"] == N_SOURCE  # fitted only on the source dataset's pool
    scored = pd.read_parquet(run / "baseline_predictions.parquet")
    assert len(scored) == N_TARGET
    from daimonion.evaluation.metrics import auroc

    assert auroc(scored["label"], scored["baseline_score"]) > 0.6  # the signal transfers

    # Without --fit-dataset, a split-none dataset has no separate pool: refused, not leaked.
    args_same = [a for a in args if a not in ("--fit-dataset", "src")]
    result = CliRunner().invoke(app, args_same)
    assert result.exit_code != 0
    assert "overlap" in str(result.exception)
    bad = CliRunner().invoke(app, [*args[:-4], "--fit-dataset", "tgt"])
    assert bad.exit_code != 0


def test_split_none_comparison_with_a_chance_family_and_a_baseline_detector(
    isolated_paths: Path, tmp_path: Path
) -> None:
    rng = np.random.default_rng(0)
    n = 300
    labels = rng.integers(0, 2, n)
    derived = pd.DataFrame(
        {
            "example_id": [f"h:{i}" for i in range(n)],
            "split": "none",
            "label": labels,
            "answerable": True,
            "group_key": [f"p{i // 3}" for i in range(n)],
        }
    )
    path = processed_path("h-answers")
    path.parent.mkdir(parents=True, exist_ok=True)
    derived.to_parquet(path, index=False)
    strong = write_predictions(derived, tmp_path / "strong.parquet", 0.5, 1)
    useless = tmp_path / "useless.parquet"
    pd.DataFrame(
        {"example_id": derived.example_id, "label": labels, "p_raw": rng.random(n)}
    ).to_parquet(useless, index=False)
    baseline = tmp_path / "baseline_predictions.parquet"
    pd.DataFrame(
        {
            "example_id": derived.example_id,
            "label": labels,
            "baseline_score": labels + rng.normal(0, 2.0, n),
        }
    ).to_parquet(baseline, index=False)

    args = ["compare-detectors", "--dataset", "h-answers", "--split", "none", "--name", "h3c"]
    args += ["--detector", f"S_self={strong}", "--detector", f"S_early={useless}"]
    args += ["--detector", f"B_conf={baseline}"]
    args += ["--versus-chance", "S_self", "--versus-chance", "S_early"]
    args += ["--primary", "S_self:B_conf", "--primary-stratum", "all", "--n-boot", "300"]
    invoke(args)
    (run,) = get_paths().runs.glob("*-h3c-h-answers")
    result = json.loads((run / "comparison.json").read_text(encoding="utf-8"))
    assert result["n_items"] == n
    chance = {t["detector"]: t for t in result["versus_chance"]["tests"]}
    assert chance["S_self"]["decision"] == "above chance"
    assert chance["S_early"]["decision"] == "not shown above chance"
    assert chance["S_self"]["p_holm"] >= chance["S_self"]["p_one_sided"]
    (primary,) = result["primary"]["tests"]
    assert primary["decision"] == "S_self better"
    assert json.loads((run / "config.json").read_text(encoding="utf-8"))["split"] == "none"


def test_handcheck_quotas_refill_the_labelled_outcomes_in_turn() -> None:
    quotas = {"correct": 40, "hallucinated": 40, "abstained": 10, "borderline": 10}
    plenty = {"correct": 500, "hallucinated": 500, "abstained": 50, "borderline": 50}
    assert handcheck_allocation(plenty, quotas) == quotas
    few = {"correct": 500, "hallucinated": 500, "abstained": 3, "borderline": 0, "empty": 4}
    taken = handcheck_allocation(few, quotas)
    assert taken == {"correct": 49, "hallucinated": 48, "abstained": 3}  # 17 short, refilled
    assert sum(taken.values()) == 100
    assert "empty" not in taken  # outcomes without a quota are never sampled


def test_label_command_applies_quotas(isolated_paths: Path) -> None:
    from daimonion.data.schema import Question
    from daimonion.generation.pipeline import label_generations

    questions = [
        Question(
            question_id=f"q:{i}",
            dataset="t",
            split="none",
            context=f"Fact {i}: the value is {i * 7}.",
            question=f"What is the value of fact {i}?",
            gold_answers=(str(i * 7),),
            answerable=True,
            group_key=f"g{i}",
            licence="t",
        )
        for i in range(60)
    ]
    texts = [str(i * 7) if i % 2 else "wrong thing" for i in range(60)]
    generations = pd.DataFrame(
        {
            "question_id": [q.question_id for q in questions],
            "prompt_ids": [[1, 2]] * 60,
            "answer_ids": [[3]] * 60,
            "text": texts,
            "stopped": [True] * 60,
        }
    )
    quotas = {"correct": 10, "hallucinated": 5, "abstained": 2}
    out = label_generations(questions, generations, "m", "w8", "t", handcheck_quotas=quotas)
    sheet = pd.read_csv(out.with_suffix(".handcheck.csv"), encoding="utf-8-sig", dtype=str)
    counts = sheet["outcome"].value_counts().to_dict()
    assert counts == {"correct": 11, "hallucinated": 6}  # no abstentions: 2 refilled in turn


def test_halueval_questions_are_grouped_by_passage(tmp_path: Path) -> None:
    rows = [
        {"knowledge": "Passage A.", "question": "Q1?", "right_answer": "x"},
        {"knowledge": "Passage B.", "question": "Q2?", "right_answer": "y"},
        {"knowledge": "Passage A.", "question": "Q3?", "right_answer": "z"},
    ]
    path = tmp_path / "qa_data.json"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    spec = SimpleNamespace(licence="MIT")
    questions, _ = build_questions(spec, {"data/qa_data.json": path})  # type: ignore[arg-type]
    groups = [q.group_key for q in questions]
    assert groups[0] == groups[2] != groups[1]
    assert [q.question_id for q in questions] == ["halueval-qa:0", "halueval-qa:1", "halueval-qa:2"]


def test_overlap_counts_only_long_verbatim_sentences() -> None:
    reference = ["The river rises in the northern hills and flows south to the sea. Short one."]
    passages = {
        "copied": "Intro. The river rises in the northern  HILLS and flows south to the sea.",
        "paraphrased": "The river starts in the northern hills and runs south to the sea.",
        "short": "Short one.",
    }
    assert set(overlapping(passages, reference, min_words=8)) == {"copied"}
    assert sentences("One two three. Four five six seven eight nine ten eleven.", 8) == {
        "four five six seven eight nine ten eleven."
    }
