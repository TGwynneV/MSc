from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from daimonion.data.adapters import ragtruth
from daimonion.data.registry import DatasetSpec

pytestmark = pytest.mark.unit

REVISION = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"


def spec(**options: Any) -> DatasetSpec:
    return DatasetSpec.model_validate(
        {
            "key": "ragtruth",
            "name": "RAGTruth",
            "licence": "test",
            "commercial_use": False,
            "source": {
                "kind": "github",
                "repo": "ParticleMedia/RAGTruth",
                "revision": REVISION,
                "files": [
                    {"path": "dataset/response.jsonl"},
                    {"path": "dataset/source_info.jsonl"},
                ],
            },
            "options": options,
        }
    )


def label(start: int, end: int, text: str, **flags: bool) -> dict[str, Any]:
    return {
        "start": start,
        "end": end,
        "text": text,
        "label_type": "Evident Baseless Info",
        "meta": "",
        "implicit_true": flags.get("implicit_true", False),
        "due_to_null": flags.get("due_to_null", False),
    }


def response(
    rid: str, source_id: str, text: str, labels: list[dict[str, Any]], **kw: Any
) -> dict[str, Any]:
    return {
        "id": rid,
        "source_id": source_id,
        "model": kw.get("model", "gpt-4-0613"),
        "temperature": 0.7,
        "labels": labels,
        "split": kw.get("split", "train"),
        "quality": kw.get("quality", "good"),
        "response": text,
    }


def write_files(tmp_path: Path, responses: list[dict[str, Any]]) -> dict[str, Path]:
    sources = [
        {
            "source_id": sid,
            "task_type": "QA",
            "source": "MARCO",
            "source_info": {"question": f"Question {sid}?", "passages": f"passage 1: text {sid}"},
            "prompt": f"Answer:\nQuestion {sid}?\nBased on:\npassage 1: text {sid}\noutput:",
        }
        for sid in sorted({r["source_id"] for r in responses})
    ]
    resp_path = tmp_path / "response.jsonl"
    src_path = tmp_path / "source_info.jsonl"
    resp_path.write_text("\n".join(json.dumps(r) for r in responses), encoding="utf-8")
    src_path.write_text("\n".join(json.dumps(s) for s in sources), encoding="utf-8")
    return {"dataset/response.jsonl": resp_path, "dataset/source_info.jsonl": src_path}


TEXT = "Paris is the capital. It has 90 million residents."


def test_exact_span_gives_positive_label(tmp_path: Path) -> None:
    files = write_files(tmp_path, [response("1", "s1", TEXT, [label(29, 39, "90 million")])])
    examples, report = ragtruth.build(spec(), files)
    (ex,) = examples
    assert ex.label == 1
    assert ex.context.startswith("Answer:\nQuestion s1?")
    assert ex.meta["judge_question"] == "Question s1?"
    assert ex.meta["judge_document"] == "passage 1: text s1"
    assert ex.answer[ex.spans[0].start : ex.spans[0].end] == "90 million"
    assert ex.group_key == "ragtruth:s1"
    assert report["span_stats"]["span_exact"] == 1


def test_no_labels_gives_negative_label(tmp_path: Path) -> None:
    files = write_files(tmp_path, [response("1", "s1", TEXT, [])])
    (ex,), _ = ragtruth.build(spec(), files)
    assert ex.label == 0
    assert ex.spans == ()


def test_misaligned_span_is_repaired_when_text_is_unique(tmp_path: Path) -> None:
    files = write_files(tmp_path, [response("1", "s1", TEXT, [label(27, 37, "90 million")])])
    (ex,), report = ragtruth.build(spec(), files)
    assert ex.answer[ex.spans[0].start : ex.spans[0].end] == "90 million"
    assert report["span_stats"]["span_repaired"] == 1


def test_unresolvable_span_is_dropped_but_label_kept(tmp_path: Path) -> None:
    files = write_files(tmp_path, [response("1", "s1", TEXT, [label(0, 5, "London")])])
    (ex,), report = ragtruth.build(spec(), files)
    assert ex.label == 1
    assert ex.spans == ()
    assert report["span_stats"]["span_dropped"] == 1


def test_implicit_true_spans_can_be_excluded(tmp_path: Path) -> None:
    files = write_files(
        tmp_path, [response("1", "s1", TEXT, [label(0, 5, "Paris", implicit_true=True)])]
    )
    (strict,), _ = ragtruth.build(spec(), files)
    (lenient,), _ = ragtruth.build(spec(count_implicit_true=False), files)
    assert strict.label == 1
    assert lenient.label == 0


def test_quality_exclusion_is_reported(tmp_path: Path) -> None:
    rows = [response("1", "s1", TEXT, []), response("2", "s1", TEXT, [], quality="truncated")]
    examples, report = ragtruth.build(
        spec(exclude_quality=["truncated"]), write_files(tmp_path, rows)
    )
    assert [e.example_id for e in examples] == ["ragtruth:1"]
    assert report["span_stats"]["excluded_quality:truncated"] == 1


def test_sources_straddling_official_split_are_flagged(tmp_path: Path) -> None:
    rows = [
        response("1", "s1", TEXT, [], split="train"),
        response("2", "s1", TEXT, [], split="test"),
    ]
    _, report = ragtruth.build(spec(), write_files(tmp_path, rows))
    assert report["sources_straddling_official_split"] == 1
    assert "warning" in report


def test_judge_fields_for_summary_and_data2txt() -> None:
    summary = {
        "source_id": "a",
        "task_type": "Summary",
        "source_info": "The article text.",
        "prompt": "Summarize the following news within 50 words:\nThe article text.\n\noutput:",
    }
    assert ragtruth.judge_fields(summary) == (
        "Summarize the following news within 50 words:",
        "The article text.",
    )
    data = {
        "source_id": "b",
        "task_type": "Data2txt",
        "source_info": {"name": "Cafe"},
        "prompt": "Instruction:\nWrite an overview.\nStructured data:\n{'name': 'Cafe'}\nOverview:",
    }
    question, document = ragtruth.judge_fields(data)
    assert question == "Instruction:\nWrite an overview.\nStructured data:"
    assert document == "{'name': 'Cafe'}"
    with pytest.raises(ValueError, match="article not in prompt"):
        ragtruth.judge_fields({**summary, "source_info": "missing"})


def test_unknown_source_raises(tmp_path: Path) -> None:
    files = write_files(tmp_path, [response("1", "s1", TEXT, [])])
    files["dataset/response.jsonl"].write_text(
        json.dumps(response("2", "missing", TEXT, [])), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unknown source"):
        ragtruth.build(spec(), files)
