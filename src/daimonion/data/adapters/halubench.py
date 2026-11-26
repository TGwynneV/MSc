"""HaluBench adapter (HF PatronusAI/HaluBench, single test split, 14,900 rows).

Each row is a (passage, question, answer) triple with a PASS/FAIL faithfulness label. For the
DROP, CovidQA, PubMedQA and FinanceBench subsets, every FAIL answer is a GPT-4o perturbation of a
PASS answer to the *same* passage and question, so the group key is a hash of passage + question:
a perturbed answer and its original are never split apart.

The ``halueval`` subset is HaluEval QA and the ``RAGTruth`` subset is the RAGTruth test split, so
cross-dataset leakage is possible; ``subset`` records the source so evaluation can exclude overlap.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from daimonion.data.registry import DatasetSpec
from daimonion.data.schema import Example, content_hash

_FILE = "data/test-00000-of-00001.parquet"
NOVEL_SUBSETS = frozenset({"DROP", "covidQA", "pubmedQA", "FinanceBench"})


def build(spec: DatasetSpec, files: dict[str, Path]) -> tuple[list[Example], dict[str, Any]]:
    frame = pd.read_parquet(files[_FILE])
    examples: list[Example] = []
    skipped: Counter[str] = Counter()
    for row in frame.itertuples(index=False):
        label = {"PASS": 0, "FAIL": 1}.get(str(row.label))
        if label is None:
            raise ValueError(f"HaluBench row {row.id}: unexpected label {row.label!r}")
        answer, passage, question = str(row.answer), str(row.passage), str(row.question)
        if not answer.strip() or not passage.strip():
            skipped[str(row.source_ds)] += 1
            continue
        examples.append(
            Example(
                example_id=f"halubench:{row.id}",
                dataset="halubench",
                subset=str(row.source_ds),
                split="test",
                context=passage,
                question=question if question.strip() else None,
                answer=answer,
                label=label,
                group_key="halubench:" + content_hash(passage, question)[:16],
                licence=spec.licence,
                meta={"novel_subset": str(row.source_ds) in NOVEL_SUBSETS},
            )
        )
    report: dict[str, Any] = {
        "n_examples": len(examples),
        "label_counts": dict(Counter(e.label for e in examples)),
        "subset_counts": dict(Counter(e.subset for e in examples)),
        "skipped_empty": dict(skipped),
    }
    return examples, report
