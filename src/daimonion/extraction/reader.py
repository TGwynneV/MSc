"""Reader-mode pipeline: examples -> encoded inputs -> feature segment."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from daimonion.config import get_paths
from daimonion.extraction.extract import ExtractionItem, Extractor
from daimonion.features.store import Segment
from daimonion.logsetup import get_logger
from daimonion.models.encoding import AlignmentError, encode_reader
from daimonion.models.loading import LoadedModel
from daimonion.models.positions import PositionName
from daimonion.models.prompts import PromptTemplate

log = get_logger(__name__)


def encode_frame(
    loaded: LoadedModel, template: PromptTemplate, frame: pd.DataFrame
) -> tuple[list[ExtractionItem], list[dict[str, Any]]]:
    items: list[ExtractionItem] = []
    failures: list[dict[str, Any]] = []
    for record in frame[["example_id", "context", "question", "answer"]].itertuples(index=False):
        try:
            encoded = encode_reader(
                loaded.tokeniser,
                loaded.spec,
                template,
                str(record.context),
                None if pd.isna(record.question) else str(record.question),
                str(record.answer),
            )
        except AlignmentError as exc:
            failures.append({"example_id": record.example_id, "reason": str(exc)})
            continue
        items.append(ExtractionItem(str(record.example_id), encoded))
    if failures:
        log.warning("%d/%d examples failed alignment and are excluded", len(failures), len(frame))
    return items, failures


def extract_reader(
    loaded: LoadedModel,
    template: PromptTemplate,
    frame: pd.DataFrame,
    segment_id: str,
    positions: Sequence[PositionName],
    token_budget: int,
    max_tokens: int,
) -> Path:
    items, failures = encode_frame(loaded, template, frame)
    extractor = Extractor(
        loaded, template, positions, token_budget=token_budget, max_tokens=max_tokens
    )
    root = extractor.run(items, get_paths().features, segment_id)
    (root / "alignment_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return root


def find_segment(model_key: str, segment_id: str, template_id: str | None = None) -> Segment:
    matches = []
    for manifest_path in get_paths().features.glob("*/*/manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model_key") != model_key or manifest.get("segment_id") != segment_id:
            continue
        if template_id is not None and manifest.get("template_id") != template_id:
            continue
        matches.append(manifest_path.parent)
    if not matches:
        raise FileNotFoundError(f"No segment {segment_id!r} for model {model_key!r}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous: {len(matches)} segments match; pass --template or clean up")
    return Segment(matches[0])


def aligned_frame(examples: pd.DataFrame, segment: Segment) -> pd.DataFrame:
    """Examples reordered to match the segment's rows (excluded examples are dropped)."""
    indexed = examples.set_index("example_id", drop=False)
    missing = set(segment.keys["example_id"]) - set(indexed.index)
    if missing:
        raise ValueError(f"{len(missing)} segment rows are not in the examples table")
    return indexed.loc[segment.keys["example_id"]].reset_index(drop=True)
