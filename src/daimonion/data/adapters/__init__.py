"""Dataset adapters: each converts one upstream format into canonical rows.

``ADAPTERS`` produce reader-mode ``Example`` rows (an answer already exists, with a label).
``QUESTION_ADAPTERS`` produce self-mode ``Question`` rows (gold answers; the model answers later).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from daimonion.data.adapters import halubench, halueval, ragtruth, squad_v2
from daimonion.data.registry import DatasetSpec
from daimonion.data.schema import Example, Question

Adapter = Callable[[DatasetSpec, dict[str, Path]], tuple[list[Example], dict[str, Any]]]
QuestionAdapter = Callable[[DatasetSpec, dict[str, Path]], tuple[list[Question], dict[str, Any]]]

ADAPTERS: dict[str, Adapter] = {
    "ragtruth": ragtruth.build,
    "halueval": halueval.build,
    "halubench": halubench.build,
}

QUESTION_ADAPTERS: dict[str, QuestionAdapter] = {
    "halueval": halueval.build_questions,
    "squad_v2": squad_v2.build_questions,
}
