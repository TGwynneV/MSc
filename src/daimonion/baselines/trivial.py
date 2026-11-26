"""Confound baselines: signals a probe could exploit without understanding faithfulness.

Each baseline is a small feature set scored by logistic regression on exactly the same folds as the
hidden-state probes. If a probe cannot beat these, its "detection" may be nothing more than answer
length, lexical overlap with the document, which model wrote the answer, or output confidence.
"""

from __future__ import annotations

import re

import numpy as np
import numpy.typing as npt
import pandas as pd

_WORD = re.compile(r"\w+", re.UNICODE)


def _words(text: str) -> set[str]:
    return {w.casefold() for w in _WORD.findall(text)}


def overlap_fraction(answer: str, context: str) -> float:
    """Fraction of the answer's distinct words that also occur in the context."""
    answer_words = _words(answer)
    if not answer_words:
        return 1.0
    return len(answer_words & _words(context)) / len(answer_words)


def baseline_features(
    examples: pd.DataFrame, extras: pd.DataFrame | None
) -> dict[str, npt.NDArray[np.float64]]:
    """Feature matrices per baseline, row-aligned with ``examples``.

    ``extras`` (optional) holds per-example statistics from the extraction pass, row-aligned.
    """
    answers = examples["answer"].astype(str)
    lengths = answers.str.len().to_numpy(dtype=np.float64)
    features: dict[str, npt.NDArray[np.float64]] = {
        "length": np.column_stack([np.log1p(lengths)]),
        "overlap": np.column_stack(
            [
                np.fromiter(
                    (
                        overlap_fraction(a, c)
                        for a, c in zip(answers, examples["context"], strict=True)
                    ),
                    dtype=np.float64,
                    count=len(examples),
                )
            ]
        ),
    }
    if "generator" in examples and examples["generator"].nunique(dropna=True) > 1:
        dummies = pd.get_dummies(examples["generator"].fillna("unknown"), dtype=np.float64)
        features["generator"] = dummies.to_numpy()
    if extras is not None:
        if len(extras) != len(examples):
            raise ValueError("extras must be row-aligned with examples")
        logprob_cols = [
            c for c in ("lp_mean", "lp_min", "entropy_mean", "entropy_max") if c in extras
        ]
        if logprob_cols:
            features["logprob"] = extras[logprob_cols].to_numpy(dtype=np.float64)
        if "verbal_p_yes" in extras:
            p = extras["verbal_p_yes"].to_numpy(dtype=np.float64).clip(1e-6, 1 - 1e-6)
            features["verbal"] = np.column_stack([np.log(p / (1 - p))])
    return features
