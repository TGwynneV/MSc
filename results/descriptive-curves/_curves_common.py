"""Shared helpers for the descriptive ROC and precision-recall figures.

Both figures are descriptive, made after every confirmatory result was known.
They read only saved scores; no detector is refitted.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, as in evaluation/plots.py
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Colours: the first slots of a validated categorical palette (colour-blind safe
# for adjacent pairs). Every series also has its own line style, so the figures
# still read in greyscale print.
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STYLES = ["-", "--", "-.", ":"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

# Column names are guessed in this order; pass --*-col to override.
ID_COLS = ["id", "item_id", "example_id", "row_id", "uid"]
LABEL_COLS = ["label", "y", "hallucinated"]
SCORE_COLS = ["score_raw", "raw", "p_raw", "score", "probability", "p"]
LYNX_SCORE_COLS = ["p_fail", "P_fail", "pfail", "score"]
LYNX_VERDICT_COLS = ["verdict", "label_pred", "prediction"]


def pick(frame: pd.DataFrame, wanted: str | None, candidates: list[str], what: str) -> str:
    """Return the column to use, or stop with the columns that do exist."""
    if wanted:
        if wanted not in frame.columns:
            raise SystemExit(f"{what}: column {wanted!r} not found; columns are {list(frame.columns)}")
        return wanted
    for c in candidates:
        if c in frame.columns:
            return c
    raise SystemExit(f"{what}: none of {candidates} found; columns are {list(frame.columns)}. "
                     f"Pass the right name with the matching --*-col option.")


def load_predictions(path: Path, id_col=None, label_col=None, score_col=None) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    i = pick(frame, id_col, ID_COLS, f"{path.name} id")
    y = pick(frame, label_col, LABEL_COLS, f"{path.name} label")
    s = pick(frame, score_col, SCORE_COLS, f"{path.name} score")
    out = frame[[i, y, s]].rename(columns={i: "id", y: "label", s: "score"})
    check_scores(out, path.name)
    return out


def load_lynx(out_dir: Path, id_col=None, score_col=None, verdict_col=None) -> pd.DataFrame:
    """Lynx's judgements, via the package's own loader when it is importable."""
    try:
        from daimonion.baselines.lynx import load_judgements  # type: ignore

        frame = pd.DataFrame(load_judgements(out_dir))
    except ImportError:
        parts = sorted(out_dir.glob("*.parquet"))
        if not parts:
            raise SystemExit(f"No Lynx judgements found in {out_dir}")
        frame = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    i = pick(frame, id_col, ID_COLS, "Lynx id")
    frame = frame.drop_duplicates(i, keep="last")  # latest judgement per id
    s = pick(frame, score_col, LYNX_SCORE_COLS, "Lynx P(FAIL)")
    v = pick(frame, verdict_col, LYNX_VERDICT_COLS, "Lynx verdict")
    out = frame[[i, s, v]].rename(columns={i: "id", s: "score", v: "verdict"})
    if out["score"].isna().any():
        raise SystemExit(f"{int(out['score'].isna().sum())} Lynx rows have no P(FAIL)")
    return out


def check_scores(frame: pd.DataFrame, name: str) -> None:
    if frame["id"].duplicated().any():
        raise SystemExit(f"{name}: duplicate ids")
    if not set(np.unique(frame["label"])) <= {0, 1}:
        raise SystemExit(f"{name}: labels must be 0/1")
    if not np.isfinite(frame["score"].to_numpy(dtype=float)).all():
        raise SystemExit(f"{name}: non-finite scores")


def join_on_id(left: pd.DataFrame, right: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Add right's columns (renamed '<prefix>_<col>') to left; refuse any unmatched row."""
    right = right.rename(columns={c: f"{prefix}_{c}" for c in right.columns if c != "id"})
    merged = left.merge(right, on="id", how="left", validate="one_to_one")
    added = [c for c in right.columns if c != "id"]
    missing = int(merged[added].isna().any(axis=1).sum())
    if missing:
        raise SystemExit(f"{missing} of {len(left)} rows have no match on id in {prefix}")
    return merged


def style_axes(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)


def setup_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "pdf.fonttype": 42,  # embed TrueType, so text stays text in the PDF
        "savefig.bbox": "tight",
    })
