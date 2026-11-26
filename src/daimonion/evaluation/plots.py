"""Figures for the dissertation, generated from run tables (never from ad-hoc notebooks)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

_BASELINE_STYLES = ("--", ":", "-.", (0, (3, 1, 1, 1)), (0, (5, 2)), (0, (1, 3)))


def plot_layer_sweep(table: pd.DataFrame, title: str, path: Path, n_folds: int) -> Path:
    probes = table[table["kind"] == "probe"].copy()
    probes["layer_index"] = probes["layer"].str.removeprefix("L").astype(int)
    baselines = table[table["kind"] == "baseline"]

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    for position, group in probes.groupby("position", sort=False):
        group = group.sort_values("layer_index")
        ax.plot(
            group["layer_index"],
            group["auroc"],
            marker="o",
            markersize=3,
            label=f"probe: {position}",
        )
        ax.fill_between(group["layer_index"], group["auroc_low"], group["auroc_high"], alpha=0.2)
    for style, (_, row) in zip(_BASELINE_STYLES, baselines.iterrows(), strict=False):
        ax.axhline(
            row["auroc"],
            linestyle=style,
            color="grey",
            linewidth=1.2,
            label=f"baseline: {row['position']} ({row['auroc']:.3f})",
        )
    ax.axhline(0.5, color="black", linewidth=0.5)
    ax.set_xlabel("layer (1 = first decoder layer)")
    ax.set_ylabel(f"AUROC (grouped {n_folds}-fold CV, 95% CI)")
    ax.set_title(f"{title}   n = {int(probes['n'].iloc[0])}")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
