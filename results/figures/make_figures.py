"""Figures for the Results chapter, built only from the committed files in results/.

Usage (from the repository root):
    uv run python results/figures/make_figures.py [--out DIR]

Writes, as PDF:
    fig_h1_noninferiority:     the six probe-vs-Lynx differences against the margin (H1-A, H1-B, H1-C)
    fig_h3a_transfer:          the 6 x 6 transfer matrix of frozen-probe AUROCs (H3a)
    fig_h2_cost:               the exogenous probe's latency and energy as a share of Lynx's (H2, H2-parity)
    fig_h4_layers:             inner out-of-fold AUROC by layer and position on the SQuAD training pool (H4)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1]

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8984"
GRID = "#e4e3df"
DIVERGING = LinearSegmentedColormap.from_list(
    "chance_centred", ["#e34948", "#f6c9c4", "#f0efec", "#9ec5f4", "#3987e5", "#104281"]
)

DELTA = 0.05
TEXT_WIDTH_IN = 6.3

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK_3,
        "axes.labelcolor": INK,
        "axes.titlesize": 9,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)


def _load(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def _save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def fig_h1_noninferiority(out: Path) -> None:
    """Point difference, two-sided 95% interval and one-sided 95% lower bound for each comparison."""
    h1a = _load("h1-regime-a/comparison/h1_result.json")["non_inferiority"]
    h1b = _load("h1-regime-b-h3a/regime-b/primary/results.json")["per_test_set"]
    h1c = _load("h1-regime-c/comparison/results.json")["per_test_set"]
    rows = [
        ("H1-A", "RAGTruth QA", h1a),
        ("H1-B", "DROP", h1b["DROP"]["non_inferiority"]),
        ("H1-B", "CovidQA", h1b["covidQA"]["non_inferiority"]),
        ("H1-B", "PubMedQA", h1b["pubmedQA"]["non_inferiority"]),
        ("H1-C", "FinanceBench", h1c["FinanceBench"]["non_inferiority"]),
        ("H1-C", "HaluEval", h1c["HaluEval"]["non_inferiority"]),
    ]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.9))
    ys = list(range(len(rows)))[::-1]
    ax.axvspan(-0.35, -DELTA, color="#f6f5f2", zorder=0)
    ax.axvline(0, color=INK_3, lw=0.8, zorder=1)
    ax.axvline(-DELTA, color=INK_2, lw=1, ls=(0, (4, 2)), zorder=1)
    ax.text(-DELTA - 0.006, len(rows) - 0.45, "margin  −δ = −0.05", ha="right", va="center",
            color=INK_2, fontsize=8)
    for y, (_, _, r) in zip(ys, rows, strict=True):
        lo, hi = r["two_sided_95"]
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r["difference"], y, "o", ms=7, color=BLUE, mec="white", mew=1.5, zorder=3)
        ax.plot(r["one_sided_lower_95"], y, marker="|", ms=12, mew=2, color=INK, zorder=3)
        verdict = "non-inferior" if r["non_inferior"] else "not non-inferior"
        ax.text(1.02, y, verdict, transform=ax.get_yaxis_transform(), va="center", color=INK_2,
                fontsize=8)
    ax.set_yticks(ys, [f"{s}  ·  {d}" for s, d, _ in rows])
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlim(-0.3, 0.33)
    ax.set_xlabel("Difference in AUROC, probe − Lynx")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.plot([], [], "o", color=BLUE, mec="white", label="estimate")
    ax.plot([], [], color=BLUE, lw=2, label="two-sided 95% interval")
    ax.plot([], [], marker="|", ls="", ms=10, mew=2, color=INK, label="one-sided 95% lower bound")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    _save(fig, out, "fig_h1_noninferiority")


def fig_h3a_transfer(out: Path) -> None:
    """Frozen-probe AUROC for every source -> target pair; the diagonal is the in-domain estimate."""
    m = _load("h1-regime-b-h3a/h3a-matrix/matrix.json")
    order = ["RAGTruth", "covidQA", "pubmedQA", "DROP", "FinanceBench", "HaluEval"]
    label = {"covidQA": "CovidQA", "pubmedQA": "PubMedQA"}
    cells = {(c["train"], c["test"]): c for c in m["cells"]}
    norm = TwoSlopeNorm(vmin=0.35, vcenter=0.5, vmax=1.0)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.78, 4.3))
    grid = [[m["in_domain"][s] if s == t else cells[(s, t)]["auroc"] for t in order] for s in order]
    im = ax.imshow(grid, cmap=DIVERGING, norm=norm)
    for i, s in enumerate(order):
        for j, t in enumerate(order):
            v = grid[i][j]
            r, g, b = to_rgb(DIVERGING(norm(v)))
            dark = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45
            text = f"{v:.3f}"
            if s != t and not cells[(s, t)]["transfers"]:
                text += "\nn.s."
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if dark else INK, fontweight="bold" if s == t else "normal")
        ax.add_patch(plt.Rectangle((i - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=INK, lw=1.4,
                                   zorder=5))
    names = [label.get(d, d) for d in order]
    ax.set_xticks(range(len(order)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(order)), names)
    ax.set_xlabel("Target dataset (frozen probe applied to)")
    ax.set_ylabel("Source dataset (probe trained on)")
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(order))], minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, ticks=[0.35, 0.5, 0.75, 1.0])
    cb.set_label("AUROC (0.5 = chance)", color=INK)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_2, length=0)
    _save(fig, out, "fig_h3a_transfer")


def fig_h2_cost(out: Path) -> None:
    """Exogenous probe (full 32-layer pass) as a percentage of Lynx, at w8 (H2) and bf16 (H2-parity)."""
    w8 = _load("h2-cost/h2/analysis/analysis.json")["exogenous"]["full"]
    bf = _load("h2-cost/h2-parity/analysis/analysis.json")["exogenous"]["probe"]
    series = {
        "w8 (H2)": (
            (w8["latency_ratio"]["estimate"], w8["latency_ratio"]["low"], w8["latency_ratio"]["high"]),
            (w8["energy_ratio"]["mean"], w8["energy_ratio"]["min"], w8["energy_ratio"]["max"]),
        ),
        "bf16 (H2-parity)": (
            (bf["latency_ratio_bf16"]["estimate"], bf["latency_ratio_bf16"]["low"],
             bf["latency_ratio_bf16"]["high"]),
            (bf["energy_ratio_bf16"]["mean"], bf["energy_ratio_bf16"]["min"],
             bf["energy_ratio_bf16"]["max"]),
        ),
    }
    groups = ["Latency per answer\n(batch size 1)",
              "Energy per answer\n(w8: best batch; bf16: batch size 1)"]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.75, 2.9))
    width = 0.34
    for k, ((name, vals), colour) in enumerate(zip(series.items(), (BLUE, ORANGE), strict=True)):
        for g, (est, lo, hi) in enumerate(vals):
            x = g + (k - 0.5) * (width + 0.02)
            ax.bar(x, est * 100, width, color=colour, ec="white", lw=1, zorder=2,
                   label=name if g == 0 else None)
            ax.plot([x, x], [lo * 100, hi * 100], color=INK, lw=1.2, zorder=3)
            ax.text(x, hi * 100 + 0.15, f"{est * 100:.1f}%", ha="center", va="bottom", color=INK,
                    fontsize=8)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel("Probe cost as % of Lynx's")
    ax.set_ylim(0, 6.5)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _save(fig, out, "fig_h2_cost")


def fig_h4_layers(out: Path) -> None:
    """H4: inner out-of-fold AUROC by layer and position on the SQuAD training pool (C = 0.1)."""
    import csv

    path = RESULTS / "h4-self-mode/primary/h4/fit/selection_scores.csv"
    with path.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["run"] == "final" and r["stage"] == "A"]
    series = (("answer_mean", "Answer, mean", BLUE, "-"),
              ("answer_last", "Answer, last", ORANGE, "--"),
              ("pre_answer", "Pre-answer", AQUA, ":"))
    chosen = {"answer_mean": 15, "pre_answer": 17}  # H4 and H4-early selections
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.8, 2.9))
    for key, name, colour, style in series:
        pts = sorted((int(r["layer"][1:]), float(r["inner_auroc"])) for r in rows
                     if r["position"] == key)
        xs, ys = zip(*pts, strict=True)
        ax.plot(xs, ys, color=colour, lw=2, ls=style, label=name, zorder=3)
        nudge = {"answer_mean": 0.012, "answer_last": -0.012}.get(key, 0.0)
        ax.text(xs[-1] + 0.4, ys[-1] + nudge, name, color=INK_2, fontsize=8, va="center")
        if key in chosen:
            layer = chosen[key]
            ax.plot(layer, dict(pts)[layer], "o", ms=8, color=colour, mec="white", mew=2, zorder=4)
    ax.axhline(0.5, color=INK_3, lw=0.8, ls="--", zorder=1)
    ax.set_xlim(0.5, 37)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax.set_xlabel("Layer")
    ax.set_ylabel("Inner out-of-fold AUROC")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, out, "fig_h4_layers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    fig_h1_noninferiority(out)
    fig_h3a_transfer(out)
    fig_h2_cost(out)
    fig_h4_layers(out)
    print(f"Wrote 4 figures (PDF) to {out}")


if __name__ == "__main__":
    main()
