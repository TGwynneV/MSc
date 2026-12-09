"""H1-A, descriptive: ROC curves of the probe and Lynx on RAGTruth's 900 QA test answers.

The Discussion argues from the summary numbers that the two curves must cross:
equal AUROCs (0.879 and 0.880), yet at Lynx's operating point (FPR 15.1%) the
probe flags 74.4% of hallucinations against Lynx's 86.9%. This figure shows
where they cross. It is descriptive, made after every confirmatory result was
known, and reads only saved scores.

    uv run python results/descriptive-curves/h1a_roc.py \
        --predictions <H1-A test run>/predictions.parquet \
        --lynx-dir data/baselines/lynx-8b-w8/ragtruth-test \
        --out figures/fig_h1a_roc.pdf

It prints the checks against the reported figures and writes, beside the
figure, a table of both curves (.csv) and a summary (.json) with the FPR ranges
in which each detector is ahead.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from _curves_common import (COLOURS, INK, INK_2, STYLES, join_on_id, load_lynx, load_predictions,
                            setup_matplotlib, style_axes)

EXPECTED = {"probe_auroc": 0.879, "lynx_auroc": 0.880, "lynx_tpr": 0.869, "lynx_fpr": 0.151,
            "probe_tpr_at_lynx_fpr": 0.744}


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """As evaluation/compare.tpr_at_fpr: never exceed the target FPR, never flag a tie."""
    neg = np.sort(scores[labels == 0])[::-1]
    k = int(np.floor(target_fpr * len(neg)))
    cut = neg[k] if k < len(neg) else -np.inf  # flag only scores strictly above the (k+1)th faithful score
    return float((scores[labels == 1] > cut).mean())


def lead_ranges(grid, tpr_a, tpr_b, min_gap=0.005):
    """FPR intervals in which curve a is above curve b by more than min_gap."""
    ahead = (tpr_a - tpr_b) > min_gap
    ranges, start = [], None
    for x, flag in zip(grid, ahead):
        if flag and start is None:
            start = x
        if not flag and start is not None:
            ranges.append([round(float(start), 3), round(float(x), 3)])
            start = None
    if start is not None:
        ranges.append([round(float(start), 3), 1.0])
    return ranges


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--lynx-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("figures/fig_h1a_roc.pdf"))
    ap.add_argument("--id-col"); ap.add_argument("--label-col"); ap.add_argument("--score-col")
    ap.add_argument("--lynx-id-col"); ap.add_argument("--lynx-score-col"); ap.add_argument("--lynx-verdict-col")
    ap.add_argument("--fail-value", default="FAIL", help="Lynx verdict value meaning hallucinated")
    a = ap.parse_args()

    probe = load_predictions(a.predictions, a.id_col, a.label_col, a.score_col)
    lynx = load_lynx(a.lynx_dir, a.lynx_id_col, a.lynx_score_col, a.lynx_verdict_col)
    df = join_on_id(probe, lynx, "lynx")
    y = df["label"].to_numpy(int)
    s_probe = df["score"].to_numpy(float)
    s_lynx = df["lynx_score"].to_numpy(float)
    flagged = (df["lynx_verdict"].astype(str).str.upper() == a.fail_value.upper()).to_numpy()

    # Operating point of Lynx's own PASS/FAIL verdicts.
    lynx_tpr = float(flagged[y == 1].mean())
    lynx_fpr = float(flagged[y == 0].mean())
    summary = {
        "n": int(len(y)), "n_hallucinated": int(y.sum()),
        "probe_auroc": float(roc_auc_score(y, s_probe)),
        "lynx_auroc": float(roc_auc_score(y, s_lynx)),
        "lynx_tpr": lynx_tpr, "lynx_fpr": lynx_fpr,
        "probe_tpr_at_lynx_fpr": tpr_at_fpr(y, s_probe, lynx_fpr),
    }

    # Both curves on a common FPR grid, to locate where each is ahead.
    fpr_p, tpr_p, _ = roc_curve(y, s_probe)
    fpr_l, tpr_l, _ = roc_curve(y, s_lynx)
    grid = np.linspace(0, 1, 1001)
    # ROC curves are step functions: take the highest TPR reached at or before each FPR.
    on_grid = lambda f, t: np.maximum.accumulate(np.interp(grid, f, t))  # noqa: E731
    gp, gl = on_grid(fpr_p, tpr_p), on_grid(fpr_l, tpr_l)
    summary["probe_ahead_fpr_ranges"] = lead_ranges(grid, gp, gl)
    summary["lynx_ahead_fpr_ranges"] = lead_ranges(grid, gl, gp)

    print(f"n = {summary['n']} ({summary['n_hallucinated']} hallucinated)")
    for k, want in EXPECTED.items():
        got = summary[k]
        flag = "ok" if abs(got - want) < 0.0015 else "CHECK"
        print(f"  {k:<24} {got:.3f}  (reported {want:.3f})  {flag}")
    print("  probe ahead at FPR", summary["probe_ahead_fpr_ranges"])
    print("  Lynx ahead at FPR ", summary["lynx_ahead_fpr_ranges"])

    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=0.8, linestyle=":", label="Chance")
    ax.plot(fpr_p, tpr_p, color=COLOURS[0], linestyle=STYLES[0], linewidth=2, drawstyle="steps-post",
            label=f"Probe (AUROC {summary['probe_auroc']:.3f})")
    ax.plot(fpr_l, tpr_l, color=COLOURS[1], linestyle=STYLES[1], linewidth=2, drawstyle="steps-post",
            label=f"Lynx P(FAIL) (AUROC {summary['lynx_auroc']:.3f})")
    # Lynx's verdicts as one point, ringed in white so it stays visible over the curves.
    ax.plot(lynx_fpr, lynx_tpr, marker="o", markersize=8, color=COLOURS[1], markeredgecolor="white",
            markeredgewidth=2, linestyle="none", zorder=5, label="Lynx verdicts (PASS/FAIL)")
    ax.axvline(lynx_fpr, color=INK_2, linewidth=0.6, linestyle="--", zorder=1)
    ax.annotate(f"FPR {lynx_fpr:.1%}: Lynx {lynx_tpr:.1%}, probe {summary['probe_tpr_at_lynx_fpr']:.1%}",
                xy=(lynx_fpr, summary["probe_tpr_at_lynx_fpr"]), xytext=(lynx_fpr + 0.08, 0.42),
                fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.6))
    style_axes(ax, "False-positive rate", "True-positive rate")
    ax.legend(loc="lower right")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)

    # A table view of both curves, and the summary, beside the figure.
    import pandas as pd
    pd.DataFrame({"fpr": grid, "tpr_probe": gp, "tpr_lynx": gl}).to_csv(a.out.with_suffix(".csv"), index=False)
    a.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {a.out}, {a.out.with_suffix('.csv').name}, {a.out.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
