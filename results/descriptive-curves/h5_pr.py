"""H5, descriptive: precision-recall curves on SQuAD's answerable test questions.

On answerable questions (5,685 answers, 163 hallucinated, prevalence 2.9%) the
endogenous probe had the highest AUPRC (0.243, against 0.154 for the Llama
exogenous probe and 0.181 for the Qwen), untested. This figure shows whether
that lead is confined to the answers each detector flags most confidently (low
recall, left of the plot) or holds across the range. It is descriptive, made
after every confirmatory result was known, and reads only saved scores.

    uv run python results/descriptive-curves/h5_pr.py \
        --detector "Endogenous probe=<H4 test>/predictions.parquet" \
        --detector "Llama exogenous probe=<Llama exogenous test>/predictions.parquet" \
        --detector "Qwen exogenous probe=<Qwen exogenous test>/predictions.parquet" \
        --strata data/self/llama-3.1-8b-w8/squad_v2.parquet \
        --lynx-dir data/baselines/lynx-8b-w8/squad_v2-answers-llama-3.1-8b-test \
        --out figures/fig_h5_pr.pdf

--lynx-dir is optional. --strata is any table with the answer ids and a column
saying whether the question is answerable; it is not needed if the prediction
files already carry that column.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from _curves_common import (COLOURS, ID_COLS, INK_2, STYLES, join_on_id, load_lynx, load_predictions,
                            pick, setup_matplotlib, style_axes)

EXPECTED_AUPRC = {"Endogenous probe": 0.243, "Llama exogenous probe": 0.154,
                  "Qwen exogenous probe": 0.181, "Lynx": 0.055}
EXPECTED_N, EXPECTED_POS = 5685, 163
ANSWERABLE_COLS = ["answerable", "is_answerable", "has_answer"]
UNANSWERABLE_COLS = ["is_impossible", "unanswerable", "is_unanswerable"]


def answerable_ids(path: Path, id_col: str | None, col: str | None) -> set:
    frame = pd.read_parquet(path)
    i = pick(frame, id_col, ID_COLS, f"{path.name} id")
    if col:
        c, negate = col, col in UNANSWERABLE_COLS
    else:
        c = next((x for x in ANSWERABLE_COLS + UNANSWERABLE_COLS if x in frame.columns), None)
        if c is None:
            raise SystemExit(f"{path.name}: no answerable column among {ANSWERABLE_COLS + UNANSWERABLE_COLS}; "
                             f"columns are {list(frame.columns)}. Pass --answerable-col.")
        negate = c in UNANSWERABLE_COLS
    mask = frame[c].astype(bool).to_numpy()
    return set(frame.loc[~mask if negate else mask, i])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", action="append", required=True, metavar="NAME=PATH",
                    help="a detector's predictions.parquet; repeat, in the order to plot")
    ap.add_argument("--strata", type=Path, required=True)
    ap.add_argument("--strata-id-col"); ap.add_argument("--answerable-col")
    ap.add_argument("--lynx-dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/fig_h5_pr.pdf"))
    ap.add_argument("--id-col"); ap.add_argument("--label-col"); ap.add_argument("--score-col")
    ap.add_argument("--auprc", choices=["ap", "trapz"], default="ap",
                    help="AUPRC in the legend: average precision (ap) or trapezoidal area (trapz); "
                         "use whichever reproduces the reported figures")
    a = ap.parse_args()

    keep = answerable_ids(a.strata, a.strata_id_col, a.answerable_col)
    curves, summary, base = [], {}, None
    for spec in a.detector:
        name, _, path = spec.partition("=")
        frame = load_predictions(Path(path), a.id_col, a.label_col, a.score_col)
        frame = frame[frame["id"].isin(keep)].reset_index(drop=True)
        if base is None:
            base = frame[["id", "label"]]
        else:  # every detector must score exactly the same answers, against the same labels
            check = join_on_id(base, frame.rename(columns={"label": "label_check"}), name.replace(" ", "_"))
            if len(frame) != len(base) or (check["label"] != check[f"{name.replace(' ', '_')}_label_check"]).any():
                raise SystemExit(f"{name}: answers or labels differ from the first detector")
        curves.append((name, frame.set_index("id").loc[base["id"], "score"].to_numpy(float)))
    if a.lynx_dir:
        lynx = load_lynx(a.lynx_dir)
        curves.append(("Lynx", join_on_id(base, lynx, "lynx")["lynx_score"].to_numpy(float)))

    y = base["label"].to_numpy(int)
    prevalence = float(y.mean())
    print(f"n = {len(y)} answerable ({int(y.sum())} hallucinated, prevalence {prevalence:.3f}); "
          f"reported {EXPECTED_N} ({EXPECTED_POS})")

    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.axhline(prevalence, color=INK_2, linewidth=0.8, linestyle=":", label=f"Chance ({prevalence:.3f})")
    table = {}
    for k, (name, s) in enumerate(curves):
        p, r, _ = precision_recall_curve(y, s)
        ap_score, trapz = float(average_precision_score(y, s)), float(auc(r, p))
        shown = ap_score if a.auprc == "ap" else trapz
        want = EXPECTED_AUPRC.get(name)
        note = "" if want is None else f"  (reported {want:.3f})"
        print(f"  {name:<24} AP {ap_score:.3f}   trapezoid {trapz:.3f}{note}")
        summary[name] = {"average_precision": ap_score, "trapezoid_auprc": trapz}
        # Precision at fixed recall levels: where along the curve the detectors differ.
        for rec in (0.1, 0.25, 0.5, 0.75):
            summary[name][f"precision_at_recall_{rec}"] = float(p[r >= rec].max())
        ax.plot(r, p, color=COLOURS[k % 4], linestyle=STYLES[k % 4], linewidth=2, drawstyle="steps-post",
                label=f"{name} ({shown:.3f})")
        table[f"recall_{k}"], table[f"precision_{k}"] = r, p
    style_axes(ax, "Recall", "Precision")
    ax.legend(loc="upper right", title=f"AUPRC ({'average precision' if a.auprc == 'ap' else 'trapezoid'})",
              title_fontsize=8)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)

    pd.DataFrame([{"detector": n, **v} for n, v in summary.items()]).to_csv(a.out.with_suffix(".csv"), index=False)
    a.out.with_suffix(".json").write_text(json.dumps({"n": int(len(y)), "n_hallucinated": int(y.sum()),
                                                      "prevalence": prevalence, "detectors": summary}, indent=2))
    print(f"wrote {a.out}, {a.out.with_suffix('.csv').name}, {a.out.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
