"""Pre-registered secondary analyses that were not reported with their studies (added 2026-11-26).

Every input is a saved file: no detector is refitted and no sealed test set is scored here.

    H1-C  Lynx's AUPRC on FinanceBench and HaluEval (h1_regime_c.yaml, secondary)
    H2    latency against prompt length, per arm (h2_cost.yaml, secondary)
    H2    one-off costs of the H1 probe: feature extraction and fitting time (h2_cost.yaml, secondary)
    H3c   R_llama - R_qwen, and S_early against every other detector (h3c_...yaml, secondary)

The H1-A secondary on RAGTruth's Summary and Data2txt subsets needed two new sealed evaluations;
their run records are copied to ../h1-regime-a/secondary-subsets/.

Usage (from the repository root): uv run python results/late-secondaries/late_secondaries.py
"""

from __future__ import annotations

import glob
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from daimonion.data.prepare import processed_path
from daimonion.evaluation.compare import lynx_scores
from daimonion.evaluation.metrics import auprc, auroc
from daimonion.evaluation.runs import Run
from daimonion.evaluation.stats import paired_grouped_test

RESULTS = Path(__file__).resolve().parents[1]
REPO = RESULTS.parent


def h1c_lynx_auprc() -> dict:
    frame = pd.read_parquet(processed_path("halubench")).set_index("example_id")
    scores, excluded = lynx_scores(pd.read_parquet(RESULTS / "h1-regime-c/lynx/judgements.parquet"))
    out: dict = {"excluded_unparseable": len(excluded)}
    for name, subset in (("FinanceBench", "FinanceBench"), ("HaluEval", "halueval")):
        ids = frame.index[frame["subset"] == subset]
        y = frame.loc[ids, "label"].to_numpy(dtype=np.int64)
        s = scores.reindex(ids).to_numpy(dtype=np.float64)
        keep = ~np.isnan(s)
        out[name] = {
            "n": int(keep.sum()),
            "prevalence": float(y[keep].mean()),
            "lynx_auroc": auroc(y[keep], s[keep]),
            "lynx_auprc": auprc(y[keep], s[keep]),
        }
    return out


def _item_latency(pattern: str, variant: str | None = None) -> pd.Series:
    """Median latency over the repeats, per item."""
    d = pd.concat(pd.read_parquet(f) for f in glob.glob(str(RESULTS / "h2-cost/h2/parts" / pattern)))
    if variant is not None:
        d = d[d["variant"] == variant]
    return d.groupby("example_id")["seconds"].median()


def h2_latency_by_prompt_length() -> dict:
    """Per arm: Spearman correlation of batch-1 latency with prompt length, and medians by tertile.

    Prompt length is Lynx's prompt-token count for the item; the reader's and generator's prompts
    carry the same document, question and answer, so it orders items the same way.
    """
    out: dict = {}
    for pair in ("exogenous", "endogenous"):
        judge = pd.concat(
            pd.read_parquet(f)
            for f in glob.glob(str(RESULTS / f"h2-cost/h2/parts/{pair}-J-r*.items.parquet"))
        )
        length = judge.groupby("example_id")["n_prompt_tokens"].first()
        tertile = pd.qcut(length, 3, labels=["short", "medium", "long"])
        if pair == "exogenous":
            arms = {
                "Lynx (J)": _item_latency(f"{pair}-J-r*.items.parquet"),
                "probe, 32 layers (E full)": _item_latency(f"{pair}-E-r*.items.parquet", "full"),
                "probe, 19 layers (E truncated)": _item_latency(
                    f"{pair}-E-r*.items.parquet", "truncated"
                ),
            }
        else:
            plain = _item_latency(f"{pair}-N-r*.items.parquet", "plain")
            probed = _item_latency(f"{pair}-N-r*.items.parquet", "probed")
            arms = {
                "Lynx (J)": _item_latency(f"{pair}-J-r*.items.parquet"),
                "plain generation": plain,
                "probe's added cost (N probed - plain)": (probed - plain).dropna(),
            }
        out[pair] = {
            "prompt_tokens_tertile_edges": [float(x) for x in length.quantile([0, 1 / 3, 2 / 3, 1])],
        }
        for arm, lat in arms.items():
            ids = lat.index.intersection(length.index)
            rho, p = spearmanr(length[ids], lat[ids])
            out[pair][arm] = {
                "n_items": len(ids),
                "spearman_rho": float(rho),
                "spearman_p": float(p),
                "median_seconds_by_tertile": {
                    str(t): float(lat[ids][tertile[ids] == t].median()) for t in tertile.cat.categories
                },
            }
    return out


def _log_time(line: str) -> datetime:
    if line.startswith("["):  # rich console format: [09/29/26 15:33:25]
        return datetime.strptime(line[1:18], "%m/%d/%y %H:%M:%S")
    return datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")


def h2_one_off_costs() -> dict:
    """Wall-clock time to extract the RAGTruth features and to fit the H1 probe (no energy was metered).

    Extraction: first and last timestamps of data/extract-ragtruth-reader-w8.log (local time).
    Fitting: the run directory's UTC start, converted to BST (+1 h), to the last line of its log.
    """
    lines = [
        ln.strip()
        for ln in (REPO / "data/extract-ragtruth-reader-w8.log").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        if ln.startswith("[09/")
    ]
    ext_start, ext_end = _log_time(lines[0]), _log_time(lines[-1])
    fit_start = datetime(2026, 9, 29, 16, 24, 51)  # runs/20260929-152451-fit-... is UTC; BST = +1 h
    fit_lines = (RESULTS / "h1-regime-a/fit/run.log").read_text(encoding="utf-8").splitlines()
    fit_end = _log_time(fit_lines[-1])
    return {
        "feature_extraction": {
            "answers": 17790,
            "start_local": ext_start.isoformat(),
            "end_local": ext_end.isoformat(),
            "minutes": (ext_end - ext_start).total_seconds() / 60,
            "note": "all 32 layers at the four positions, w8, one pass over every RAGTruth answer",
        },
        "probe_fitting": {
            "probe_fits": 2526,
            "start_local": fit_start.isoformat(),
            "end_local": fit_end.isoformat(),
            "minutes": (fit_end - fit_start).total_seconds() / 60,
            "note": "nested grouped CV over 128 position-layer pairs and the C grid, on the GPU",
        },
        "lynx_training": "not ours to measure; not estimated (as pre-registered)",
    }


def h3c_secondary_contrasts() -> dict:
    scores = pd.read_parquet(RESULTS / "h3c-self-mode-transfer/comparison/scores.parquet")
    groups = (
        pd.read_parquet(processed_path("halueval-answers-llama-3.1-8b"))
        .set_index("example_id")
        .loc[scores["example_id"], "group_key"]
        .to_numpy(dtype=object)
    )
    y = scores["label"].to_numpy(dtype=np.int64)
    contrasts = [("R_llama", "R_qwen")] + [
        ("S_early", other) for other in ("S_self", "R_llama", "R_qwen", "B_conf", "J_lynx")
    ]
    out: dict = {"n": len(scores), "prevalence": float(y.mean()), "contrasts": {}}
    for a, b in contrasts:
        interval, p = paired_grouped_test(
            auroc, y, scores[a].to_numpy(), scores[b].to_numpy(), groups, n_boot=5000, seed=0
        )
        out["contrasts"][f"{a} - {b}"] = {
            "difference": interval.estimate,
            "ci95": [interval.low, interval.high],
            "p_two_sided_unadjusted": p,
        }
    return out


def main() -> None:
    run = Run("late-secondaries",
              {"script": "results/late-secondaries/late_secondaries.py"})
    result = {
        "status": "pre-registered secondary analyses, reported without a test or decision",
        "h1c_lynx_auprc": h1c_lynx_auprc(),
        "h2_latency_by_prompt_length": h2_latency_by_prompt_length(),
        "h2_one_off_costs": h2_one_off_costs(),
        "h3c_secondary_contrasts": h3c_secondary_contrasts(),
    }
    out = Path(__file__).with_name("late_secondaries.json")
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    logging.getLogger(__name__).info("wrote %s", out.name)
    run.copy_record(out.parent)


if __name__ == "__main__":
    main()
