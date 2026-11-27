"""Exploratory task breakdown of H3b and the H3a RAGTruth column, as specified in SPEC.md.

SPEC.md was committed before this script was run. Reported: each probe's AUROC within each
RAGTruth task (where a task has at least 10 hallucinated and 10 faithful answers), a task-only
baseline's pooled AUROC, and the paired difference, pooled probe minus task-only baseline. No
tests or decisions.

Usage (from the repository root):
    uv run python results/exploratory-task-breakdown/task_breakdown.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from daimonion.data.prepare import processed_path
from daimonion.evaluation.metrics import auroc
from daimonion.evaluation.runs import Run
from daimonion.evaluation.stats import grouped_bootstrap, paired_grouped_bootstrap

RESULTS = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
N_BOOT, SEED, MIN_COUNT = 5000, 0, 10
TASKS = ("QA", "Summary", "Data2txt")
H3A_SOURCES = ("DROP", "FinanceBench", "HaluEval", "covidQA", "pubmedQA")
log = logging.getLogger(__name__)


def task_onehot(subset: np.ndarray) -> np.ndarray:
    return np.stack([(subset == t).astype(float) for t in TASKS], axis=1)


def interval(y, s, g) -> dict:
    iv = grouped_bootstrap(auroc, y, s, g, n_boot=N_BOOT, seed=SEED)
    return {"auroc": iv.estimate, "low": iv.low, "high": iv.high}


def per_task(y, s, g, subset) -> dict:
    out = {}
    for t in TASKS:
        m = subset == t
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        row = {"n": int(m.sum()), "hallucinated": n1, "faithful": n0}
        if n1 >= MIN_COUNT and n0 >= MIN_COUNT:
            row |= interval(y[m], s[m], g[m])
        out[t] = row
    return out


def aligned(path: Path, column: str, frame: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    saved = pd.read_parquet(path).set_index("example_id")
    ids = frame["example_id"].to_numpy()[idx]
    if not np.array_equal(saved.loc[ids, "label"].to_numpy(), frame["label"].to_numpy()[idx]):
        raise ValueError(f"{path}: labels do not match the dataset table")
    out = saved.loc[ids, column].to_numpy(dtype=np.float64)
    if np.isnan(out).any():
        raise ValueError(f"{path}: missing scores")
    return out


def summarise(name: str, y, s, g, subset, task_scores) -> dict:
    diff = paired_grouped_bootstrap(auroc, y, s, task_scores, g, n_boot=N_BOOT, seed=SEED)
    return {"probe": name, "pooled": interval(y, s, g), "per_task": per_task(y, s, g, subset),
            "probe_minus_task_only": {"estimate": diff.estimate, "low": diff.low,
                                      "high": diff.high}}


def main() -> None:
    run = Run("exploratory-task-breakdown",
              {"script": "results/exploratory-task-breakdown/task_breakdown.py",
               "spec": "results/exploratory-task-breakdown/SPEC.md",
               "n_boot": N_BOOT, "seed": SEED, "min_count": MIN_COUNT})
    f = pd.read_parquet(processed_path("ragtruth")).reset_index(drop=True)
    y_all = f["label"].to_numpy(dtype=np.int64)
    split, subset, gen = (f[c].to_numpy() for c in ("split", "subset", "generator"))
    g_all = f["group_key"].to_numpy(dtype=object)
    X = task_onehot(subset)
    result: dict = {"spec": "SPEC.md", "n_boot": N_BOOT, "seed": SEED, "min_count": MIN_COUNT}

    # H3b: per withheld generator.
    h3b = []
    for g in sorted(set(gen[split == "train"])):
        tr = np.flatnonzero((split == "train") & (gen != g))
        te = np.flatnonzero((split == "test") & (gen == g))
        task_s = LogisticRegression(max_iter=2000).fit(X[tr], y_all[tr]).predict_proba(X[te])[:, 1]
        path = RESULTS / "h3b-leave-one-generator-out" / g / "predictions.parquet"
        y, gg, sub = y_all[te], g_all[te], subset[te]
        entry = {"withheld": g, "task_only": interval(y, task_s, gg)}
        entry["probe"] = summarise("H3b probe", y, aligned(path, "p_raw", f, te), gg, sub, task_s)
        entry["reference"] = summarise("H1-A probe (reference)", y,
                                       aligned(path, "p_reference", f, te), gg, sub, task_s)
        h3b.append(entry)
        log.info("done: H3b %s", g)
    result["h3b"] = h3b

    # H3a, RAGTruth as the target: five frozen HaluBench probes on the full test split.
    tr = np.flatnonzero(split == "train")
    te = np.flatnonzero(split == "test")
    task_s = LogisticRegression(max_iter=2000).fit(X[tr], y_all[tr]).predict_proba(X[te])[:, 1]
    y, gg, sub = y_all[te], g_all[te], subset[te]
    h3a = {"task_only": interval(y, task_s, gg), "probes": []}
    for src in H3A_SOURCES:
        path = RESULTS / "h1-regime-b-h3a/h3a-matrix" / f"predictions__{src}__RAGTruth.parquet"
        h3a["probes"].append(summarise(f"{src} probe", y, aligned(path, "p_raw", f, te), gg, sub,
                                       task_s))
        log.info("done: H3a %s -> RAGTruth", src)
    result["h3a_ragtruth_target"] = h3a

    (OUT / "task_breakdown.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info("wrote task_breakdown.json")
    run.copy_record(OUT)


if __name__ == "__main__":
    main()
