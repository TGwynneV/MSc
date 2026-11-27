"""Exploratory confound baselines for every study, as specified in SPEC.md (committed first).

Each baseline is fitted on exactly the rows the probe was trained on, frozen, and scored on exactly
the rows the probe was scored on. Reported: each baseline's AUROC with a 95% grouped-bootstrap
interval, and the paired difference probe - baseline with its 95% interval. No tests or decisions.

Usage (from the repository root, features on disk):
    uv run python results/exploratory-confound-baselines/confound_baselines.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from daimonion.baselines.trivial import baseline_features
from daimonion.cli import _aligned_for, _training_pool
from daimonion.data.prepare import processed_path
from daimonion.data.splits import grouped_kfold
from daimonion.evaluation.metrics import auroc
from daimonion.evaluation.runs import Run
from daimonion.evaluation.stats import grouped_bootstrap, paired_grouped_bootstrap

RESULTS = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
N_BOOT, SEED = 5000, 0
READER_BASELINES = ("length", "overlap", "logprob", "verbal")
ENDO_BASELINES = ("length", "overlap")
rows: list[dict] = []
log = logging.getLogger(__name__)


def reader(model: str, dataset: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Reader-mode frame (row-aligned with its feature segment) and its baseline feature sets."""
    segment, frame = _aligned_for(model, dataset, "w8", "reader", None)
    extras = segment.extras().drop(columns="row")
    return frame.reset_index(drop=True), baseline_features(frame, extras)


def plain(dataset: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Processed dataset frame and its text-only baseline features (length, overlap)."""
    frame = pd.read_parquet(processed_path(dataset)).reset_index(drop=True)
    return frame, baseline_features(frame, None)


def fit(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(max_iter=2000).fit(X, y)


def probe_scores(path: Path, column: str, ids: pd.Series) -> np.ndarray:
    saved = pd.read_parquet(path).set_index("example_id")[column]
    out = saved.reindex(ids.to_numpy()).to_numpy(dtype=np.float64)
    if np.isnan(out).any():
        raise ValueError(f"{path}: {int(np.isnan(out).sum())} items have no probe score")
    return out


def report(study: str, target: str, frame: pd.DataFrame, rows_idx: np.ndarray,
           baselines: dict[str, np.ndarray], probes: dict[str, np.ndarray],
           pairs: dict[str, tuple[str, ...]]) -> None:
    """Record each baseline's AUROC and each listed probe - baseline difference on ``rows_idx``.

    ``baselines`` and ``probes`` hold scores aligned with ``rows_idx``.
    """
    y = frame["label"].to_numpy(dtype=np.int64)[rows_idx]
    groups = frame["group_key"].to_numpy(dtype=object)[rows_idx]
    for name, s in baselines.items():
        iv = grouped_bootstrap(auroc, y, s, groups, n_boot=N_BOOT, seed=SEED)
        rows.append({"study": study, "target": target, "n": len(y), "prevalence": float(y.mean()),
                     "kind": "baseline", "name": name, "auroc": iv.estimate,
                     "low": iv.low, "high": iv.high})
    for probe, allowed in pairs.items():
        p = probes[probe]
        rows.append({"study": study, "target": target, "n": len(y), "prevalence": float(y.mean()),
                     "kind": "probe", "name": probe, "auroc": auroc(y, p), "low": None, "high": None})
        for name in allowed:
            if name not in baselines:
                continue
            iv = paired_grouped_bootstrap(auroc, y, p, baselines[name], groups, n_boot=N_BOOT,
                                          seed=SEED)
            rows.append({"study": study, "target": target, "n": len(y),
                         "prevalence": float(y.mean()), "kind": "difference",
                         "name": f"{probe} - {name}", "auroc": iv.estimate, "low": iv.low,
                         "high": iv.high})
    log.info("done: %s / %s", study, target)


def ragtruth_studies() -> None:
    frame, feats = reader("llama-3.1-8b", "ragtruth")
    y = frame["label"].to_numpy(dtype=np.int64)
    split, subset, gen = (frame[c].to_numpy() for c in ("split", "subset", "generator"))
    labelled = y >= 0
    train = np.flatnonzero((split == "train") & labelled)

    # H1-A: RAGTruth train -> test QA, all five baselines.
    test = np.flatnonzero((split == "test") & (subset == "QA") & labelled)
    models = {n: fit(X[train], y[train]) for n, X in feats.items()}
    scores = {n: m.predict_proba(feats[n][test])[:, 1] for n, m in models.items()}
    probe = probe_scores(RESULTS / "h1-regime-a/sealed-test/predictions.parquet", "p_raw",
                         frame["example_id"].iloc[test])
    report("H1-A", "RAGTruth test QA", frame, test, scores, {"probe": probe},
           {"probe": tuple(scores)})

    # H1-C: the same baselines (no generator), frozen, on HaluBench FinanceBench and HaluEval.
    hb, hb_feats = reader("llama-3.1-8b", "halubench")
    for target, sub, folder in (("FinanceBench", "FinanceBench", "sealed-test-financebench"),
                                ("HaluEval", "halueval", "sealed-test-halueval")):
        idx = np.flatnonzero((hb["subset"].to_numpy() == sub) & (hb["label"].to_numpy() >= 0))
        sc = {n: models[n].predict_proba(hb_feats[n][idx])[:, 1] for n in READER_BASELINES}
        pr = probe_scores(RESULTS / "h1-regime-c" / folder / "predictions.parquet", "p_raw",
                          hb["example_id"].iloc[idx])
        report("H1-C", target, hb, idx, sc, {"probe": pr}, {"probe": READER_BASELINES})

    # H3b: fitted on the other five generators' training answers, scored on the held-out one.
    for g in sorted(set(gen[train])):
        tr = np.flatnonzero((split == "train") & labelled & (gen != g))
        te = np.flatnonzero((split == "test") & labelled & (gen == g))
        sc = {n: fit(feats[n][tr], y[tr]).predict_proba(feats[n][te])[:, 1]
              for n in READER_BASELINES}
        pr = probe_scores(RESULTS / "h3b-leave-one-generator-out" / g / "predictions.parquet",
                          "p_raw", frame["example_id"].iloc[te])
        report("H3b", g, frame, te, sc, {"probe": pr}, {"probe": READER_BASELINES})

    # H1-B (and the two descriptive sets): out-of-fold on the probe's own outer folds.
    for sub, label in (("DROP", "DROP"), ("covidQA", "CovidQA"), ("pubmedQA", "PubMedQA"),
                       ("FinanceBench", "FinanceBench"), ("halueval", "HaluEval")):
        pool, _ = _training_pool(hb, "test", sub)
        folds = grouped_kfold(hb, 5, 0, rows=pool)
        yh = hb["label"].to_numpy(dtype=np.int64)
        sc = {}
        for n in READER_BASELINES:
            oof = np.full(len(hb), np.nan)
            for fold in folds:
                oof[fold.test] = fit(hb_feats[n][fold.train], yh[fold.train]).predict_proba(
                    hb_feats[n][fold.test])[:, 1]
            sc[n] = oof[pool]
        pr = probe_scores(RESULTS / "h1-regime-b-h3a/fits" / label / "outer_predictions.parquet",
                          "p_raw", hb["example_id"].iloc[pool])
        report("H1-B (in-domain, out-of-fold)", label, hb, pool, sc, {"probe": pr},
               {"probe": READER_BASELINES})


def self_studies() -> None:
    sq, sq_feats = plain("squad_v2-answers-llama-3.1-8b")
    he, he_feats = plain("halueval-answers-llama-3.1-8b")
    ysq = sq["label"].to_numpy(dtype=np.int64)
    train = np.flatnonzero(sq["split"].to_numpy() == "train")
    test = np.flatnonzero(sq["split"].to_numpy() == "test")
    text_models = {n: fit(sq_feats[n][train], ysq[train]) for n in ENDO_BASELINES}

    # Reader baselines for the H5/H3c reader probes, one set per reader model.
    reader_models: dict[str, dict[str, LogisticRegression]] = {}
    reader_test: dict[str, dict[str, np.ndarray]] = {}
    reader_he: dict[str, dict[str, np.ndarray]] = {}
    for tag, model in (("llama", "llama-3.1-8b"), ("qwen", "qwen2.5-7b")):
        f_sq, x_sq = reader(model, "squad_v2-answers-llama-3.1-8b")
        f_he, x_he = reader(model, "halueval-answers-llama-3.1-8b")
        pos_sq = pd.Series(np.arange(len(f_sq)), index=f_sq["example_id"])
        pos_he = pd.Series(np.arange(len(f_he)), index=f_he["example_id"])
        tr = pos_sq.loc[sq["example_id"].iloc[train]].to_numpy()
        te = pos_sq.loc[sq["example_id"].iloc[test]].to_numpy()
        hi = pos_he.loc[he["example_id"]].to_numpy()
        yr = f_sq["label"].to_numpy(dtype=np.int64)
        reader_models[tag] = {n: fit(x_sq[n][tr], yr[tr]) for n in ("logprob", "verbal")}
        reader_test[tag] = {f"{n} ({tag} reader)": reader_models[tag][n].predict_proba(
            x_sq[n][te])[:, 1] for n in ("logprob", "verbal")}
        reader_he[tag] = {f"{n} ({tag} reader)": reader_models[tag][n].predict_proba(
            x_he[n][hi])[:, 1] for n in ("logprob", "verbal")}

    # SQuAD test: H4, H4-early, H5. Probe scores from the H5 comparison (identical answers).
    scores_path = RESULTS / "h5-self-vs-external/comparison/scores.parquet"
    ids = sq["example_id"].iloc[test]
    probes = {p: probe_scores(scores_path, p, ids) for p in ("S_self", "S_early", "R_llama", "R_qwen")}
    base = {n: text_models[n].predict_proba(sq_feats[n][test])[:, 1] for n in ENDO_BASELINES}
    base |= reader_test["llama"] | reader_test["qwen"]
    pairs = {"S_self": ENDO_BASELINES, "S_early": ENDO_BASELINES,
             "R_llama": ENDO_BASELINES + tuple(reader_test["llama"]),
             "R_qwen": ENDO_BASELINES + tuple(reader_test["qwen"])}
    answerable = sq["answerable"].to_numpy()[test].astype(bool)
    for stratum, mask in (("all", np.ones(len(test), bool)), ("answerable", answerable),
                          ("unanswerable", ~answerable)):
        report("H4/H4-early/H5 (SQuAD test)", stratum, sq, test[mask],
               {k: v[mask] for k, v in base.items()}, {k: v[mask] for k, v in probes.items()},
               pairs)

    # H3c: everything frozen from SQuAD, scored on Llama's HaluEval answers.
    he_idx = np.arange(len(he))
    he_scores = RESULTS / "h3c-self-mode-transfer/comparison/scores.parquet"
    probes_he = {p: probe_scores(he_scores, p, he["example_id"])
                 for p in ("S_self", "S_early", "R_llama", "R_qwen")}
    base_he = {n: text_models[n].predict_proba(he_feats[n])[:, 1] for n in ENDO_BASELINES}
    base_he |= reader_he["llama"] | reader_he["qwen"]
    pairs_he = {"S_self": ENDO_BASELINES, "S_early": ENDO_BASELINES,
                "R_llama": ENDO_BASELINES + tuple(reader_he["llama"]),
                "R_qwen": ENDO_BASELINES + tuple(reader_he["qwen"])}
    report("H3c (HaluEval)", "all", he, he_idx, base_he, probes_he, pairs_he)


def main() -> None:
    run = Run("exploratory-confound-baselines",
              {"script": "results/exploratory-confound-baselines/confound_baselines.py",
               "spec": "results/exploratory-confound-baselines/SPEC.md",
               "n_boot": N_BOOT, "seed": SEED})
    ragtruth_studies()
    self_studies()
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "confound_baselines.csv", index=False)
    (OUT / "confound_baselines.json").write_text(
        json.dumps({"status": "exploratory, post hoc; see SPEC.md", "n_boot": N_BOOT,
                    "seed": SEED, "rows": rows}, indent=1),
        encoding="utf-8",
    )
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        log.info("\n%s", table.round(3).to_string(index=False))
    run.copy_record(OUT)


if __name__ == "__main__":
    main()
