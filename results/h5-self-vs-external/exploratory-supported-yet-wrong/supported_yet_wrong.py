"""EXPLORATORY (post hoc): are Lynx's misses on SQuAD 'supported yet wrong' answers?

Question: Lynx judges whether an answer is supported by the document; the H5 labels record whether
it is correct. A wrong answer copied verbatim from the passage is supported but wrong. If that
construct difference explains Lynx's weakness in H5, then among hallucinated answers Lynx should:
  (1) mostly PASS the verbatim-span ones, at about the rate it passes correct answers, and
  (2) separate correct answers from verbatim-span hallucinations near chance, but separate them
      from non-span hallucinations well,
while the probes (trained on the correctness labels) should depend much less on span status.

Definition fixed before looking: an answer is a *passage span* if its normalised text (the grader's
own normalise_answer) occurs in the normalised passage on word boundaries. Abstentions are never
spans. Data: the H5 sealed-test scores (11,630 labelled test answers), Lynx's saved judgements; no
model is run. Groups for the bootstrap: Wikipedia article. Writes one JSON file.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from daimonion.evaluation.metrics import auroc
from daimonion.evaluation.stats import grouped_bootstrap
from daimonion.generation.grade import is_abstention, normalise_answer

ROOT = Path(r"C:\Users\tomgw\dev\daimonion")
OUT = Path(sys.argv[1])
DETECTORS = ["J_lynx", "S_self", "R_llama", "R_qwen"]

answers = pd.read_parquet(ROOT / "data/self/llama-3.1-8b-w8/squad_v2.parquet")
answers = answers[answers["split"] == "test"]
scores = pd.read_parquet(ROOT / "runs/20261014-074948-h5-squad_v2-answers-llama-3.1-8b/scores.parquet")
lynx_dir = ROOT / "data/baselines/lynx-8b-w8/squad_v2-answers-llama-3.1-8b-test"
lynx = pd.concat(
    [pd.read_parquet(p, columns=["example_id", "verdict"]) for p in sorted(lynx_dir.glob("chunk_*.parquet"))]
)
frame = scores.merge(answers[["example_id", "context", "answer", "answerable", "group_key"]], on="example_id")
frame = frame.merge(lynx, on="example_id", how="left")
assert len(frame) == len(scores) == 11630, len(frame)
assert frame["verdict"].notna().all()


def is_span(answer: str, context: str) -> bool:
    if is_abstention(answer):
        return False
    a = normalise_answer(answer)
    return bool(a) and f" {a} " in f" {normalise_answer(context)} "


frame["span"] = [is_span(a, c) for a, c in zip(frame["answer"], frame["context"], strict=True)]
frame["lynx_fail"] = frame["verdict"].str.upper().eq("FAIL")


def interval(y: np.ndarray, s: np.ndarray, g: np.ndarray) -> dict[str, float]:
    ci = grouped_bootstrap(auroc, y, s, g, n_boot=2000, seed=0)
    return {"auroc": round(auroc(y, s), 4), "ci95": [round(ci.low, 4), round(ci.high, 4)]}


report: dict[str, object] = {
    "status": "EXPLORATORY, post hoc; H5 sealed-test answers already seen; descriptive only",
    "definition": "passage span = normalised answer occurs in the normalised passage on word boundaries",
    "strata": {},
}
for name, answerable in (("answerable", True), ("unanswerable", False)):
    sub = frame[frame["answerable"] == answerable]
    correct = sub[sub["label"] == 0]
    groups = {
        "correct": correct,
        "hallucinated_span": sub[(sub["label"] == 1) & sub["span"]],
        "hallucinated_not_span": sub[(sub["label"] == 1) & ~sub["span"]],
    }
    counts = {
        k: {
            "n": len(v),
            "share_span": round(float(v["span"].mean()), 4) if len(v) else None,
            "lynx_fail_rate": round(float(v["lynx_fail"].mean()), 4) if len(v) else None,
            "lynx_mean_p_fail": round(float(v["J_lynx"].mean()), 4) if len(v) else None,
        }
        for k, v in groups.items()
    }
    separation = {}
    for kind in ("hallucinated_span", "hallucinated_not_span"):
        if len(groups[kind]) < 10:
            continue
        pair = pd.concat([correct, groups[kind]])
        y, g = pair["label"].to_numpy(), pair["group_key"].to_numpy()
        separation[f"correct_vs_{kind}"] = {d: interval(y, pair[d].to_numpy(), g) for d in DETECTORS}
    report["strata"][name] = {"groups": counts, "auroc": separation}

OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
