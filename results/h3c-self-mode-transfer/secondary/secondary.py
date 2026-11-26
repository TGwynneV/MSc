"""H3c secondary analyses, as listed in the pre-registration (reported, not tested).

- each detector's AUROC (95% interval) and AUPRC, with prevalence;
- the transfer cost and retained share of the frozen endogenous probes against in-domain references
  fitted within HaluEval by nested CV (all positions for S_self, pre_answer only for S_early);
- the change in each detector's AUROC from SQuAD (answerable questions, H4/H5) to HaluEval;
- the pre-specified passage-span breakdown (definition as in the H5 exploratory analysis).

Usage, from the repository root:
    uv run python results/h3c-self-mode-transfer/secondary/secondary.py \
        <h3c compare-detectors run> <reference fit run, all positions> \
        <reference fit run, pre_answer> <H5 comparison run> out.json
"""

import json
import sys
from pathlib import Path

import pandas as pd

from daimonion.data.prepare import processed_path
from daimonion.evaluation.metrics import auprc, auroc, prevalence
from daimonion.evaluation.stats import grouped_bootstrap, paired_grouped_bootstrap
from daimonion.generation.grade import is_abstention, normalise_answer

RUN, REF_ALL, REF_PRE, H5, OUT = (Path(a) for a in sys.argv[1:6])
N_BOOT = 5000
config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
scores = pd.read_parquet(RUN / "scores.parquet")
derived = pd.read_parquet(processed_path(config["dataset"])).set_index("example_id")
items = derived.loc[scores["example_id"]]
y = scores["label"].to_numpy()
groups = items["group_key"].to_numpy()
detectors = [c for c in scores.columns if c not in ("example_id", "label")]


def interval(score):
    ci = grouped_bootstrap(auroc, y, score, groups, n_boot=N_BOOT, seed=0)
    return [round(ci.estimate, 4), round(ci.low, 4), round(ci.high, 4)]


per_detector = {
    d: {
        "auroc_ci95": interval(scores[d].to_numpy()),
        "auprc": round(auprc(y, scores[d].to_numpy()), 4),
    }
    for d in detectors
}

# Transfer cost and retained share against the in-domain references (outer out-of-fold scores).
reference = {}
for name, frozen, run in (("S_self", "S_self", REF_ALL), ("S_early", "S_early", REF_PRE)):
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    outer = pd.read_parquet(run / "outer_predictions.parquet").set_index("example_id")
    ref = outer.loc[scores["example_id"], "p_raw"].to_numpy()
    assert (outer.loc[scores["example_id"], "label"].to_numpy() == y).all()
    cost = paired_grouped_bootstrap(
        auroc, y, scores[frozen].to_numpy(), ref, groups, n_boot=N_BOOT, seed=0
    )
    ref_auroc = auroc(y, ref)
    frozen_auroc = auroc(y, scores[frozen].to_numpy())
    reference[name] = {
        "reference_selected": result["final"],
        "reference_auroc": round(ref_auroc, 4),
        "frozen_auroc": round(frozen_auroc, 4),
        "cost_of_transfer": [round(cost.estimate, 4), round(cost.low, 4), round(cost.high, 4)],
        "retained_share": round((frozen_auroc - 0.5) / (ref_auroc - 0.5), 3),
    }

# The change from SQuAD (answerable questions) to HaluEval.
h5 = json.loads((H5 / "comparison.json").read_text(encoding="utf-8"))
squad = {d: v["auroc"] for d, v in h5["strata"]["answerable=True"]["detectors"].items()}
squad["B_conf"] = 0.801  # H4 output-confidence baseline, answerable SQuAD test questions
change = {
    d: {"squad_answerable": round(squad[d], 3), "halueval": per_detector[d]["auroc_ci95"][0]}
    for d in detectors
    if d in squad
}


# Passage-span breakdown (pre-specified secondary analysis).
def is_span(answer: str, context: str) -> bool:
    if is_abstention(answer):
        return False
    a = normalise_answer(answer)
    return bool(a) and f" {a} " in f" {normalise_answer(context)} "


span = pd.Series(
    [is_span(a, c) for a, c in zip(items["answer"], items["context"], strict=True)],
    index=scores.index,
)
lynx_fail = scores["J_lynx"] > 0.5
groups_by_kind = {
    "correct": scores["label"] == 0,
    "hallucinated_span": (scores["label"] == 1) & span,
    "hallucinated_not_span": (scores["label"] == 1) & ~span,
}
span_table = {
    k: {
        "n": int(m.sum()),
        "lynx_fail_rate": round(float(lynx_fail[m].mean()), 4),
        "lynx_mean_p_fail": round(float(scores.loc[m, "J_lynx"].mean()), 4),
    }
    for k, m in groups_by_kind.items()
}
span_auroc = {}
for kind in ("hallucinated_span", "hallucinated_not_span"):
    m = (groups_by_kind["correct"] | groups_by_kind[kind]).to_numpy()
    span_auroc[f"correct_vs_{kind}"] = {}
    for d in detectors:
        ci = grouped_bootstrap(auroc, y[m], scores[d].to_numpy()[m], groups[m], n_boot=2000, seed=0)
        span_auroc[f"correct_vs_{kind}"][d] = [
            round(ci.estimate, 4),
            round(ci.low, 4),
            round(ci.high, 4),
        ]

report = {
    "n": int(len(y)),
    "prevalence": round(prevalence(y), 4),
    "per_detector": per_detector,
    "reference": reference,
    "squad_to_halueval": change,
    "span_breakdown": {"groups": span_table, "auroc": span_auroc},
}
OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
