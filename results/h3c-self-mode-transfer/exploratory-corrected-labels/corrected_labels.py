"""EXPLORATORY corrected-label check for H3c, exactly as specified in the pre-registration's
``exploratory_corrected_labels_2026-10-20`` note (committed at 8fb5396, before any scoring).

1. Re-grade the 8,457 rule-labelled HaluEval answers with ``daimonion.generation.lenient`` (only
   rule-"hallucinated" answers can change: rule-borderline answers are not in the item set).
2. Re-score the confirmatory run's saved detector scores (no new evaluation, no refit) against the
   corrected labels, computing families A and B exactly as the confirmatory analysis does.
3. Report the labels changed, by direction, and the (circular) agreement with the hand check.

Usage, from the repository root:
    uv run python results/h3c-self-mode-transfer/exploratory-corrected-labels/corrected_labels.py \
        runs/<the h3c compare-detectors run> out.json
"""

import json
import sys
from pathlib import Path

import pandas as pd

from daimonion.data.prepare import processed_path
from daimonion.evaluation.compare import compare_detectors
from daimonion.generation.lenient import lenient_outcome
from daimonion.generation.pipeline import labelled_path

RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
scores = pd.read_parquet(RUN / "scores.parquet")
labelled = pd.read_parquet(labelled_path("llama-3.1-8b", "w8", "halueval")).set_index("example_id")
derived = pd.read_parquet(processed_path(config["dataset"])).set_index("example_id")

items = labelled.loc[scores["example_id"]]
assert (items["label"].to_numpy() == scores["label"].to_numpy()).all()
new_outcome = [
    lenient_outcome(a, json.loads(g), o)
    for a, g, o in zip(items["answer"], items["gold_answers"], items["outcome"], strict=True)
]
changes = pd.Series(
    [f"{o} -> {n}" for o, n in zip(items["outcome"], new_outcome, strict=True) if o != n]
).value_counts()
corrected = pd.Series(
    [{"correct": 0, "hallucinated": 1}.get(o) for o in new_outcome], index=scores["example_id"]
)
keep = corrected.notna().to_numpy()

frame = pd.DataFrame(
    {
        "example_id": scores["example_id"][keep].to_numpy(),
        "label": corrected[keep].astype(int).to_numpy(),
        "group_key": derived.loc[scores["example_id"][keep], "group_key"].to_numpy(),
    }
)
detectors = [c for c in scores.columns if c not in ("example_id", "label")]
series = {d: scores.set_index("example_id")[d].astype(float) for d in detectors}
primary = [tuple(c.split(":", 1)) for c in config["primary"]]
result = compare_detectors(
    frame,
    series,
    primary,
    "all",
    stratify=None,
    family_alpha=0.05,
    n_boot=config["n_boot"],
    versus_chance=tuple(config["versus_chance"]),
)

sheet = Path(labelled_path("llama-3.1-8b", "w8", "halueval")).with_suffix(".handcheck.csv")
check = pd.read_csv(sheet, encoding="utf-8-sig", keep_default_na=False, dtype=str)
check = check[check["outcome"] == "hallucinated"]
lenient_on_check = [
    lenient_outcome(a, json.loads(g), "hallucinated")
    for a, g in zip(check["answer"], check["gold_answers"], strict=True)
]
agree_rules = int((check["human_verdict"].str.strip() == "hallucinated").sum())
agree_lenient = int(
    sum(v.strip() == n for v, n in zip(check["human_verdict"], lenient_on_check, strict=True))
)

report = {
    "status": "EXPLORATORY, post hoc relative to the hand check; specified before any scoring",
    "source_run": str(RUN),
    "n_items_rule_labels": int(len(scores)),
    "n_items_corrected": int(keep.sum()),
    "positives_rule": int(scores["label"].sum()),
    "positives_corrected": int(frame["label"].sum()),
    "changes": {str(k): int(v) for k, v in changes.items()},
    "handcheck_hallucinated_rows": {
        "n": int(len(check)),
        "rules_agree_with_researcher": agree_rules,
        "lenient_agrees_with_researcher": agree_lenient,
        "note": "circular: the lenient rules were derived from these rows",
    },
    "versus_chance": result["versus_chance"],
    "primary": result["primary"],
    "detectors": {
        d: result["strata"]["all"]["detectors"][d] for d in result["strata"]["all"]["detectors"]
    },
}
OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "detectors"}, indent=2))
