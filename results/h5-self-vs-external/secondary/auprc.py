"""H5 secondary: AUPRC with prevalence per stratum, for every detector (reported, not tested).

Usage, from the repository root:
    uv run python results/h5-self-vs-external/secondary/auprc.py results/h5-self-vs-external/comparison out.json
"""

import json
import sys
from pathlib import Path

import pandas as pd

from daimonion.data.prepare import processed_path
from daimonion.evaluation.metrics import auprc, prevalence

RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
scores = pd.read_parquet(RUN / "scores.parquet")
answerable = pd.read_parquet(processed_path("squad_v2-answers-llama-3.1-8b")).set_index("example_id")
scores["answerable"] = answerable.loc[scores["example_id"], "answerable"].to_numpy()
detectors = [c for c in scores.columns if c not in ("example_id", "label", "answerable")]
strata = {
    "all": scores,
    "answerable=True": scores[scores["answerable"]],
    "answerable=False": scores[~scores["answerable"]],
}
report = {
    name: {
        "n": len(part),
        "prevalence": round(prevalence(part["label"]), 4),
        "auprc": {d: round(auprc(part["label"], part[d]), 4) for d in detectors},
    }
    for name, part in strata.items()
}
OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
