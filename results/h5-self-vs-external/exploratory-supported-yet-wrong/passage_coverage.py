"""Follow-up, added AFTER seeing the span result: how much of each non-span answer comes from the passage?"""
import json, sys
from pathlib import Path
import pandas as pd
from daimonion.generation.grade import is_abstention, normalise_answer
ROOT = Path(r"C:\Users\tomgw\dev\daimonion")
a = pd.read_parquet(ROOT / "data/self/llama-3.1-8b-w8/squad_v2.parquet")
a = a[(a["split"] == "test") & a["label"].notna()]
def coverage(ans, ctx):
    if is_abstention(ans): return None
    t = normalise_answer(ans).split(); c = set(normalise_answer(ctx).split())
    return sum(w in c for w in t) / len(t) if t else None
def span(ans, ctx):
    n = normalise_answer(ans); return (not is_abstention(ans)) and bool(n) and f" {n} " in f" {normalise_answer(ctx)} "
a["coverage"] = [coverage(x, y) for x, y in zip(a["answer"], a["context"])]
a["span"] = [span(x, y) for x, y in zip(a["answer"], a["context"])]
out = {}
for answerable in (True, False):
    h = a[(a["answerable"] == answerable) & (a["label"] == 1) & ~a["span"] & a["coverage"].notna()]
    out["answerable" if answerable else "unanswerable"] = {
        "n_non_span_hallucinated": len(h),
        "median_coverage": round(float(h["coverage"].median()), 3),
        "share_coverage_ge_0.8": round(float((h["coverage"] >= 0.8).mean()), 3),
        "share_coverage_1.0": round(float((h["coverage"] == 1.0).mean()), 3),
    }
Path(sys.argv[1]).write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))
