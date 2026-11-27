# Pre-registered secondary analyses reported late (2026-11-26)

These analyses were listed as secondary ("reported, not tested") in their pre-registrations but
had not been reported with their studies. They support no confirmatory claim.

## H1-A: RAGTruth summarisation and data-to-text test answers (`h1_regime_a.yaml`)

Two new sealed evaluations of the frozen H1 probe (`5e660dc3…`), each logged once; records in
[`../h1-regime-a/secondary-subsets/`](../h1-regime-a/secondary-subsets/). Lynx is out of format
on these tasks, as the pre-registration notes.

| Subset (n = 900 each) | Prevalence | Probe AUROC [95%] | Lynx AUROC [95%] | Difference [95%] |
|---|---|---|---|---|
| Summary | 0.227 | 0.845 [0.810, 0.880] | 0.753 [0.707, 0.799] | +0.092 [+0.049, +0.136] |
| Data2txt | 0.643 | 0.858 [0.831, 0.884] | 0.701 [0.665, 0.737] | +0.157 [+0.123, +0.191] |

## The rest, from saved files ([`late_secondaries.py`](late_secondaries.py) → [`late_secondaries.json`](late_secondaries.json))

- **H1-C, Lynx's AUPRC** (`h1_regime_c.yaml`): FinanceBench 0.723 (probe 0.530), HaluEval 0.924
  (probe 0.697); prevalence 0.5 in both.
- **H2, latency against prompt length** (`h2_cost.yaml`): the exogenous probe's latency rises
  steadily with prompt length (Spearman ρ = 0.99; median 0.147 s, 0.162 s, 0.179 s by tertile),
  while Lynx's barely depends on it (ρ = 0.04), because its time is dominated by generating its
  reasoning. In the endogenous pair, the probe's added cost does not depend on prompt length
  (ρ = 0.05, p = 0.37).
- **H2, one-off costs of the H1 probe** (`h2_cost.yaml`): extracting the features of all 17,790
  RAGTruth answers took 49 minutes; fitting the probe (2,526 fits in nested cross-validation) took
  83 minutes; both on the same RTX 5080. Energy was not metered for these runs. Lynx's training cost
  is not estimated.
- **H3c, further contrasts** (`h3c_self_mode_transfer_halueval.yaml`), paired 95% intervals on the
  8,457 HaluEval answers, unadjusted:

  | Contrast | Difference [95%] |
  |---|---|
  | R_llama − R_qwen | +0.036 [+0.012, +0.060] |
  | S_early − S_self | −0.009 [−0.036, +0.019] |
  | S_early − R_llama | −0.045 [−0.070, −0.020] |
  | S_early − R_qwen | −0.009 [−0.037, +0.020] |
  | S_early − B_conf | −0.140 [−0.167, −0.113] |
  | S_early − J_lynx | −0.021 [−0.056, +0.014] |
