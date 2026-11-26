# H2: the cost of detection (probes against Lynx-8B), with H2-parity at full precision

**Question.** Is detecting a hallucination with a hidden-state probe cheaper than judging the same
answer with Lynx-8B, in latency and in energy per answer, on the same GPU and the same inputs? By
how much?

Two pre-registered studies answer it.

- **H2** measured every arm at w8, the precision of every detection result. It was pre-registered
  in [`configs/preregistration/h2_cost.yaml`](../../configs/preregistration/h2_cost.yaml),
  committed at `73e6494` (2026-10-20) before any measurement. It has three amendments, all made
  before any measurement used here: the measurement procedure (`ec50aaa`), the contamination rule
  (`b3b78a7`) and the memory cap (`bc5b785`).
- **H2-parity** repeated the comparison at bfloat16, after H2 showed that w8 favours the probes. It
  was pre-registered in
  [`configs/preregistration/h2p_cost_parity.yaml`](../../configs/preregistration/h2p_cost_parity.yaml),
  committed at `961b785` (2026-10-28) before any parity measurement. A note at `a21c1d6` records
  the discarded first launch; no rule changed.

**The bf16 figures are the ones to lead with.** H2's w8 figures stand as measured, but they
overstate the probes' latency advantage by about half.

## Design

### The arms

| Arm | What is timed, from text input to score | Items |
|---|---|---|
| **E**, exogenous probe | Llama-3.1-8B reads the item (reader-evaluative-v1); the frozen H1 probe (`5e660dc32f47b7e0`, final / L19) scores it. Primary: all 32 layers. Secondary: the pass stopped after layer 19 | 300 RAGTruth test QA items, stratified by prompt-length tertile |
| **J**, Lynx-8B | Model-card prompt, greedy, at most 600 new tokens, P(FAIL) at the verdict step, then parsing | The same 300 RAGTruth items |
| **N**, endogenous probe | Llama answers a SQuAD question with and without the frozen H4 probe (`1ed0d3095ae408c0`, answer_mean / L15) on a forward hook; the arm's cost is the difference | 300 SQuAD 2.0 validation questions, stratified by answerability |
| **J** on N's answers | Lynx judging those same generated answers: the alternative to probing during generation is to generate and then judge | The same 300 SQuAD answers |

### How H2 measured (w8)

- **Repeats and order:** five repeats per arm, in blocks ordered E J J E E J J E E J, to balance
  drift in temperature and clock speed.
- **Latency:** at batch size one, per item, with CUDA synchronised before the clock is read.
- **Energy:** from the GPU's cumulative energy counter, net of idle power measured before each
  block, at each arm's most efficient batch size (batch sizes 1 to 32).
- **Rules:** warm-up items were discarded and every block lasted at least 10 s. A block was flagged
  and repeated if idle utilisation before or after it exceeded 20%. An allocator cap stopped GPU
  memory spilling into system memory.

### How H2-parity measured (bf16)

- **Shortened models.** An 8B model's bf16 weights do not fit the 16 GB GPU with room to run, so
  copies of each model were timed keeping their first 8, 16 and 24 decoder layers. Each item's
  32-layer cost was predicted from a straight line through the three depths.
- **Same work as the full model.** Lynx and the generation arm produced exactly as many tokens per
  item as in H2.
- **Validation.** The same prediction made from w8 copies had to agree with H2's measured 32-layer
  w8 latency to within 10%. The depth-16 cost predicted from depths 8 and 24 had to lie within 5% of
  the measured one.
- **Scope.** 60 of H2's items per pair, at batch size one only, in three repeats with the order
  reversed on alternate repeats.

### Decision rule (both studies)

Each probe arm is supported if two conditions both hold:

- the one-sided 97.5% upper bound of its latency ratio to Lynx is below 1 (Bonferroni across the
  two arms);
- its largest per-repeat energy ratio is below 1.

The latency ratio is the ratio of median per-answer times over the same answers, with a bootstrap
over answers (5,000 resamples, seed 0).

## Result

### Measurement integrity

| Check | H2 (20 arm-blocks) | H2-parity (66 blocks) |
|---|---|---|
| Blocks flagged as contaminated | 0 | 0 |
| Highest idle GPU utilisation before or after a block | 6.6% | 5.4% |
| Largest rise in shared (system) GPU memory | 0.06 GB | 0.08 GB |
| Mean SM clock across blocks | 2,912–2,928 MHz | 2,877–2,946 MHz |
| Highest temperature | 63 °C | 63 °C |

**H2-parity validation (fixed in advance)**

| Check | Limit | Exogenous pair | Endogenous pair |
|---|---|---|---|
| w8 prediction against H2's measured w8 latency | ≤ 10% | Lynx 1.3%, probe 1.2% | Lynx 0.3% |
| Linearity (depth 16 predicted from 8 and 24): bf16 | ≤ 5% | Lynx 1.5%, probe 0.6% | Lynx 2.7% |
| Linearity: w8 | ≤ 5% | Lynx 0.3%, probe 0.4% | Lynx 0.3% |

Both checks passed, so the bf16 predictions count as a parity result.

### Primary

| Arm | Measure | H2 (w8) | **H2-parity (bf16)** |
|---|---|---|---|
| E, exogenous probe (all 32 layers) | Latency, % of Lynx [95% CI] | 0.91% [0.84, 0.96] | **1.90%** [1.61, 2.16] |
| | Energy, % of Lynx (range over repeats) | 5.2% (5.16–5.37), best batch size | **3.6%** (3.58–3.65), batch size one |
| N, endogenous probe (added cost) | Latency, % of Lynx [95% CI] | 0.003% [−0.002, 0.008] | **0.006%** [−0.024, 0.061] |
| | Energy, % of Lynx (range over repeats) | 0.045% (0.016–0.074) | **−0.11%** (−0.26 to +0.09) |
| | Added latency, % of generation itself | 0.08% [−0.05, 0.21] | **0.13%** [−0.51, 1.33] |
| **Decision** | | **Supported, both arms** | **Supported, both arms** |

Every upper bound and every worst-repeat energy ratio lies far below 1.

### Absolute costs (medians per answer, batch size one)

| | H2 (w8) | H2-parity (bf16) |
|---|---|---|
| Lynx on RAGTruth items | 17.8 s | 5.1 s |
| Lynx on SQuAD answers | 12.4 s | 3.6 s |
| Lynx per generated token | 0.091 s | 0.028 s |
| E, exogenous probe | 0.163 s | 0.097 s |
| N, added by the probe | 0.4 ms | 0.2 ms |

### The w8 penalty (secondary)

The w8 penalty is w8 time divided by bf16 time at the same depth:

| Depth | Lynx (RAGTruth) | E | Lynx (SQuAD) | Plain generation (N) |
|---|---|---|---|---|
| 8 | 2.75× | 1.65× | 2.81× | — |
| 16 | 3.05× | 1.68× | 3.23× | 2.88× |
| 24 | 3.21× | 1.70× | 3.39× | 3.05× |

### Other secondaries from H2 (w8)

- **Stopping the reader after layer 19.** E's latency falls to 0.55% of Lynx's [0.50, 0.58] and
  its energy to 3.1%. H2-parity did not measure this variant.
- **Throughput.** At batch size 32, Lynx judged 0.42 RAGTruth items per second and E scored 10.2.
- **Peak memory.** At most 11.4 GB for any arm.

## Reading

1. **Both probes are cheaper than Lynx at either precision**, and by a wide margin. The direction
   of H2 is robust.
2. **w8 inflated the exogenous probe's latency advantage by about two.** w8 dequantises every
   weight on every forward pass. Lynx makes one pass per generated token (about 140–200 tokens per
   answer here), while the probe makes one pass per answer. So w8 slowed Lynx about 3× but the
   probe only about 1.7×. At full precision the exogenous probe costs about 2% of Lynx's latency,
   not 1%: roughly a fiftyfold saving rather than a hundredfold.
3. **The energy figures are not like for like across the studies.** H2's 5.2% compares each method
   at its most efficient batch size. H2-parity measured batch size one only, as pre-registered, so
   its 3.6% is not an improvement on 5.2%. Like for like at batch size one, the exogenous probe's
   energy share rose from 1.1% at w8 (41.6 J against 3,753 J per answer) to 3.6% at bf16. That is
   the same direction of bias as latency. No bf16 figure exists for batched use.
4. **The endogenous probe's added cost cannot be told apart from zero.** At bf16 the two measured
   depths gave −2.5 ms and +3.2 ms per answer, and the mean energy ratio is slightly negative.
   These are timing noise around an overhead too small to resolve. The honest bound is "at most
   about 1% of generation, and well under 0.1% of Lynx".
5. **What the comparison does not show.** Both studies measure this research software (PyTorch and
   Hugging Face generation, no fused or compiled kernels) on one consumer GPU. Dedicated serving
   software would speed up every arm, and probably Lynx's batched generation most. The claim is
   "at equal precision, in the same software, on this hardware", as fixed in advance.

## Files

| Path | Contents |
|---|---|
| `h2/analysis/` | `analysis.json` (ratios, intervals, decisions), `throughput.csv` (every arm, variant and batch size: items per second, net energy per item, memory, power, clock, temperature) and the run record |
| `h2/parts/` | Per-block records (`*.blocks.parquet`: timing, energy, idle readings, contamination and memory fields) and per-item latencies (`*.items.parquet`) for all 20 arm-blocks. The 100 ms telemetry traces stay in the run directory because of their size |
| `h2-parity/analysis/` | `analysis.json`: bf16 and w8 latencies, the w8 penalty per depth, the ratios with intervals, validation and decisions |
| `h2-parity/parts/` | Per-block and per-item records for all 66 blocks, and the run's `config.json`, which lists the measured items |

Each folder's `SOURCE` names the run directory it was copied from. These files contain example
ids, timings and energy readings only, and no dataset text.

## Provenance

| Item | Value |
|---|---|
| H2 pre-registration and amendments | `73e6494`, `ec50aaa`, `b3b78a7`, `bc5b785` (2026-10-20) |
| H2 measurement | `runs/20261020-223210-bench-both`, 2026-10-20 22:32 to 2026-10-22 00:53, at `bc5b785` |
| H2 analysis | `runs/20261022-005413-bench-analysis`, at `bc5b785` |
| H2-parity pre-registration | `961b785` (2026-10-28); first-launch note `a21c1d6` |
| H2-parity measurement | `runs/20261028-170815-bench-parity-both`, started 2026-10-28 at `a21c1d6`; the session ended after 57 of 66 blocks, and the run resumed and finished on 2026-11-01 (22:48), at the same commit |
| H2-parity analysis | `runs/20261101-224927-bench-parity-analysis`, at `a21c1d6` |
| Discarded | The first parity launch, `runs/20261028-170451-bench-parity-both`: two blocks, then out of memory (see the note at `a21c1d6`). Not used |
| Hardware and software | NVIDIA RTX 5080 (16 GB), Windows 11, PyTorch 2.14 (CUDA 13.0), Transformers 5.17 |
| Models | Llama-3.1-8B-Instruct @ `0e9e39f2…`, Lynx-8B @ `5523f869…` |

Every run's `git.json` reports `"dirty": true`. The only uncommitted change was the researcher's
metadata edits to `pyproject.toml`.

## Reproduce

```bash
uv run daimonion bench run --pair both
uv run daimonion bench analyse --run runs/<bench-both run>
uv run daimonion bench parity --h2-run runs/<bench-both run> --pair both
uv run daimonion bench parity-analyse --run runs/<bench-parity run> --h2-run runs/<bench-both run>
```

An interrupted run continues with `--resume runs/<run>`: finished blocks are kept, and a block
interrupted part-way is measured again in full.
