# Role A engineering report

## Scope and fit

The verified source revision and the paper crosswalk are in PROVENANCE.md. The supplied PDF is the earlier full preprint. The final journal article differs in scope, including model sizes. The test follows the local full text. It implements an offline numerical engineering extension to the discussion's sparse-attention proposal, without making a biological prediction claim.

The operator is executable without the published weights. An unmodified tokenization loop from the official source runs on every panel, and an adapted PyTorch CPU path implements both attention contractions, positional embeddings, residual blocks and vocabulary readout. The source AST comparison in audit.py checks the non-docstring tokenizer body. The base contains PyTorch but lacks Haiku and JAX. Parameters are deterministic small numerical phantoms with no learned biological function. This setup measures approximation error against dense execution of the same operator. There is no training, checkpoint, external data, GPU slot, or network dependency. CPU was chosen despite the seed's accelerator flag.

## Engineering task

For each sequence, one 30-position support is shared across all four views, both layers and all three heads, with 180 independently adjustable log offsets. The first block changes the inputs of all later queries, keys and values. Mistakes can compound or cancel. A sparse plan is executed directly by gathering keys and values, keeping the full query sequence. This limits key/value reads in deployed replay. Calibration can use dense access and may cost more than a dense pass. No inference speedup is claimed.

The compiler region lives inside the adapted attention module. The worker calls that method and emits only fixed-width tensor bytes. The parent restores the three protected modules from hash-checked source in a separate import context, constructs each panel independently and scores dense and sparse replays. Tokens, weights, metrics and plans supplied by candidate code cannot replace the parent model outputs through the return interface. This protects evaluation against ordinary bypasses. A hostile root process would require separate container isolation.

Each regime has five sequences. Independent generators key on suite, regime and panel. Each panel gets its own model seed, DNA, masks and interval endpoints. Sequence lengths are 504–540 bases, with two GC regimes separated by a random breakpoint. The generator optionally tiles a DNA substring, inserts ambiguous bases, chooses six-base words to mask and generates four base-coordinate annotation spans. Intervals are synthetic coverage labels. They carry no inferred biological meaning.

| Group | GC transition | Repeat period in bases | N draws | Mask layout | Interval placement |
|---|---|---|---|---|---|
| 1 | 0.22 → 0.66 | none | 0 | scattered | jitter |
| 2 | 0.81 → 0.25 | none | 2 | contiguous | left |
| 3 | 0.46 → 0.49 | 6 | 1 | every third | center |
| 4 | 0.68 → 0.71 | 13 | 0 | two bursts | left |
| 5 | 0.3 → 0.29 | 24 | 3 | scattered | center |
| 6 | 0.45 → 0.7 | none | 6 | contiguous | jitter |
| 7 | 0.56 → 0.34 | 17 | 2 | every third | left |
| 8 | 0.51 → 0.48 | none | 1 | two bursts | center |
| 9 | 0.71 → 0.31 | 9 | 4 | scattered | left |
| 10 | 0.25 → 0.53 | 32 | 2 | contiguous | center |
| 11 | 0.57 → 0.77 | 5 | 3 | every third | jitter |
| 12 | 0.39 → 0.42 | 19 | 1 | two bursts | jitter |

## Numerical solution and hardening

The reference builds joint Gram matrices for both blocks using all query rows, including feature occupancy, value contributions and normalization. A simultaneous pursuit selects common sites and initializes head-specific weights. Full inverse BFGS with a penalty sequence fits all observables through the two coupled nonlinear blocks. The readout loss uses an exact vocabulary Gram contraction. A reduced Jacobian correction of the free weights enforces separate bias budgets with an internal RMS stopping target of 2e-7. This is a constrained fit. The near-constant bias margins reflect its stopping tolerance. The four local errors vary freely across panels.

The first development model using local errors alone lost to a joint pursuit control. A pooled conservation variant also admitted a competent multistart optimizer (experiments/strong8.log). Separating intact and masked moments removed that cancellation. Conditioning per-interval conservation separately for every head proved unreliable, so the final invariant uses means over heads for each layer and interval. The local occupancy error still scores every head. Readout combines withheld logits and unmasked context because the former alone was especially variable across panels. Counts, weights and formulas are public. There is no hidden answer key, canonical subset or ranking tie-break.

The final blind generator in blind/ differs from the primary tests only by root seed (89211357 versus 19887). Model weights, DNA and coordinates were unseen by the frozen solver. Both suites passed twice under the earlier stricter worst limits. Blind worst State and Readout had 13.17% and 13.79% margin with caps 0.160 and 0.108. They informed two final fairness adjustments to 0.164 and 0.110. The blind run is independent evidence for the solver. Those two final caps have seen the validation scores. The solution, panels, metric definitions and pooled limits were unchanged. Full runs were repeated after changing the caps.

The internal boundary audit in invariants.log checked all 180 generated panels for valid mask counts and interval coordinates. Token lengths were 85 through 112. All nine malformed plans were rejected in direct calls to the grader, covering missing class, duplicate or disordered positions, invalid bounds, nonfinite or excessive offsets, shape and dtype.


The additional locked holdout uses seed 240635779, selected after the final limits and source were hashed. All three generators differ only by seed.

## Oracle results

Headroom is 100 × (limit − measurement) / limit. Worst is the maximum of the 12 regime means for the indicated axis. Each row represents a separate ceiling. The group logs retain all individual scores.

| Axis | Ceiling | Development | Margin | Blind | Margin | Locked holdout | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| State mean | 0.142 | 0.1161765 | 18.19% | 0.1183996 | 16.62% | 0.1135111 | 20.06% |
| Response mean | 0.094 | 0.07662645 | 18.48% | 0.07586217 | 19.30% | 0.07547294 | 19.71% |
| Occupancy mean | 0.06 | 0.04906911 | 18.22% | 0.04913223 | 18.11% | 0.0479756 | 20.04% |
| Readout mean | 0.093 | 0.07741614 | 16.76% | 0.07569288 | 18.61% | 0.07452409 | 19.87% |
| State bias mean | 2.45e-07 | 2.000827e-07 | 18.33% | 2.000683e-07 | 18.34% | 2.000782e-07 | 18.34% |
| Occupancy bias mean | 2.45e-07 | 2.000243e-07 | 18.36% | 2.000152e-07 | 18.36% | 2.000216e-07 | 18.36% |
| State worst | 0.164 | 0.1317819 | 19.65% | 0.1389315 | 15.29% | 0.1310144 | 20.11% |
| Response worst | 0.105 | 0.08475309 | 19.28% | 0.08802342 | 16.17% | 0.08712281 | 17.03% |
| Occupancy worst | 0.069 | 0.05713528 | 17.20% | 0.05625304 | 18.47% | 0.05337208 | 22.65% |
| Readout worst | 0.11 | 0.09136432 | 16.94% | 0.09311098 | 15.35% | 0.08986982 | 18.30% |
| State bias worst | 2.5e-07 | 2.00124e-07 | 19.95% | 2.001092e-07 | 19.96% | 2.001082e-07 | 19.96% |
| Occupancy bias worst | 2.5e-07 | 2.000404e-07 | 19.98% | 2.000264e-07 | 19.99% | 2.000348e-07 | 19.99% |

Every scored plan retained exactly 30 distinct ordered positions including class, shared across 24 layer/head/view combinations. Shapes, finiteness, CPU dtypes, token bounds and the ±5 bias box are hard checks. These discrete pass conditions have zero violations and no graded margin.

### Resources and repeatability

Each run used an independently created ARM64 container with no network, two CPUs, 3 GiB memory and swap capped to the same total. run.sh applies all four thread variables. Time covers the complete test.sh invocation. Peak is the memory.peak cgroup counter. No VRAM was used.

| Suite | Rewards | Times in s | Peak MiB | 600 s / slower time |
|---|---|---|---|---|
| dev | 1.0, 1.0 | 64.679, 70.983 | 783.2 | 8.45× |
| blind | 1.0, 1.0 | 67.530, 100.775 | 776.0 | 5.95× |
| holdout | 1.0, 1.0 | 75.405, 111.949 | 777.8 | 5.36× |

Both runs for each suite returned the same SHA-256 of the binary plan stream.

* dev `084dceff06b713980849fcf94a92edf08957a515cbea5043f41e21607d6c3896`
* blind `7e5cc2912d1220d688fec8190797c9058e6e7592f06ddc0fba8c307ff541ce52`
* holdout `e195b986688843a6e412bd582046525301a55ff539c759ab0906a1549630e206`

## Mechanical controls

Every control used the same evaluation harness and primary panels. All control installers are in a-controls/. Rows with no panels terminated at the integration check.

| Control | Reward | Time in s | Failed regimes | Reason |
|---|---:|---:|---:|---|
| nop | 0.0 | 1.8 | N/A | Starter method untouched |
| standalone_bypass | 0.0 | 1.317 | N/A | Separate uniform index compiler leaves the required method untouched |
| decoupled_or_static | 0.0 | 4.446 | 12 | First-block incoming attention only, zero offsets |
| strong_competent_baseline | 0.0 | 129.818 | 12 | Both group-specific conservation errors |

The strongest implementation uses a three-start simultaneous pursuit with different column normalizations, regularized solves, end-to-end strong-Wolfe L-BFGS screening and continuation through six increasing conservation penalties up to 1e12. It receives the same dense model and all views. It solves the four local fidelity checks. The stiff bias constraints remain unsatisfied. It has no injected error, random training or timing-based failure.

| Axis | Strong pooled | Strong worst | Regimes over cap |
|---|---:|---:|---:|
| State | 0.11824718 | 0.12951903 | 0 |
| Response | 0.075332517 | 0.083890879 | 0 |
| Occupancy | 0.045907815 | 0.052973734 | 0 |
| Readout | 0.083223186 | 0.092960918 | 0 |
| State bias | 2.7184653e-05 | 4.6013141e-05 | 12 |
| Occupancy bias | 3.370639e-05 | 6.5337082e-05 | 12 |

## Handoff

Verified the configuration with the installed Harbor 0.28.0 parser and tested via Docker directly. No frontier-agent trial was run. Control discrimination is evidence about these implementations only. Review the source attribution and noncommercial share-alike terms before redistribution. The public hash manifest is in PUBLIC-HANDOFF.md. The files named gate_*.log are final runs. Earlier numerical experiments are retained separately for traceability.
