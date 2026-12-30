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

