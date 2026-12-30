# Partial-panel reconstruction

## Entry point

The caller invokes `panel.run(seed, genes, assay)` in `/workspace` under `torch.no_grad()`. It constructs one calibrated panel per call and dispatches to

```python
Decoder.reconstruct(self, head, latent, genes, assay) -> (weights, fraction)
```

Change this method in `nnets.py`. Preserve the file byte for byte up to the indentation before `def reconstruct`. Put any extra imports inside the method or new local Python modules. Keep `layers.py`, `counts.py`, `panel.py` and the rest of the distribution unchanged. Use the actual frozen `self.forward` and `head.forward` for the supplied latent exemplars and gene queries in every call. The evaluator checks their execution and uses the frozen calibration independently in scoring. Do not mutate inputs or parameters, patch the runtime, inspect the evaluator or use external or cross-call state. Only the current input is evidence. The calibration seed identifies model weights and carries no information about cellular labels.

## Assay coordinates and units

All tensors are dense CPU tensors. Integer means torch.int64 and real means torch.float64. Each call presents a complete field with N cells, G = 96 genes and K = 15 reference states.

* `latent` is real [15,12,32]. State index k = 3l + r has lineage l in 0..4 and response r in 0..2. Response 0 means resting. Responses 1 and 2 are distinct active programs. The tokens are internal decoder coordinates.
* `genes` is integer [G], a permutation of 1..96. Entry j identifies column j of every gene-indexed input. There are no padding tokens. ID 0 is unused. `panel.profiles(self, head, latent, genes)` returns real [K,G] clean expression proportions P and inverse dispersions theta in this order. Each P row sums to one over all G genes. Theta is positive and shared across the states of a gene.
* `assay` is a dict. Its keys follow.

| Key | Type | Meaning |
|---|---|---|
| counts | integer [N,G] | Raw molecule counts. Each column is either entirely -1 (unmeasured) or entirely nonnegative. Zero is an observed count. At least one column of each kind occurs. |
| depth | real [N] | Positive expected whole-panel molecules per cell before gene-dependent capture. There may be several depth settings in one field. |
| ambient | real [G] | Known whole-panel extracellular proportions before capture, nonnegative and summing to one. |
| spike | integer [G] | Nonnegative independent calibration counts, including for the unmeasured genes. |
| exposure | Python float | Positive expected spike count per gene at unit efficiency. |
| paths | integer [3,B,L] | B open tracks of length L per channel, BL = N. Each channel flattened is a permutation of 0..N-1, indexing rows of counts. |

Within each track the adjacent pairs are positions j and j+1 for 0 ≤ j < L−1. Tracks do not wrap, connect to the next row or have any padding. Channel 0 follows tissue tracks of lineage persistence. Channel 1 follows tracks of response persistence. Channel 2 follows collection order within runs of similar ambient load. The three partitions need not agree. Cell row order has no spatial meaning. There are no other edges, clocks or history limits. Inference is offline, so either direction and all cells in the field are available. Graded fields have N ≤ 12288, 2 ≤ L ≤ 128.

## Measurement and targets

Each cell has one unknown state and one continuous ambient fraction in [0,1]. The clean proportions are the corresponding full row of P. A fraction of the pre-capture library is replaced by extracellular material in the supplied proportions. For example, a fraction of 0.2 leaves 80% of the clean composition and contributes 20% ambient. Depth scales this mixture to expected counts. One unknown positive multiplicative efficiency per gene applies throughout the field after mixing. Efficiencies fluctuate around unity on a log scale. There is no renormalization after capture or masking. Conditional on these quantities, measured entries are independent negative-binomial counts with variance equal to their mean plus the squared mean divided by theta. Spike counts are independent Poisson observations with expectation equal to exposure times the same gene efficiency.

State frequencies, lengths of persistent regions, technical bias and ambient load vary between fields. A track can include abrupt changes, short regions and long plateaus. Adjacent cells can differ even within a region of similar ambient load. The extracellular signature can resemble a genuine cellular program. No class balance or fixed transition law is guaranteed. Regions can start and end at the track limits.

Return a pair of finite real tensors, in input cell order.

* `weights` [N,15] gives joint state probabilities. Each value must be in [0,1], each row sum within 1e-7 of one.
* `fraction` [N] estimates the pre-capture ambient fraction of each cell in [0,1].

Outputs must be deterministic and invariant to jointly permuting gene IDs and all gene columns, to maximum absolute difference 1e-6 on each tensor. No hard calls or rounding. Equal probabilities are permitted. The evaluator compares the returned values directly. A failed execution, integrity, shape, type, probability or invariance check scores zero.

## Scoring

There are 12 private regimes, each with nine fields (three independent biological samples on each of three separate panel calibrations). Compute six losses within each field. For cell i let l and r denote its true labels and f its true fraction. Reshape its weights to [5,3]. Sum over responses to obtain vector u and over lineages to obtain v. Define

* A = 0.5 sum over j of (u[j] − 1[j=l])².
* R = 0.5 sum over j of (v[j] − 1[j=r])².
* The clean predicted profile Q is the weighted sum of the 15 full P rows. H = 0.5 sum over **unmeasured** columns j of (sqrt(Q[j]) − sqrt(P[3l+r,j]))². Neither profile is renormalized on that subset. Define J = 10⁶ H divided by the number of unmeasured genes. This reports mean per-gene loss in millionths.

A boundary cell is either endpoint of an adjacent channel 0 pair with different true lineages or of an adjacent channel 1 pair with different true responses. Count the union once per cell. All scored populations are nonempty. Use equal weights within each indicated population. The regime loss is the arithmetic mean of its nine field losses, and the pooled loss is the arithmetic mean of the 12 regime losses. Take the square root in the ambient metric before any averaging across fields.

| Field loss | Pooled ceiling | Ceiling in every regime |
|---|---:|---:|
| Lineage, mean A over all cells | 0.0218 | 0.0308 |
| Active, mean R where r is 1 or 2 | 0.0235 | 0.0311 |
| Resting, mean R where r is 0 | 0.0194 | 0.0295 |
| Ambient, square root of mean (fraction − f)² over all cells | 0.0935 | 0.112 |
| Reconstruction, mean J over all cells | 35.1 | 51.8 |
| Boundary, mean J over boundary cells | 88.4 | 106 |

Reward is 1 only when every check passes and every unrounded loss is at or below its ceiling. Otherwise reward is 0. The suite includes repeated calls for invariance checks. Use at most two CPU threads, no GPU, no external services or files outside the workspace for inputs, and stay within 3 GiB total working memory. The verifier timeout is 600 seconds for the full suite. Time is not scored.

`python3 smoke.py --panel` checks the frozen panel alone. `python3 smoke.py` also calls your method and checks its output format on the same miniature field.
