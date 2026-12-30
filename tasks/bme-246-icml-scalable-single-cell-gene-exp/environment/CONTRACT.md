# Two-lane expression reconstruction

## Entry point

Under `torch.no_grad()`, `panel.run(seed, genes, assay)` makes a frozen panel and calls

```python
Decoder.reconstruct(self, head, latent, genes, assay) -> (weights, fraction)
```

Edit this method in `/workspace/nnets.py`. Preserve all bytes before the four spaces introducing `def reconstruct(` and keep that declaration in place. Put extra imports in the method or in new local Python modules. Keep every other supplied file unchanged.

Every call must use the actual supplied decoder and count head, executing both forward methods on the path from all 15 supplied latent exemplars and all 96 gene queries to the estimates. The evaluator checks execution, input and parameter immutability, and sensitivity to the supplied latent panel. It computes scoring profiles independently. Do not modify inputs or model parameters, patch the runtime, inspect the evaluator or use external or cross-call state. Only this field and its supplied calibration are evidence. Panel seeds identify weights and have no biological meaning.

## Data

Tensors are dense on CPU. Integer denotes torch.int64 and real denotes torch.float64. Each call gives one whole field. There are G = 96 genes, N = B L cells and C = B/2 two-lane cartridges. B is even, N ≤ 12288 and 2 ≤ L ≤ 128. Inference is offline within the field.

* `latent` is real [15,12,32]. Index k = 3l + r identifies lineage l in 0..4 and response r in 0..2. Response 0 is resting. Responses 1 and 2 are distinct active programs.
* `genes` is integer [G], a permutation of 1..96. ID 0 is unused. Column j of every gene-indexed tensor refers to genes[j]. `panel.profiles(self, head, latent, genes)` returns real [15,G] clean expression proportions P and inverse dispersions in this order. Each P row sums to one over the full panel. Inverse dispersion θ[j] is positive and shared across states.
* `assay` is a dict with the following entries.

| Key | Type | Meaning |
|---|---|---|
| counts | integer [N,G] | Recorded counts. Each column is entirely −1 (unmeasured) or entirely nonnegative. Both kinds occur. Zero is an observation. |
| depth | real [N] | Expected whole-panel molecules before capture. Positive and equal within a lane pair. Up to three settings per field. |
| ambient | real [G] | Known pre-capture extracellular proportions, nonnegative and summing to one. |
| spike | integer [G] | Nonnegative calibration counts, including for unmeasured genes. |
| exposure | Python float | Positive expected spike count per gene at unit efficiency. |
| paths | integer [3,B,L] | Three sets of open physical tracks. Each channel flattened permutes 0..N−1. |
| pairs | integer [C,L,2] | Physical cell IDs by cartridge, cycle and lane. Flattened, a permutation of 0..N−1. These IDs also index the nominal recording slots. |
| band | integer [G] | Gene readout b in {0,1}, with 48 genes per readout before masking. |
| tags | integer [C,L,2,2] | Nonnegative independent index-read tallies by cartridge, cycle, readout and indicated orientation (0 direct, 1 reversed). |

Channel 0 of paths follows tissue lineage patches, channel 1 follows response regions and channel 2 follows collection order through regions of similar ambient load. Each row has edges only between consecutive positions. Tracks neither wrap nor concatenate. These partitions and the cartridge order can cross. Numeric cell IDs carry no spatial information. Frequencies, persistence and local variability are unknown. Short islands, abrupt transitions, drift and long plateaus can occur. The extracellular profile can resemble a genuine cellular program.

## Measurement

Physical cell i has unknown state kᵢ and pre-capture ambient fraction fᵢ in [0,1]. Each gene has a positive field efficiency e[j]. Each cartridge c uses one unknown reagent lot z[c] throughout its run. There are three possible lots shared across cartridges in the field. Each has a positive gene-specific multiplier m[z,j]. Log efficiencies fluctuate around zero. Log lot effects are centered over the three possible lots for each gene and over all genes for each lot. The lot profiles and assignments are unavailable. Spikes measure **only** the field efficiency.

Before the readout is registered, the latent count X[i,j] for a cell on cartridge c has

```text
composition[i,j] = (1 − fᵢ) P[kᵢ,j] + fᵢ ambient[j]
μ[i,j] = depth[i] e[j] m[z[c],j] composition[i,j]
Var(X[i,j]) = μ[i,j] + μ[i,j]² / θ[j]
E(spike[j]) = exposure e[j]
```

Conditional on these parameters and states, X entries are independent negative-binomial counts with mean μ and the given variance. Spikes are independent Poisson counts. There is no renormalization after capture or masking.

Each readout has a hidden binary orientation s[c,t,b]. At cycle t, let i(a) = pairs[c,t,a] for lane a in {0,1}. For every measured gene j with band[j] = b,

```text
counts[i(a),j] = X[i(a XOR s[c,t,b]), j]
```

One orientation governs the entire band for both lanes. A reversal exchanges the two counts for each gene and conserves their sum exactly. Neither depth, tracks nor the output coordinates move. The orientations can change separately. Within a cartridge each starts equiprobably, tends to persist and can reverse abruptly with unknown, time-varying probability. There is no continuity between cartridges. Conditional on orientation, tag tallies are independent Poisson observations with means λ × 0.84 for the matching orientation and λ × 0.16 for the other. The positive index coverage λ is unknown and shared within the field. Zero tallies in both bins are legal. Given the hidden quantities, tags are independent of expression and spike counts.

## Output and invariants

Return a tuple of two finite dense real CPU tensors in **physical cell ID order**.

* `weights` [N,15] contains joint probabilities in [0,1], each row summing to one within 1e−7.
* `fraction` [N] estimates fᵢ in [0,1].

Use probabilities directly. Ties are allowed. The maximum absolute difference on each output must be ≤ 1e−6 under repeats, intervening independent fields and joint column permutation of genes, counts, band, ambient and spike. Lineage IDs are exchangeable. On a calibration probe that exchanges the first two three-row lineage blocks of latent, the corresponding output columns must exchange and fraction must stay fixed (maximum absolute error ≤ 1e−3 per tensor). The maximum absolute change of weights compared with the original **without** exchanging output columns must be ≥ 0.15 on that probe.

Format and stability probes include length 2, the maximum field size at length 128, one and 64 missing columns, zero spikes, zero ambient entries and all-zero measured cells. Probes outside the scored populations only check execution and invariants.

## Scoring

Six private regimes each contain 72 fields with separate biological draws and panel calibrations. For a cell with true labels l and r, reshape its probability row to [5,3]. Let u and v be the respective lineage and response marginals. Define

* A = 0.5 Σⱼ (u[j] − 1[j=l])².
* R = 0.5 Σⱼ (v[j] − 1[j=r])².
* Q = weights @ P. For the set U of unmeasured genes, J = (500000 / |U|) Σⱼ∈U (√Q[i,j] − √P[3l+r,j])². Use full-panel proportions without normalizing on U.

Lineage is mean A over all cells. Active and resting are mean R over cells with r > 0 and r = 0 respectively. Ambient is the square root of mean (fraction[i] − fᵢ)² over all cells. Split is mean J over cells whose two readouts have different true orientations. Boundary is mean J over the union of endpoints of channel 0 edges with different true lineages and channel 1 edges with different true responses. Count each qualifying cell once in each applicable population.

Each population is nonempty and equally weights its cells. Compute all six losses within each field, including the square root for ambient. Average fields equally within a regime, then average the six regimes equally for the pooled values. All unrounded losses must be at or below the corresponding ceilings.

| Regime | Lineage | Active | Resting | Ambient | Split | Boundary |
|---|---:|---:|---:|---:|---:|---:|
| Index dropout | 0.0397 | 0.0354 | 0.0403 | 0.1224 | 62.8 | 160.2 |
| Rapid reversals | 0.0333 | 0.038 | 0.043 | 0.1214 | 59.9 | 154.3 |
| Lot contrast | 0.0364 | 0.0334 | 0.0381 | 0.1237 | 58.4 | 148.6 |
| Partial panel | 0.0391 | 0.0345 | 0.038 | 0.1238 | 60.4 | 165.3 |
| Short islands | 0.0433 | 0.0394 | 0.0439 | 0.1084 | 64.7 | 128.8 |
| Depth and prevalence skew | 0.0334 | 0.0477 | 0.0364 | 0.1223 | 60.7 | 148.8 |
| Pooled | 0.0366 | 0.0371 | 0.039 | 0.1174 | 59.7 | 147.4 |

Reward is 1 only if every check and ceiling passes, otherwise 0. Use at most two CPU threads, no GPU, no external services or data files outside the workspace and at most 3072 MiB peak process RSS including the evaluator. The full verifier timeout is 600 seconds including probes and repeated calls. There is no speed bonus.

`python3 smoke.py --panel` checks calibration alone. `python3 smoke.py` also checks the output format on one miniature field.
