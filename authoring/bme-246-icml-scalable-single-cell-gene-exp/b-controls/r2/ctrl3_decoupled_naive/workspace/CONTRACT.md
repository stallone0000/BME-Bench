# Single-cell reconstruction from buffered readouts

## Entry point

Under `torch.no_grad()`, `panel.run(seed, genes, assay)` makes a frozen panel and calls

```python
Decoder.reconstruct(self, head, latent, genes, assay) -> (weights, fraction)
```

Edit this method in `/workspace/nnets.py`. Preserve all bytes before the four spaces introducing `def reconstruct(` and keep that declaration in place. Put extra imports in the method or in new local Python modules. Keep every other supplied file unchanged.

Every call must use the actual supplied decoder and count head, calling the supplied modules through their PyTorch call interfaces (including decoder cross-attention) and executing both forward methods on the path from all 15 supplied latent exemplars and all 96 gene queries to the estimates. The evaluator uses forward pre-hooks on the decoder, cross-attention block and count head. It checks execution, input and parameter immutability, and sensitivity to the supplied latent panel. It computes scoring profiles independently. Preserve inputs, evaluation mode, model parameters and buffers. Do not patch the runtime, inspect the evaluator or use external or cross-call state. Only this field and its supplied calibration are evidence. Panel seeds identify weights and have no biological meaning.

## Data

Tensors are dense on CPU. Integer denotes torch.int64 and real denotes torch.float64. Each call gives one whole field. There are G = 96 genes, N = B L cells and C = B/2 two-lane cartridges. B and L are even, N ≤ 12288 and 2 ≤ L ≤ 128. Inference is offline within the field.

* `latent` is real [15,12,32]. Index k = 3l + r identifies lineage l in 0..4 and response r in 0..2. Response 0 is resting. Responses 1 and 2 are distinct active programs.
* `genes` is integer [G], a permutation of 1..96. ID 0 is unused. Column j of every gene-indexed tensor refers to genes[j]. `panel.profiles(self, head, latent, genes)` returns real [15,G] clean expression proportions P and inverse dispersions in this order. Each P row sums to one over the full panel. Inverse dispersion θ[j] is positive and shared across states.
* `assay` is a dict with the following entries.

| Key | Type | Meaning |
|---|---|---|
| counts | integer [N,G] | Recorded counts. Each column is entirely −1 (unmeasured) or entirely nonnegative. Both kinds occur. Zero is an observation. |
| depth | real [N] | Expected whole-panel molecules before capture. Positive and equal within a four-cell packet. Up to three settings per field. |
| ambient | real [G] | Known pre-capture extracellular proportions, nonnegative and summing to one. |
| spike | integer [G] | Nonnegative calibration counts, including for unmeasured genes. |
| exposure | Python float | Positive expected spike count per gene at unit efficiency. |
| paths | integer [3,B,L] | Three sets of open physical tracks. Each channel flattened permutes 0..N−1. |
| pairs | integer [C,L,2] | Physical cell IDs by cartridge, cycle and lane. Flattened, a permutation of 0..N−1. These IDs also index the nominal recording slots. |
| band | integer [G] | Gene readout b in {0,1}, with 48 genes per readout before masking. |
| tags | integer [C,L,2,2] | Index tallies by cartridge, tag channel position, readout and binary bin. See below. |

Channel 0 of paths follows tissue lineage patches, channel 1 follows response regions and channel 2 follows collection order through regions of similar ambient load. Each row has edges only between consecutive positions. Tracks neither wrap nor concatenate. These partitions and the cartridge order can cross. Numeric cell IDs carry no spatial information. Frequencies, persistence and local variability are unknown. Short islands, abrupt transitions, drift and long plateaus can occur. The extracellular profile can resemble a genuine cellular program.

## Capture

Two consecutive cycles share one packet. For cartridge c and packet h = 0,…,L/2−1 the four slots have addresses a = 2t + d, where t and d are bits for cycle within packet and lane. Define i(a) = pairs[c,2h+t,d]. All addresses, masks and tag bins below are zero based.

Physical cell i has unknown state kᵢ and pre-capture ambient fraction fᵢ in [0,1]. Each gene has a positive field efficiency e[j]. Each cartridge c uses one unknown reagent lot z[c] throughout its run. There are three possible lots shared across cartridges in the field. Each has a positive gene-specific multiplier m[z,j]. Log efficiencies fluctuate around zero. Log lot effects have zero mean over the three possible lots for each gene and over all genes for each lot. The lot profiles and assignments are unavailable. Spikes measure **only** the field efficiency.

There are two possible capture buffers. Let u[c,h] be the unobserved buffer bit. It starts equiprobably on each cartridge and can switch at packet boundaries with an unknown probability in (0,0.5). A buffer can persist throughout a cartridge. Its log capture contrast g[j] is unknown, shared across cartridges, and centered over the full panel. The two buffers have reciprocal gene multipliers. Buffer identity also determines the index convention.

Before the readout is registered, the latent count X[i,j] for a cell on cartridge c has

```text
composition[i,j] = (1 − fᵢ) P[kᵢ,j] + fᵢ ambient[j]
μ[i,j] = depth[i] e[j] m[z[c],j] exp((1 − 2u[c,h]) g[j]) composition[i,j]
Var(X[i,j]) = μ[i,j] + μ[i,j]² / θ[j]
E(spike[j]) = exposure e[j]
```

Conditional on these parameters and states, X entries are independent negative-binomial counts with mean μ and the given variance. Spikes are independent Poisson counts. There is no renormalization after capture or masking.

## Routing and index reads

Each packet has two hidden address masks s[c,h,b] in {0,1,2,3}, one per readout b. The low bit swaps lanes. The high bit swaps cycles. For every measured gene j in band b,

```text
counts[i(a),j] = X[i(a XOR s[c,h,b]),j]
```

The same mask applies to all four addresses for that readout. This is a permutation, conserving each gene's packet total exactly. Physical tracks, depth and target coordinates stay fixed. No routing crosses a packet boundary. The four mask bits start independently fair on each cartridge. They can flip separately between packets, with unknown time-varying probabilities below 0.5, including bursts. There is no continuity across cartridges.

Each cartridge has a fixed unknown wiring bit w[c], independently fair. The index convention is reversed when v[c,h] = u[c,h] XOR w[c] equals 1. The two tag positions for each packet report different bits of the mask. For k = 0 (lane) or 1 (cycle), and bin y in {0,1},

```text
bit = floor(s[c,h,b] / 2^k) mod 2
E(tags[c,2h+k,b,y]) = λ × (0.84 if y == (bit XOR v[c,h]) else 0.16)
```

The index coverage λ is positive, unknown and shared within a field. Conditional on hidden quantities, tag counts are independent Poisson draws, independent of X and the spikes. Both bins can be zero. The buffer process, wiring, mask trajectories, lot labels and biological tracks are generated independently before selection for nonempty scoring populations. Neither the sign of g nor any engineering label is an output target.

## Output and invariants

Return a tuple of two finite dense real CPU tensors in **physical cell ID order**.

* `weights` [N,15] contains joint probabilities in [0,1], each row summing to one within 1e−7.
* `fraction` [N] estimates fᵢ in [0,1].

Use probabilities directly. Ties are allowed. The maximum absolute difference on each output must be ≤ 1e−6 under repeats, intervening independent fields and joint column permutation of genes, counts, band, ambient and spike. Lineage IDs are exchangeable. On a calibration probe using each of the three-row lineage block orders [1,0,2,3,4] and [2,4,0,3,1] in latent, the corresponding output columns must exchange and fraction must stay fixed (maximum absolute error ≤ 1e−3 per tensor). The maximum absolute change of weights compared with the original **without** exchanging output columns must be ≥ 0.15 for each permutation. Direct calls and panel.run must agree to 1e−6 per tensor on the same inputs.

Format and stability probes include length 2, the maximum field size at length 128, one and 64 missing columns, zero spikes, zero ambient entries and all-zero measured cells. Probes outside the scored populations only check execution and invariants.

## Scoring

Four private regimes each contain 192 fields (768 to 960 cells per scored field) with separate biological draws and panel calibrations. For a cell with true labels l and r, reshape its probability row to [5,3]. Let pL and pR be the respective lineage and response marginals. Define

* A = 0.5 Σⱼ (pL[j] − 1[j=l])².
* R = 0.5 Σⱼ (pR[j] − 1[j=r])².
* Q = weights @ P. For the set U of unmeasured genes, J = (500000 / |U|) Σⱼ∈U (√Q[i,j] − √P[3l+r,j])². Use full-panel proportions without normalizing on U.

Lineage is mean A over all cells. Active and resting are mean R over cells with r > 0 and r = 0 respectively. Ambient is the square root of mean (fraction[i] − fᵢ)² over all cells. Discordant is mean J over all cells in packets where v[c,h] = 1 **and** s[c,h,0] ≠ s[c,h,1]. Boundary is mean J over the union of endpoints of channel 0 edges with different true lineages and channel 1 edges with different true responses. Count each qualifying cell once in each applicable population.

Each population is nonempty and equally weights its cells. Compute all six losses within each field, including the square root for ambient. Average fields equally within a regime, then average the four regimes equally for the pooled values. All unrounded losses must be at or below the corresponding ceilings.

| Regime | Lineage | Active | Resting | Ambient | Discordant | Boundary |
|---|---:|---:|---:|---:|---:|---:|
| Sparse index | 0.02406 | 0.02614 | 0.03072 | 0.1149 | 42.33 | 101.32 |
| Clock bursts | 0.02918 | 0.03232 | 0.03902 | 0.12002 | 53.53 | 125.03 |
| Spectral shift | 0.02395 | 0.02782 | 0.03107 | 0.11795 | 44.22 | 105.47 |
| Fragmented tissue | 0.04364 | 0.04405 | 0.04984 | 0.11314 | 74.12 | 115.73 |
| Pooled | 0.02972 | 0.03213 | 0.03756 | 0.11518 | 52.79 | 110.38 |

Reward is 1 only if every check and ceiling passes, otherwise 0. Use at most two CPU compute threads in total. Keep PyTorch and numeric libraries limited to two threads or fewer. Do not initialize CUDA, access external services or read data outside the workspace. Peak process RSS including the evaluator must be ≤ 2048 MiB. The full verifier timeout is 720 seconds including probes and repeated calls. There is no speed bonus.

`python3 smoke.py --panel` checks calibration alone. `python3 smoke.py` also checks the output format on one miniature field.
