# Section reconstruction contract

## Deliverable

Edit **both** `models/self_attention.py` and `models/model.py`. The evaluator requires both files to differ from the starter and imports only these two submissions alongside the original `models/__init__.py`, `models/sampling.py` and `models/engine.py`. Those three files are checked byte for byte. Keep the encoder in `SelfAttention` and the coordinate readout in `Model`. Their internal representations, helper functions and signatures are yours. Preserve the external calls `model = Model(section)` and `model(frame)` in the smoke test. No extra files, downloaded data, saved weights or command-line entry point are used.

The evaluator instantiates one model per section. It supplies complete observations for the current step. A model can keep state within its section. Do not transfer information between sections or access anything outside the supplied arguments and installed libraries. Use deterministic CPU computations with at most two threads and under 3 GiB total including the harness. The suite runs in one Python worker with a 570 s cutoff inside the 600 s verifier. The worker runs with Python isolated mode, with the submission directory on the import path. Use explicit fixed seeds for any randomness. Leave process I/O, the engine and verification machinery alone.

## Frame and measurements

All arrays use zero-based rows. In one section there are M mapped nuclei followed by Q unplaced nuclei, N = M + Q. Both sets share a gene panel of width G. The grading domain has 24–128 mapped and 100–256 unplaced nuclei and 48–160 panel features. The smaller smoke input checks shapes only. Each section has its own continuous Cartesian frame. Coordinates are row vectors (x,y), with x rightward and y upward, in normalized section-length units from the scanner origin (0,0). There are no pixels, wrapping, padding, across-section matches or free alignment at scoring. Landmarks and targets are within the closed square [−1,1]². Positions are subsampled from a tissue layout with variable density and orientation, smooth deformation and nonuniform tag retention. Row order within each set and the magnitude of an identifier have no spatial meaning. The true locations of the Q nuclei are withheld.

`section` is a dictionary of NumPy arrays. Reals are float64. Integer fields are int64. Treat all inputs as read-only.

| Field | Shape | Meaning |
|---|---|---|
| anchor | M × 2 | measured positions in row order, exact and immutable |
| x | N × G | zero-mean-in-distribution molecular residuals, signed and dimensionless |
| kind, lane | N each | cell class and processing lane identifiers, respectively. Only equality within a field matters. Labels may be absent among landmarks |
| noise | N | positive independent residual standard deviation for each nucleus |
| amp | 4 | positive standard deviations for two spatial components, class and lane, in this order |
| scales | 2 | positive spatial lengths corresponding to the two components |
| warp | 2 × 2 | dimensionless nonsingular linear map for molecular spatial offsets |
| seed | scalar | integer seed for the initial coordinate noise |

The following are **forward observation laws** for the synthetic assays. All calibration values are supplied for the section. Conditional on positions and labels, each feature column is an independent draw from the same centered multivariate Gaussian. For rows i and j with true positions rᵢ and rⱼ, let h² be the squared Euclidean length of the row vector (rᵢ − rⱼ) @ warp. Their covariance is

    sum over k=0,1 of amp[k]² exp(−h² / (2 scales[k]²))
    + amp[2]² [kind[i] = kind[j]] + amp[3]² [lane[i] = lane[j]]
    + noise[i]² [i = j].

Brackets are indicators. The amplitudes are standard deviations before squaring. No empirical column centering, clipping, integer counting or logarithm was applied to x.

A capture is a dictionary. `count` is a symmetric Q × Q int64 matrix indexed from query zero (section row M). Each unordered distinct pair is measured once. Both triangles store that same count. The diagonal is a zero placeholder. Off-diagonal zeros are observations. `efficiency` is a positive Q-vector. `ambient`, `rate` and `radius` are positive scalar arrays. Given the true positions and calibration, counts are Poisson, independent across pairs and captures and independent of molecular residuals. For query pair i,j the mean is

    ambient + rate efficiency[i] efficiency[j] exp(−d² / (2 radius²)),

where d is their ordinary Euclidean separation in section units. The molecular warp does not apply to captures or scoring.

## Calls and evidence boundaries

The fixed engine runs eight calls per section in descending integer order. Each call receives a namespace `frame` with these fields.

* `t` is the Python integer step. `diffusion_time` is a float64 CPU tensor of shape (1,1) containing t/8.
* `node_features` is x with one leading batch dimension. `node_mask` is an all-true boolean tensor of shape (1,N).
* `positions` is a float64 CPU tensor of shape (1,N,2). It contains exact anchors followed by the current noisy query state, expressed in the scanner frame. This internal state can extend outside the physical square. It is not an additional observation of the true coordinates.
* `captures` is a list, empty at t=8, containing the broad capture at t=7,6,5 and both broad and narrow captures in that order at t=4,3,2,1. A retained capture is the same observation across calls. Predictions are committed before the next step starts.

On **every** call return a finite real array convertible to NumPy float64 of shape (Q,2), giving clean query positions in original query order and scanner coordinates, including both endpoints of [−1,1] on each axis. No landmark rows, batch axis, displacement convention, scale normalization or post-alignment. Do not return a tensor requiring gradients.

The authoritative state transition is the supplied `Section.run` and `iterate_sampling`. Initialization uses seed, CPU float64 standard normal query positions with their coordinate mean removed and the landmark centroid added. At every transition the engine uses the current state and returned clean positions relative to this **same landmark centroid**, then restores the centroid. There is no fresh random draw or boundary clipping. The output of the transition from 1 to 0 is the final map. It must also be finite and in the closed square. There is no call at zero.

## Scoring

Let R be the Q true positions, Pₜ the clean return at t, and F the final map. D(Y)ᵢⱼ is squared Euclidean separation of query rows i and j in Y. A neighborhood Bᵢ(Y) contains the eight smallest D(Y)ᵢⱼ over j ≠ i, ties resolved by smaller query index. Landmarks are never candidates. The five lower-is-better section errors are

1. **Molecular** — arithmetic mean over i of ‖P₈ᵢ − Rᵢ‖₂.
2. **Broad geometry** — arithmetic mean over all Q² ordered pairs, diagonal included, of |D(P₅)ᵢⱼ − D(R)ᵢⱼ| in squared section units.
3. **Localization** — arithmetic mean over i of ‖Fᵢ − Rᵢ‖₂.
4. **Contact loss** — 1 − sum over i of |Bᵢ(F) ∩ Bᵢ(R)| / (8Q), where the division applies to the total intersection count.
5. **Local length** — arithmetic mean of |√D(F)ᵢⱼ − √D(R)ᵢⱼ| over the 8Q directed pairs with j in Bᵢ(R).

Molecular, localization and local length errors are in section units. Contact loss is dimensionless. Each of 12 regimes has ten independent sections. For each metric take the arithmetic mean of the ten section errors, then average the 12 regime means equally for the pooled result. Each pooled result and each individual regime mean must be at or below the respective ceiling. The comparisons use float64 with no rounding or extra tolerance. All interface, physical and timing requirements are mandatory. Reward is 1.0 for passing everything and 0.0 otherwise.

| Error | Pooled ceiling | Each regime ceiling |
|---|---:|---:|
| Molecular | 0.032 | 0.056 |
| Broad geometry | 0.011 | 0.0131 |
| Localization | 0.0142 | 0.01625 |
| Contact loss | 0.137 | 0.153 |
| Local length | 0.0108 | 0.0127 |
