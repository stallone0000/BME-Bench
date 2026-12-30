# Attended-image EEG instrument

## Submission boundary

Only `inverse.py` and the extension below the marked line in `models/var_eeg.py` are submitted. Keep the prefix through that line, the rest of the model files, `calibration.py` and `instrument.npy` byte-identical. Additional helper definitions belong in the two editable regions. The verifier stages just these modules and the frozen instrument. There is no command-line entry point. Use the supplied CPU libraries, one numerical thread and deterministic computations. The complete suite has 600 seconds. The verifier process, including its own overhead, must have peak resident memory at most 3072 MiB (maximum of Linux VmHWM and ru_maxrss). The container has two CPUs, 4096 MiB RAM and no GPU. Work in memory without network or external files. Do not modify inputs, the instrument, the harness or process globals. No access to verifier state, other calls, hidden samples, seeds or labels is allowed. Use only the current input and the supplied calibration. Keep the instrument in evaluation mode with prog_si = −1 and all attention caches disabled and empty between calls. Repeating an identical inference or render call must agree in every output entry within 0.000001.

## Two release deadlines

There are six runs per group. The initial release takes place at the end of run 3 (zero-based). The verifier gives `infer` the first four recordings, saves its returned arrays by value and only then supplies all six recordings for the final release. There is no access to later measured samples at the initial deadline. Each call is self-contained and may also be tested in isolation. All schedules, templates and noise calibrations are known in advance. The two unobserved run slices of `eeg` and `gain` are filled with zeros at the initial deadline. They carry no measurements. The final call includes the same first four runs. An initial result cannot be revised.

## Inputs

`inverse.infer(p)` receives one dictionary per call. A batch contains N independent target groups (1–2560). Each has R=6 runs in chronological order. Each run contains J=6 flashes. D=8 aligned visual coordinates, C=12 leads, K=29 nuisance components. Indices start at zero. Arrays are NumPy float64 except where specified. Scalars are Python numbers.

|Key|Shape|Meaning|
|---|---|---|
|seen|integer|Number of observed runs, 4 or 6|
|eeg|R,N,C,T float32|Recorded scalp potentials in microvolts|
|live|R,C bool|Usable leads, at least one per run. False entries have no observation and store zeros|
|isi|integer|Onset separation in samples, 20–40 inclusive|
|h|D,C,200|Calibrated response to unit coordinate activation in microvolts|
|gain|R,C|Positive dimensionless response gain on observed runs|
|nuisance|R,K,C,T|Additive nuisance modes in microvolts per standard deviation|
|cov|C,C|Positive definite innovation covariance in squared microvolts|
|rho|float|Temporal noise coefficient, 0 ≤ rho < 1|
|scatter|float|Target variability, 0 < scatter < 1|
|initial|J|Run-zero target position probabilities|
|transition|R−1,J,J|Marginal transition law of the attended position|
|pair_transition|R−1,30,30|Row-stochastic transition law of the ordered pair of positions|
|polarity|R,J|Display contrast sign, +1 or −1|
|attention|C,200|Calibrated attention potential in microvolts|
|depth|float|Dimensionless adaptation strength, 0 ≤ depth ≤ 1|
|decay|float|Fraction of adaptation retained between consecutive flashes, 0 ≤ decay < 1|

All runs use 200 Hz. Sample t occurs at (t−40)/200 seconds relative to the first flash, including 200 ms of pre-stimulus recording. Flash j starts at sample 40+j·isi. The number of samples T is 240+5·isi. Each response covers offsets 0 through 199 inclusive and is zero elsewhere. There is no cyclic extension, resampling, baseline correction or truncation of the last response. Channel indices enumerate four posterior-to-anterior rows, left to right within each row. Every array uses the same lead order. No event after the last flash contributes.

## Phantom law

The attended image and a recurring unattended image (the foil) have independent standard normal D-vectors e and f. Both remain fixed across the six runs. The desired image I is `calibration.screen` evaluated on float32 e, in its original contrast orientation. Pixel [0,0] is top left. Rows increase downward and columns to the right. The 8×8 pixels sample equal cells at their centers.

The state in run r is (Z[r],F[r]), the attended and foil slots. States are all ordered pairs (j,k) with j ≠ k in lexicographic order, starting (0,1), (0,2) and ending (5,4). Initial pair probability is initial[j]/5. The state evolves by pair_transition[r,old,new] from r to r+1. For every old (j,k) the sum over all new states with attended slot l equals transition[r,j,l]. Slot paths are independent of e and f. Initial and transition probabilities may be small or zero.

Write s = scatter and a = sqrt(1−s²). Each flash has a drive x[j]. At Z[r] it is a e + s ξ and at F[r] it is a f + s ξ, with a separate standard normal D-vector ξ at every occurrence. The other four drives are independent standard normal D-vectors. Each run starts with adaptation state b[0] = 0 in D dimensions. Within that run the following equations define the emitted potential at offsets u = 0,…,199 from flash j.

    v[j] = polarity[r,j] x[j]
    d[j] = v[j] − depth b[j]
    b[j+1] = decay b[j] + v[j]
    E[j,c,u] = sum_i d[j,i] h[i,c,u] + 1{j=Z[r]} attention[c,u]

Every flash affects the state, including distractors. The attention potential is independent of the contrast sign and does not enter the adaptation state. There is no residual state across runs. All E contributions add at their respective onsets, including overlaps. Lead gain multiplies their sum, including the attention term, before additive artifacts and noise.

The recording also contains the sum of the K supplied nuisance modes with independent standard normal coefficients. A coefficient is shared across leads and time for its mode, with a fresh draw for each group and run. These modes cover drift, offsets, ocular activity, oscillations and line pickup. Background noise is a stationary zero-mean Gaussian process. Its covariance between leads c and d at samples t and u is cov[c,d] times rho raised to |t−u| divided by (1−rho²), including the pre-stimulus samples. At zero lag rho⁰ = 1 even when rho = 0. Noise is independent between groups and runs. All random quantities are independent except for the dependencies stated above. The summed recording is rounded to float32. Lead loss applies to the whole run after acquisition. Trial-specific draws, true drives and target positions are unavailable.

## Required outputs

Return a tuple or list of two finite NumPy float32 or float64 arrays from `infer`.

* P has shape [N,R,J]. P[n,r,j] estimates the probability of target position j in run r given only the recordings observed by this deadline. The last two rows at the initial deadline are forecasts subject to the probability checks but excluded from the risks. Entries must lie in [0,1+1e−7], with each row sum within 1e−6 of one.
* M has shape [N,J,D]. M[n,j] estimates e conditional on the target in **run zero** occupying j, using all observed runs at this deadline. Absolute entries must be ≤12, including for negligible probabilities. The estimates are judged by the risks below. There is no prescribed inference procedure or discrete choice among ties.

`VAREEG.render(self, condition)` accepts a CPU float32 tensor [B,8] and returns one finite CPU float32 tensor [B,4,8,8] with absolute entries ≤10. For the quantitative risks the conditions are rows of the final M flattened group first, slot fastest and cast to float32, batched in order in chunks of at most 96. The instrument from `calibration.instrument()` is in evaluation mode. Support B from 1 through 96, including separate checks with zero and large signed inputs up to absolute value 12. A single instance serves the quantitative calls.

Each map is the full 8×8 cumulative signed field for one level in `self.patch_nums` order. Values are unclipped. The instrument has a single scalar feature channel. Within a level tokens are row-major. Its legal outputs are defined by the following consistency requirements.

* The supplied masked `forward` defines the logits for the given conditions. Its context excludes the first level. The context segment for each later level is the preceding submitted cumulative map at that later resolution (PyTorch area interpolation), flattened to [B,side²,1]. Context segments concatenate in increasing level order. Each level sees itself and earlier levels only. The first position is the instrument's projected neural start. No unconditional branch, temperature adjustment, stochastic sampling or probability truncation applies.
* Each token represents the probability-weighted mean of the frozen embedding entries under the full softmax of its logits. The corresponding cumulative maps are defined by the supplied quantizer's `embed_to_fhat` with all levels at maximum size, retaining every prefix. The instrument uses PyTorch bicubic expansion with align_corners=False, edge replication, no antialiasing and identity residual transforms. There is no intermediate clipping or rounding to a code index.
* Maximum absolute discrepancy from this masked consistency check is 0.0002 over **all** entries. Each render call must execute the supplied attention backbone via the block module interface and the supplied quantizer's `get_next_autoregressive_input` or `embed_to_fhat` on the reconstruction path. These interfaces are monitored. Replacing them or emitting independent screen predictions is invalid.

A second evaluation instance with `head.bias` increased by `torch.linspace(-15,15,self.V)` must meet the same render contract. On a common probe batch of eight standard normal conditions the maximum absolute change between the two returned tensors must exceed 0.1. Other interface checks include singleton batches, one live lead, zero temporal correlation, near-zero initial mass and scatter as small as 0.02 or as large as 0.92. There are no risk thresholds on these separate probes.

## Binary grading

There are six regimes of independent groups. Five have 1280 groups each. One has 2560 groups. All regimes have the same weight. All protocol checks must succeed. Metrics use float64 arithmetic on the returned values with natural logarithms. Averages are uniform across the indices named below. There is no renormalization of submitted probabilities. Let H[r,j] be one at the true slot and zero elsewhere, with the group index implicit. For deadline t in {4,6} let w_t[j]=P_t[0,j] and A_t be the sum over j of w_t[j] M_t[j]. Event errors at t average over groups and runs 0 through t−1. Each deadline has equal weight. In the image metrics use w=w_6 and let V[j] be the last rendered map for M_6[j] clipped elementwise to [−1,1]. Y is the sum over j of w[j] V[j]. Squared image errors refer to individual pixels. No registration, padding or masking is applied to images.

|Error|Definition within a regime|Pooled maximum|Each regime maximum|
|---|---|---:|---:|
|Initial coordinates|Square root of mean (A_4−e)² over groups and coordinates|0.768|0.785|
|Final coordinates|Square root of mean (A_6−e)² over groups and coordinates|0.601|0.622|
|Root Brier|Square root of the average of the two deadline means of the sum over j of (P_t[r,j]−H[r,j])²|0.612|0.626|
|Event log loss|Average of the two deadline means of −ln(max(1e−12,P_t[r,Z[r]]))|0.592|0.620|
|Contrast|Square root of mean (Y−I)² over groups and pixels|0.367|0.379|
|Localized contrast|Square root of mean over groups and pixels of the sum over j of (w[j] V[j]−H[0,j] I)²|0.400|0.412|

The pooled value is the arithmetic mean of the six regime values **after** any square roots. Compare unrounded values. Equality passes for the error ceilings. Any nonfinite output, interface failure, missed limit or violated invariant gives zero. Otherwise reward is one. The public smoke checks shapes and finiteness on a single uncalibrated fixture.
