# Bilateral motor array recovery

## Interface

Modify `population.py` below `    # Extension point`. Keep the marker and every preceding byte intact. You may add helper modules under /workspace. Do not override existing methods or intercept the caller. A fresh `Population().analyze(tx, block, cue)` is called per session in a persistent Python process. Implement these two instance methods.

* `epochs(self, tx, block, cue)` returns `(raw, state)`. Supply your initial estimate of response profiles in Hz, a finite floating NumPy array of shape (2,2,8,40,64) in the output axis order below. It may still include common activity. State is your choice of in-memory session data.
* `resolve(self, parts, state)` receives the library decomposition of raw, shape (2,3,2,8,40,64), with component axis 1 ordered side, action, interaction. Use these components in your inference. Return `(p, lag, x)` as real floating NumPy arrays. Each must have the specified shape and all entries finite. Values are assessed in float64.

Use only the supplied observations and locally installed software. No external data, network, cross-session state, evaluator access or separate submission executable. Results must be deterministic. Offline analysis permits all bins and both halves of one session at once. No causal deadline applies. The environment is CPU only with two CPU cores. Stay within 3 GiB total working memory and two threads. The test process has a 560 s execution limit within the 600 s verifier budget, including generation, scoring and all sessions.

## Observations

All indices are zero based. The inputs are read-only arrays. There are N=256 trials in a scored session. The smoke uses only 32 trials, two blocks numbered 0 and 4 and one copy of each cue in each block.

* `tx` is int16 (N,87,64). Each entry counts extracellular threshold crossings in a 20 ms bin from one electrode, or is −1 for missing data. Missingness covers complete trial-channel pairs. Zero is a recorded count. Electrode indices are fixed across the session. Contiguous groups of 16 electrodes share a recording bank.
* Time index j covers [20(j−12),20(j−11)) ms relative to Go. Go is the left edge of bin 12. Response timing uses bin indices, with no half-bin offset. Trials are separate epochs. There is no defined data beyond their endpoints and no required padding or filtering. No requested output time needs extrapolation beyond the recorded window.
* `block` is int64 (N,), sorted, with 32 trials per block numbered 0 through 7. The recording halves are blocks 0–3 and 4–7, in that order.
* `cue` is int64 (N,). Each block presents each of 16 instructions twice in random order. Code 8s+m uses side s=0 for the right arm and s=1 for the left. Action m runs from 0 to 7 in the following order, aligned in joint coordinates.

|m|Right|Left|
|---|---|---|
|0|Wrist down|Wrist down|
|1|Wrist left|Wrist right|
|2|Wrist right|Wrist left|
|3|Wrist up|Wrist up|
|4|Raise arm left|Raise arm right|
|5|Raise arm right|Raise arm left|
|6|Close hand|Close hand|
|7|Open hand|Open hand|

## Estimands and hard limits

These are synthetic sessions. The mean of the trial gain distribution is one. Each trial has one latent attempted code y. The prompt is usually correct. A slip changes either the side or the action, never both. Side reversals are common among slips. Error rates can change over time. Attempt counts need not balance. No overt motion is required.

The observed counts have Poisson variability around rates with a background specific to electrode and block, correlated trial offsets, and a gain-modulated motor response. Rates are bounded below before count generation. Bank bursts can add spurious counts. Activity includes a smooth common recruitment step whose size and sign can differ by electrode. Its midpoint defines that trial's latent time τ, an integer in [8,30] bins after Go. All motor components on the trial share this shift and gain. The selective response can have both transient and sustained tuning over hundreds of milliseconds. Action tuning can be shared between arms or specific to one arm. Tuning is related across halves but can change. The scale is tens of crossings per second per electrode, with contrasts typically several Hz. No nuisance parameters or noise-free calibration trials are supplied.

* `p` has shape (N,16), one probability distribution over attempted codes per trial, in input order. Entries must be in [0,1] and each row sum within 1e-6 of 1. No conversion to hard classes or tie breaking is performed.
* `lag` has shape (N,), estimated τ in bins. Fractional estimates in [8,30] are allowed. A lag of 15 denotes 300 ms after Go.
* `x` has shape (2,2,8,40,64) in order half f, side s, action m, response time t, electrode c. The true contrast Z is the noise-free motor rate for that attempted condition in Hz at unit gain, before rate flooring or any recording effects, minus its equally weighted mean over all 16 conditions at fixed f,t,c. It excludes background, offsets and the common recruitment signal. Time t=0 is the bin starting at τ, t=39 starts 780 ms later. Compare the latent profiles on this grid regardless of the submitted lag. Each x entry must lie in [−65,65] Hz. Each equal-weight condition mean must have absolute value at most 1e-5 Hz.

## Scoring

For a profile tensor X, at each f,t,c let B be its mean over both condition axes. S is the mean over actions minus B. M is the mean over sides minus B. I is X−B−S−M. All terms are broadcast over the original grid. These are exactly the three components of the supplied operator, with time dependence retained. Common activity alone earns no credit.

Define a summary vector H(X) with 67 entries, all in Hz².

* Its first three entries, for D in (S,M,I), are the means of D[0] times D[1] elementwise over s,m,t,c. These measure reproducible energy across halves.
* For each f,s,m take the mean of (M+I) over all 40 times and subtract the resulting vector's mean across the 64 electrodes. Call the 64-vector V[f,s,m]. For each right action i and left action j, define G[i,j] as (dot(V[0,0,i],V[1,1,j]) + dot(V[1,0,i],V[0,1,j])) / 128. Append all 64 entries of G/4 in row-major order. This includes homologous and nonhomologous pairs.

Each session supplies six squared losses. Norms below are Euclidean over all entries with no missing-channel exemption. All target denominators are positive.

1. Mean over trials of the sum over codes k of (p[k]−1{k=y})² on that trial.
2. Mean over trials of (lag−τ)².
3. ‖S(x)−S(Z)‖² / ‖S(Z)‖².
4. ‖M(x)−M(Z)‖² / ‖M(Z)‖².
5. ‖I(x)−I(Z)‖² / ‖I(Z)‖².
6. ‖H(x)−H(Z)‖² / ‖H(Z)‖².

For each axis take the square root of the arithmetic mean of its squared loss across the relevant sessions. Each of 12 hidden regimes contains 12 independent sessions. To earn 1.0, satisfy all hard limits on every session and all upper bounds below, both over all 144 sessions and separately over each group of 12. Equality passes. No rounding is applied. Any failure earns 0.0.

|Error|Pooled maximum|Each regime maximum|
|---|---:|---:|
|Attempt probability|0.197|0.29|
|Response time (bins)|3.00|3.64|
|Side|0.38|0.62|
|Action|0.62|0.78|
|Interaction|0.74|0.96|
|Cross-half summary|0.222|0.28|
