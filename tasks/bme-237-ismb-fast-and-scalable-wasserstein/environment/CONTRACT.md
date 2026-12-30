# Causal recovery of irreversible single-cell responses

## Deployment

Implement `Transport(Geometry).fit_distance_function(self, data)` in `/workspace/panel/ot.py`. Put all helpers there. Keep the inherited geometry, including its constructor, network, direction, score and transport method, unchanged. The verifier stages only that file with the byte-checked `panel/__init__.py`, `panel/geometry.py`, `panel/layers.py`, `panel/models.py` and `run.py`. It ignores extra workspace files. Use installed packages and the given arrays alone. Run deterministic CPU computations in the unprivileged runner process, offline, with no external models, reading of grader files or other processes, package writes or interference with the runner or its streams.

One process serves 20 scored plates. Each plate has five successive intervals numbered 0 through 4. The runner constructs a fresh Transport with the first packet of a plate and calls the method on that same packet. For the remaining intervals it calls the same instance once per new packet. You may retain information within that plate only. Return a finite NumPy ndarray with native float64 dtype and shape (112,9,40) in gate, dose track, **original input cell** order. Each entry is the cumulative travel distance at the **end of the current interval**. It is final when returned. The next packet, including its protocol settings, is withheld until the entire response has been received. No feedback, lookahead, padding, backfill or revisions.

The runner owns stdin and stdout. For local replay, each request is a little-endian unsigned 64-bit payload length followed by that many bytes of one NumPy NPZ archive without pickles. Each reply is exactly the C-order array bytes without a header. EOF ends the stream. Use stderr for diagnostics. The tiny `smoke.py` exercises only the single-call interface with smaller dimensions and arbitrary values.

## Measurements and geometry

All indices start at zero. G = 112 true gates (distinct populations), N = 40 equal-mass representatives per gate. The 48 features are nonnegative calibrated log-intensities. A plate represents replicate cultures under a common protocol. Sampling is destructive, with the same latent untreated population represented at each time. Cell indices are shuffled within gates once per plate. Marker order is fixed. Every packet includes the following arrays, float64 unless stated otherwise. Scalars are zero-dimensional arrays.

|Key|Shape|Meaning|
|---|---|---|
|x|G,N,48|Untreated cells|
|layers.0.weight, layers.0.bias, layers.0.alpha|(48,48), (48,), ()|Hidden layer state|
|layers.1.weight, layers.1.bias, layers.1.alpha|(1,48), (1,), ()|Output state|
|dose|9|Concentrations relative to a reference, natural logs −2 to 2 inclusive in steps of 0.5|
|reporter, bias|(G,48), (G,)|Unit projection vector and intercept of detector 1|
|sigma|G,2|Positive Gaussian standard deviations in detector units|
|edge|G,2,23|Strictly increasing finite bin cuts|
|epoch|()|Current interval index, int64|
|pulse, retain|(), ()|New drug multiplier and fraction of preceding concentration retained|
|dt, fraction|(), ()|Positive duration in hours and fraction elapsed at sampling, 0 < fraction ≤ 1|
|mix|3,5|Nonnegative fractions of five tracks in each acquisition well, row sums one|
|carry|()|Previous acquisition fraction in [0,1), zero initially|
|bleed|G|Partner contribution to each reported barcode in [0,0.5)|
|counts|G,3,2,24|Int64 counts in reported barcode, well, detector, bin order, positive total per histogram|
|reference|G,2,24|Int64 untreated counts in true gate, detector, bin order, positive total per histogram|

The first seven table rows are fixed within a plate. For each untreated x, the fixed neural potential defines score q = −phi(x) and direction v = −grad phi(x). They are available as `self.score` and `self.direction`. The latter has unit length. A distance s gives y = x + s v by `self.transport`, with no clipping or normalization. On the admissible segment [0,3], markers stay nonnegative and −phi(y) = q + s. There are no activation ties at x. Rank within each gate is ascending q, breaking exact ties by smaller input index. No ordering connects different gates.

## Perturbation dynamics

Each track d starts with zero concentration D, zero activity a and zero integrated activity I. At each interval boundary set D = retain × previous D + pulse × dose[d]. Both multipliers are nonnegative and D is positive on every measured track. This concentration stays fixed until the next boundary. The Hill drive is F = 1/(1 + (C/D)^h). The positive constants are cell-specific and fixed across the plate's time series and all tracks. C is the half-response concentration, h the cooperativity, tau the relaxation time in hours and k the conversion rate per hour.

With a0 and I0 the preceding **end** values, at elapsed time u in [0,dt] the physical law is

```
a(u) = F + (a0 − F) exp(−u/tau)
I(u) = I0 + u F + (a0 − F) tau (1 − exp(−u/tau))
s(u) = 3 (1 − exp(−k I(u)))
```

The read is taken at u = fraction × dt. The required endpoint is at u = dt even when the read is early. Carry a(dt) and I(dt) unchanged across the boundary. Activity can decay during washout. Converted substrate s/3 plus unconverted substrate 1 − s/3 is conserved. Conversion cannot reverse. The grading target is the endpoint distance alone, with no requirement to return latent parameters.

Within each gate the natural logs of k, C, h and tau vary smoothly over fractional rank (rank + 0.5)/N. Profiles have flat endpoint derivatives and no frequencies above three cycles per unit rank. Higher frequencies generally have smaller amplitudes. Typical k, C, h and tau are around 0.5, 1, 1.5 and 0.55 respectively. Population means and rank variation differ across gates. The phantom respects order at both reads and endpoints.

## Acquisition and unobserved state

A gate corresponds to a population in its own acquisition lane before barcode pooling. Imaging samples a biased subset. Each interval t and true gate g has five hidden real quantities shared by the three wells and a matched untreated aliquot. Two are additive detector offsets o[p]. The other three are coefficients b[m] of log relative capture efficiency. With untreated fractional rank r_i = (rank_i + 0.5)/N,

```
z_i = sum over m = 1,2,3 of b[m] cos(m π r_i)
w_i = exp(z_i) / sum over j of exp(z_j)
```

These probabilities govern observed events only. The endpoint target retains all N representatives at equal mass. Selection depends on untreated phenotype even after treatment. Neither the offsets nor the efficiencies are included in the nominal detector settings.

The five quantities fluctuate around zero. At the first interval each component is centered Gaussian with its own scale. At each later interval a lane may reset all five to fresh independent draws. Otherwise each component becomes ρ times its previous value plus √(1−ρ²) times a fresh draw, with ρ around 0.9. Draws are independent across lanes, components and times. Reset decisions are independent by lane and interval and unobserved. Typical standard deviations in order o[0], o[1], b[1], b[2], b[3] are about 0.09, 0.08, 0.34, 0.22, 0.13. Some conditions nearly double the offset or capture scales. Resets occur in roughly half of transitions and more often under optical jumps. Kinetic parameters are independent of the instrument state. The protocol, depth, kinetic profiles, state realizations and condition labels are unavailable in advance.

## Event law

For a fresh treated acquisition in interval t and true gate g, well w, choose dose index 2j with probability mix[w,j] for j = 0,…,4. The four odd tracks never contribute events. Choose representative i with the current probabilities w_i in that gate. For y at the read distance s(fraction × dt), detector 0 reads −phi(y) + o[0] and detector 1 reads reporter[g] dot y + bias[g] + o[1]. Add independent zero-mean Gaussian noise of standard deviation sigma[g,p] to detector p. Bin by edge[g,p] extended with negative and positive infinity. Bins include the lower boundary and exclude the upper. Both tails are retained. H_t is the array of exact marginal bin probabilities averaged over these choices.

The reference uses the same representative probabilities, offsets, noise and cuts in the current interval, with y = x for every representative. It is collected separately with no carry or barcode mixing. The reference never contributes to treated carry.

Let H_−1 = 0. The event distribution before barcode mixing is L_t = (1 − carry) H_t + carry H_(t−1). The old events use their original well, dose mixture and bin indices. Residue comes from the immediately preceding fresh read only. For reported barcode g its partner b is g+1 for even g and g−1 for odd g. Its observed probabilities are

```
Q_t[g] = (1 − bleed[g]) L_t[g] + bleed[g] L_t[b].
```

Mixing happens **after** the respective true gates have applied their own detector settings and binning. Conditional on the recorded totals, all treated and reference histograms are independent multinomial samples given the latent state, using Q_t for treated counts and the untreated law above for reference counts. Detectors have no paired events. No further filtering or background terms apply.

## Acceptance

Every endpoint must satisfy all of these inequalities, with at most 1e−8 absolute violation per scalar. Comparisons use the submitted values without repair.

* 0 ≤ s ≤ 3 and every reconstructed marker is nonnegative.
* Each cell's distances are nondecreasing in dose index at fixed time and in time at fixed dose, starting at zero.
* For every gate, time and dose, the reconstructed scores −phi(y) are nondecreasing in untreated rank order. Ties are allowed.

Relabeling cells within each gate must relabel the returned distances identically on tie-free plates. Two probe runs receive the first two intervals of two other plates A and B. One receives B followed by A with the cell axis reversed, the other A followed by B. After undoing reversal the maximum absolute difference must be ≤ 1e−8 on both plates. Each run has a 120 s limit. A separate construction probe (60 s) requires inherited constructor, field and transport methods, an LBNN potential, identical source and absolute agreement within 1e−12 with Geometry for score, direction and transported markers. The construction probe uses only the constructor and geometry. Each streaming probe uses the scored interface.

A missing, malformed or nonfinite result, exception, interface violation or timeout fails the task. The complete scored synchronous stream, including generation and scoring, has a 600 s wall limit on two CPUs. The runner has a peak resident memory budget of 3072 MiB. The verifier has 720 s overall. No speed bonus.

Let e_t[d,i] be submitted minus true endpoint distance within a gate, with e_−1 = 0. Use the following six errors separately for each gate and interval. RMS means square root of the equally weighted arithmetic mean of squares. Differences are raw, without wraparound or spacing normalization.

* **Miss** is RMS of max(−e_t, 0) over nine doses and N representatives.
* **Work** is RMS over doses of the mean of e_t over representatives. For each dose this signed mean is the error in average transport distance from untreated cells. Equivalently it is the error in the population shift of the mean neural score, using every representative with equal weight.
* **Local** is RMS of adjacent differences of e_t along untreated rank, over N−1 pairs and all doses.
* **Dose** is RMS of e_t[d+1,i] − e_t[d,i] over the eight dose intervals and all representatives.
* **Flux** is RMS of e_t − e_(t−1) over doses and representatives. It measures error in the amount converted during this interval, including the first.
* **Excess** is RMS of max(e_t, 0) over all doses and representatives. Both one-sided errors include zeros in their denominators.

Each regime contains five independent plates. Average each error arithmetically over all 2800 gate-intervals in that regime. The pooled error is the RMS of the four regime errors for the metric. Every regime and the pool must meet all six corresponding ceilings, using unrounded float64 comparisons (≤) with no added tolerance. Reward is 1 for complete success and 0 otherwise.

All plates are synthetic. Regimes are interleaved and their names are never inputs. The common protocol includes a loading pulse, near washout, stronger rechallenge, reduced exposure and a final pulse. Samples span roughly 74–100% of each interval. Untreated scores span about three units per gate, bin spacing is roughly a quarter unit, detector deviations are about 0.15–0.26 and treated histograms have around 20,000 events. Barcode contributions vary between 0.04 and 0.28. Reference histograms typically have several hundred events.

* **Capture shift** has stronger phenotype selection.
* **Optical jump** has larger baseline offsets and frequent abrupt resets.
* **Crowded wells** combines greater dose overlap with about twice the usual 15% acquisition residue after loading.
* **Sparse reference** combines broader blur with roughly 130–270 events per untreated histogram.

|Operating regime|Miss|Work|Local|Dose|Flux|Excess|
|---|---:|---:|---:|---:|---:|---:|
|Capture shift|0.015047|0.016719|0.004338|0.009143|0.021711|0.016201|
|Optical jump|0.014540|0.016447|0.004057|0.008787|0.020970|0.015080|
|Crowded wells|0.017131|0.018784|0.004683|0.010794|0.024161|0.018612|
|Sparse reference|0.017665|0.022488|0.004747|0.010316|0.026736|0.019516|
|Pool|0.015911|0.018435|0.004380|0.009605|0.023089|0.017138|
