# Causal recovery of irreversible single-cell responses

## Deployment

Implement `Transport(Geometry).fit_distance_function(self, data)` in `/workspace/panel/ot.py`. Put all helpers there. Keep the inherited geometry, including its constructor, network, direction, score and transport method, unchanged. The verifier stages only that file with the byte-checked `panel/__init__.py`, `panel/geometry.py`, `panel/layers.py`, `panel/models.py` and `run.py`. It ignores extra workspace files. Use installed packages and the given arrays alone. Run deterministic CPU computations in the runner process, offline, with no external models, reading of grader files or other processes, package writes or interference with the runner or its streams.

One process serves 24 plates. Each plate has five successive intervals numbered 0 through 4. The runner constructs a fresh Transport with the first packet of a plate and calls the method on that same packet. For the remaining intervals it calls the same instance once per new packet. You may retain information within that plate only. Return a finite NumPy ndarray with native float64 dtype and shape (112,9,40) in gate, dose track, **original input cell** order. Each entry is the cumulative travel distance at the **end of the current interval**. It is final when returned. The next packet, including its protocol settings, is withheld until the entire response has been received. No feedback, lookahead, padding, backfill or revisions.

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

## Event law

Define P_t(S) for any distance field S by the following fresh acquisition in interval t. In gate g, well w, choose dose index 2j with probability mix[w,j] for j = 0,…,4. The four odd tracks never contribute events. Choose a representative uniformly in the true gate. For y at this S, detector 0 reads −phi(y), detector 1 reads reporter[g] dot y + bias[g]. Add independent zero-mean Gaussian noise of standard deviation sigma[g,p] to detector p. Bin by edge[g,p] extended on the left and right with negative and positive infinity. Bins include the lower boundary and exclude the upper. Both tails are retained. P_t(S) is the resulting array of exact marginal bin probabilities averaged over these choices.

Let H_t = P_t(s(fraction × dt)) and H_−1 = 0. The event distribution before barcode mixing is L_t = (1 − carry) H_t + carry H_(t−1). The old events use their original well, dose mixture and bin indices. Residue comes from the immediately preceding fresh read only. For reported barcode g its partner b is g+1 for even g and g−1 for odd g. Its observed probabilities are

```
Q_t[g] = (1 − bleed[g]) L_t[g] + bleed[g] L_t[b].
```

Mixing happens **after** the respective true gates have applied their own detector settings and binning. Conditional on the recorded totals, each count vector is an independent multinomial sample with its Q_t probabilities. Detectors have no paired events. No further filtering or background terms apply.

## Acceptance

Every endpoint must satisfy all of these inequalities, with at most 1e−8 absolute violation per scalar. Comparisons use the submitted values without repair.

* 0 ≤ s ≤ 3 and every reconstructed marker is nonnegative.
* Each cell's distances are nondecreasing in dose index at fixed time and in time at fixed dose, starting at zero.
* For every gate, time and dose, the reconstructed scores −phi(y) are nondecreasing in untreated rank order. Ties are allowed.

A missing, malformed or nonfinite result, exception, interface violation or timeout fails the task. The complete synchronous stream, including generation and scoring, has a 600 s wall limit on two CPUs. The runner has a peak resident memory budget of 3072 MiB. The verifier has 720 s overall. No speed bonus.

Let e_t[d,i] be submitted minus true endpoint distance within a gate, with e_−1 = 0. Use the following six errors separately for each gate and interval. RMS means square root of the equally weighted arithmetic mean of squares. Differences are raw, without wraparound or spacing normalization.

* **Cell** is RMS of e_t over nine doses and N representatives.
* **Mean** is RMS over doses of the Euclidean norm of the mean over representatives of predicted minus true 48-marker vectors. There is no division by marker count.
* **Local** is RMS of adjacent differences of e_t along untreated rank, over N−1 pairs and all doses.
* **Dose** is RMS of e_t[d+1,i] − e_t[d,i] over the eight dose intervals and all representatives.
* **Flux** is RMS of e_t − e_(t−1) over doses and representatives. It measures error in the amount converted during this interval, including the first.
* **Detector** is the square root of half the mean over the six well-detector combinations of the sum over 24 bins of (√P_t(predicted endpoint) − √P_t(true endpoint))². This is a hypothetical fresh endpoint read with the current mix, before carry and barcode mixing. Histograms have equal weight regardless of depth.

Each regime contains three independent plates. Average each error arithmetically over all 1680 gate-intervals in that regime. The pooled error is the RMS of the eight regime errors for the metric. Every regime and the pool must meet all six corresponding ceilings, using unrounded float64 comparisons (≤) with no added tolerance. Reward is 1 for complete success and 0 otherwise.

The regime names identify acquisition conditions for reporting. They are never inputs. The balanced protocol includes a loading pulse, near washout, stronger rechallenge, reduced exposure and a final pulse. Sampling can move from the boundary into the interval. Stresses include broader optical blur, more overlapping well compositions, lower event yield, lower C with slower relaxation, higher C with faster relaxation, steeper cooperativity and increased acquisition residue. Barcode separation varies throughout. The input arrays govern every realized setting. Typical controls span about three score units per gate, bin spacing is about a quarter unit, detector deviations are roughly 0.13–0.29, and each histogram has order 20,000 events. The tests use synthetic plates exclusively.

|Operating regime|Cell|Mean|Local|Dose|Flux|Detector|
|---|---:|---:|---:|---:|---:|---:|
|Balanced|0.02001|0.00753|0.00450|0.00927|0.01657|0.00736|
|Broad blur|0.02242|0.00793|0.00525|0.01044|0.01808|0.00679|
|Dose overlap|0.02310|0.00770|0.00501|0.01102|0.01936|0.00739|
|Low depth|0.02447|0.00863|0.00533|0.01107|0.01993|0.00832|
|Sensitive slow|0.02030|0.00813|0.00447|0.00944|0.01688|0.00767|
|Resistant fast|0.02124|0.00812|0.00474|0.01004|0.01807|0.00728|
|Steep|0.02036|0.00799|0.00443|0.01061|0.01738|0.00738|
|High residue|0.02158|0.00656|0.00491|0.00879|0.01830|0.00794|
|Pool|0.02173|0.00784|0.00484|0.01012|0.01810|0.00753|
