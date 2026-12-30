# Paired perfusion reconstruction

## Submission and execution

Edit both `core/preprocessing.py` and `core/roi_fit.py` in place. Implement
`recover_input(data)` and `fit_scan(data, arterial)` in those respective modules.
The grader checks that both source files changed. It runs a fresh Python 3 process
with only those files, the original `pipeline.py`, the original two model files and
the data for one batch. The latter three sources are checked byte for byte.
Helpers can live in either editable file. Packages are those installed in the image.
Use regular source files, without symlinks. No other submission files load. Run deterministically, in memory, with no network,
subprocesses, inspection of grader files, changes to inputs or overrides of reporting
code. Up to four batches can run concurrently in a container limited to two CPU cores, with one BLAS thread per worker.
The verifier has 900 seconds, including an 880-second grading process limit. The grader checks aggregate resident memory at most 3 GiB by sampling
its own and active workers’ resident page counts and summing them, including
shared pages once per process. Its internal batch deadline is 865 seconds.

`pipeline.report` calls the first function and passes its result unchanged to the
second. Return ordinary finite NumPy float64 arrays. Both calls can use the entire
acquisition. This is an offline inverse problem. There are no causal cutoffs,
feedback from scoring or learned weights supplied. The small interface example in
`smoke.py` has illustrative values only.

## Data dictionary

B independent strips, R disjoint ordered regions per strip, T equally spaced
samples. Graded batches have B=36, R=32, T=60. All indices start at zero. Each strip
is a different phantom with its own injection. The protocols and tissue population
are common across a batch. Regions carry equal scoring weight. All values are float64 except int64 lag. Scalars are
zero-dimensional arrays.

| Key | Shape | Meaning |
|---|---|---|
| scan | B,R,2,T | Observed tracer concentration in calibrated units. NaN means missing. Negative finite observations are possible. |
| panel | B,40,T | Co-registered upstream vessel candidates in the same clock and units, shared by both runs |
| prior | B,R,4 | Noisy steady flow F, volume V, delay d and delayed fraction s in that order |
| lag | B,R | Additional travel time of the delayed branch, integer frames |
| psf | B,R,2,T,2 | Known left and right weights for each detector row, run and frame |
| dt | scalar | Sampling period in seconds |
| sigma | scalar | Standard deviation of independent detection noise in concentration units |
| reset | 3 | Initial discharge divided by steady inflow in each of the two observed runs and a third unobserved run |

Time zero is both the instant of pressure reset and the first recorded sample.
Runs are independent resets with identical physiology and injected waveform.
Sample n is at n times dt. Frames run from 0 through T−1 inclusive. There is no frame centering or additional acquisition lag.
Increasing region index is rightward. Strips have no adjacency to one another.

## Outputs and forward semantics

1. `recover_input` returns `arterial[B,T]`, nonnegative, first sample zero and
   maximum one on each strip (absolute tolerance 1e-10 on those two equalities).
2. `fit_scan` returns `parameters[B,R,7]`. Column order and inclusive output
   bounds are below. The listed units apply to all occurrences of a quantity.

| Column | Parameter | Units | Allowed |
|---|---|---|---|
| 0 | steady inflow F | mL per 100 g per minute | 3–140 |
| 1 | distribution volume V | mL per 100 g | 0.18–13 |
| 2 | vascular relaxation time tau | seconds | 2–40 |
| 3 | local inlet amplitude A | concentration units | 0.25–2.5 |
| 4 | direct delay d | frames, real | 0–7 |
| 5 | delayed branch fraction s | dimensionless | 0–1 |
| 6 | intravascular signal fraction h | dimensionless | 0–0.4 |

The fixed models and reporting layer define the forward experiment. For each region,
the direct branch carries the strip curve delayed by d frames. The second carries
it delayed by d plus lag. Samples at noninteger source indices use linear interpolation
between adjacent samples. Samples before frame zero are zero. No wrap, reflected
padding or tail continuation occurs. At integer indices use the recorded sample exactly. The local inlet U is A times the mixture with
weights 1−s and s, without further normalization.

The reporting layer uses per-second flows, unit resistance and the supplied initial
discharge ratios. Both outlet relaxation and tracer storage start at frame zero,
with zero tracer. Discharge and inlet are held at their left sample over each
interval for the tracer step. For tracer updates only, use at least 0.02 times steady inflow
as the effective discharge. Initial discharge can be zero. The CBF map
uses the original discharge without this floor. The last sample
is reported, with no extra update. `states[B,R,3,T]` contains the resulting tissue
curves C, before any measurement effects. The three `maps[B,R,3]` columns are
CBF (mean discharge over the last max(3, floor(T/5)) samples of run 0, including frame T−1, converted
to per-minute units), CBV (V), and MTT (60 CBV / CBF in seconds).
No spatial redistribution is applied. A tied peak affects only the maximum value,
and no scoring step selects a peak index.

## Acquisition uncertainties

The following describes the phantom family, including uncertainty scales. Particular
regime settings, realizations and truth are withheld. No exact tissue atlas or
manual arterial labels are available.

* dt is 0.8–1 s. Each upstream waveform comprises a first pass and a smaller
  recirculation pulse, then normalization by the sampled maximum. Each pulse
  has profile x³ exp(−x) for positive x and zero otherwise, where x is elapsed
  seconds since its onset divided by width. First onset is 3–5 s and width
  0.8–2.2 s. The second starts 7–13 s later, with width 1.62 times the first and
  relative coefficient 0.05–0.4.
* Each panel row has roughly two chances in three of containing the upstream
  waveform directly. Other rows contain a 35–100% admixture of a later,
  broader unit-peak single return pulse. All have independent Gaussian noise
  of standard deviation 0.016 and occasional additive spikes. Panel ordering
  has no meaning. There is no guaranteed majority in a given strip.
* Tissue alternates between higher and lower flow with a contiguous hypoperfused
  territory. Typical F is 9–86, 60 V/F is 2.6–16 s, tau is 4–26 s and log A is
  centered at zero with standard deviation about 0.13. Lag spans 2–8 frames.
  The delayed fraction and direct delay can both increase in the affected
  territory. Typical direct delays are 0–5.5 frames and fractions 0.04–0.88.
  The vascular fraction varies slowly about a batch-specific level, roughly
  one oscillation across a strip with amplitude 0.016–0.032, random phase
  and local scatter of standard deviation 0.005. Typical h is 0.01–0.25.
  Each prior differs from truth by independent centered Gaussian noise
  with standard deviations 0.23 and 0.08 in natural log F and log V,
  0.85 in d and 0.19 in s. Prior values are not censored.
* In each observed run, the local signal is (1−h) C + h U with an additive
  offset and linear drift. These are independent per region and run, with
  Gaussian coefficients of mean zero and standard deviations 0.016 for the
  constant and 0.013 for the coefficient of 2n/(T−1)−1.
* Detector row i observes this signal from i−1, i and i+1 with respective
  weights left, 1−left−right and right from that row's psf. Out-of-strip weights
  are zero. No time interpolation is applied here. After mixing, independent
  centered Gaussian noise of scale sigma and intermittent motion artifacts
  are additive. Artifact excursions can reach about 0.18, with a constant
  additive offset per affected detector row and run over a three-frame
  acquisition block. Blocks begin at frames 0, 3, 6 and so on in each run.
  Adjacent blocks may both be affected. Motion has incidence up to about 30% during passage.
  Independent dropouts can remove up to about 10% in expectation. Missing
  observations do not interrupt physical evolution.

## Grading

All states must be nonnegative, all maps positive. Independent replay must agree
with every state and map to absolute error at most 1e-8. The absolute residual
of MTT times CBF minus 60 CBV must be at most 1e-8 per region. Invalid modules,
shapes, numbers, bounds or physical invariants fail the entire suite.

The following are errors relative to noiseless phantom truth (superscript ⋆). Norms over
time include every sample, even when the scanner dropped a frame. Each row is
averaged arithmetically over all B times R regions. All logarithms are natural.

| Axis | Error per region |
|---|---|
| Passage | Mean over runs k=0,1 of sqrt(Σ w (C_k−C⋆_k)² / Σ w (C⋆_k)²), using w[n] = 0.2 + 0.8 arterial⋆[n] of that strip |
| Transit | abs(log(MTT / MTT⋆)) |
| Storage | abs(log(tau / tau⋆)) |
| Arrival | dt times abs((d−d⋆) + lag (s−s⋆)) in seconds |
| Response | Euclidean norm of (C₂−C₀)−(C⋆₂−C⋆₀) divided by Euclidean norm of C⋆₂−C⋆₀ |
| Flow | abs(log(CBF / CBF⋆)) |

All denominators are positive. Pool by the unweighted arithmetic mean of the
12 regime scores on each axis. Each regime score is the arithmetic mean of ten
independent batch scores under the same acquisition settings. Reward is 1.0 exactly when all checks pass
and every pooled and individual error is less than or equal to its limit
without rounding. Otherwise reward is 0.0. Regime numbers refer to grading
order only and are not provided to either function.

| Limit | Passage | Transit | Storage | Arrival (s) | Response | Flow |
|---|---:|---:|---:|---:|---:|---:|
| Pool | 0.003938 | 0.005830 | 0.004292 | 0.021740 | 0.006011 | 0.076341 |
| 1 | 0.004069 | 0.005744 | 0.003691 | 0.024941 | 0.005201 | 0.076792 |
| 2 | 0.003474 | 0.005699 | 0.004043 | 0.021347 | 0.005219 | 0.075856 |
| 3 | 0.003417 | 0.005098 | 0.002751 | 0.016631 | 0.003881 | 0.076962 |
| 4 | 0.005183 | 0.006228 | 0.005744 | 0.021948 | 0.007527 | 0.076134 |
| 5 | 0.003177 | 0.005356 | 0.002840 | 0.018456 | 0.004086 | 0.075184 |
| 6 | 0.003723 | 0.005591 | 0.003426 | 0.015689 | 0.004319 | 0.075841 |
| 7 | 0.003956 | 0.006229 | 0.004839 | 0.026144 | 0.006840 | 0.076352 |
| 8 | 0.003005 | 0.005286 | 0.002881 | 0.017913 | 0.003700 | 0.076597 |
| 9 | 0.006113 | 0.007854 | 0.010169 | 0.032183 | 0.015417 | 0.076215 |
| 10 | 0.003582 | 0.005432 | 0.003288 | 0.018170 | 0.004728 | 0.076811 |
| 11 | 0.003476 | 0.005285 | 0.003304 | 0.013984 | 0.004045 | 0.076995 |
| 12 | 0.004077 | 0.006121 | 0.004537 | 0.033604 | 0.007183 | 0.076358 |
