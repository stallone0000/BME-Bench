# Functional connectivity recovery

This is an offline research phantom. The signal represents fractional BOLD response in percentage points at a reference echo time of 30 ms. A value of 1 means a one percent change. The target is the clean response on a common time grid and the signed functional connectivity (FC) of its atlas parcels. There are no diagnostic labels.

## Entry points

The fixed instrument in `acquisition.py` and `experts.py` calibrates three log echoes with a polarity-specific navigator and network gains. These two files must remain byte-for-byte unchanged. Its output is the only measurement supplied to the model. The evaluator calls `acquisition.reconstruct(signal, scan)`. Repair the following methods in the supplied modules. Both classes must be constructible without arguments.

* `Connect_gen.Conn_gen.coff(self, signal, scan)` returns `(series, context)`. The complete estimate `series` has shape (T,V), including censored samples. The context may be any in-memory object needed by the refinement stage, including None.
* `Connect_gen.Conn_gen.batch_corrcoef(self, x)` takes (B,N,V) in time-major order within each batch element and returns (B,V,V) temporal Pearson correlations. It is called with (1,T,V) and (5,T/5,V).
* `Connect_gen_f.generator` is callable as a PyTorch module. Its `forward(self, individual, scan, series, context)` returns `(subject, cohort)`. Here `individual` stacks the six preliminary correlations above. Each returned array has shape (6,V,V). Index 0 always refers to the entire scan. Indices 1 through 5 are disjoint consecutive windows in acquisition order, each 40 samples in evaluation. The subject output estimates the correlations of this particular clean run. The cohort output estimates reproducible connectivity in matched independent runs.

The wrapper returns `series, individual, subject, cohort`. All four must be finite NumPy ndarrays of dtype float64, with the stated shapes. Array indices start at zero. Use inputs read-only. Do not access the verifier, other cases, targets or any external services. Process scans independently, deterministically and in memory. Helpers may live under /workspace. No alternate script or saved prediction file is evaluated.

## Measurement and reference conventions

Each scored scan has T=200 frames, TR=1 s, V=160 parcels, L=60 response columns, Q=9 nuisance channels and K=14 available spatial covariance patterns. The smoke check uses smaller dimensions. All real data arrays are NumPy float64, indices are int64 and masks are Boolean. Matrices use the same parcel order throughout a scan. The order, response shapes and library vary between scans.

| Input | Shape | Meaning |
|---|---|---|
| signal | T,V | Calibrated mixed observation, zero where censored |
| scan['network'] | V | Membership in six networks, IDs 0 to 5 for cerebellar, cingulo-opercular, default mode, occipital, frontoparietal and somatomotor |
| scan['basis'] | T,L | Dimensionless temporal response profiles on the common grid, including undershoots and overlap across windows |
| scan['block'] | L | Recruitment interval ID for each response column, consecutive IDs from zero |
| scan['library'] | K,V,V | Positive definite spatial covariance matrices for response amplitudes, unit diagonal in squared percentage points |
| scan['shift'] | V | Fractional offset in [0,1) TR of each source parcel |
| scan['index'] | T,V,3 | Source parcel indices for each acquisition row |
| scan['mix'] | T,V,3 | Corresponding nonnegative partial volume fractions, sum one along the last axis |
| scan['nuisance'] | T,Q | Scaled drift, motion, spin history and physiological regressors in percentage points |
| scan['sigma'] | T,V | Standard deviation of ordinary readout noise in percentage points |
| scan['valid'] | T,V | True for retained acquisition rows. Retained samples can contain spikes |

The clean series X is a linear combination of the supplied temporal profiles. Each column has one random vector of amplitudes across the atlas. Vectors are independent zero-mean multivariate normal draws conditional on their recruitment pattern. All columns with the same block ID share one unknown library member as their covariance. Different blocks may reuse a member, including after a gap. Block IDs do not identify library entries. The schedule is common across parcels, and a reporting window can span several recruitment intervals. Profile tails extend beyond their nominal intervals.

For acquisition frame t, a source parcel with offset f contributes the linear interpolation of its clean values at t and t+1 with weights 1−f and f. Clamp the second time index to T−1. Each observed parcel measures the sum of its three indexed contributions with their specified fractions. Repeated indices contribute separately. An additive nuisance term follows spatial mixing. Each observed parcel has its own independent standard normal coefficient for each nuisance column, constant across time. Ordinary independent zero-mean Gaussian noise has the given samplewise scale. Unmarked sparse transients add large errors of either sign. Censoring can remove isolated rows, entire frames or long regional intervals. Zero fill has no measurement meaning. The target excludes all these acquisition effects. The mask indexes acquisition rows even when those rows mix several sources.

For the cohort target, 24 independent clean runs have the same profiles and block-to-pattern assignment as the subject, with fresh amplitudes. For each of the six time ranges, subtract each run's own per-parcel mean over that range. Pool the resulting time rows across runs and take their Pearson correlation. These held-out realizations are unavailable at inference. Estimate the resulting population pattern from the provided scan. The separate subject target uses the single realized clean X.

## Acceptance

For a time-by-parcel matrix, Pearson correlation is the inner product of the two time columns after each has been centered on its own temporal mean and divided by its Euclidean norm. The preliminary matrices must agree entrywise with that definition on `series` to absolute tolerance 1e-7. A constant time column in any range is invalid. Every absolute series value must be at most 10 percentage points. Each subject and cohort matrix must have absolute entries at most 1+1e-7, unit diagonal and transpose agreement to maximum absolute error 1e-7, and minimum eigenvalue at least −1e-7 (symmetric eigensolver, lower triangle). Every scan must satisfy all checks.

RMS means square root of the arithmetic mean of squared entries, giving each selected scalar equal weight. Let D be subject output minus the six target Pearson matrices of X. Let E be cohort output minus the six pooled repeat targets. Use strict upper triangles for edges. Define A as the V by 6 membership indicator with each column divided by its sum.

| Axis | Error for one scan, smaller is better |
|---|---|
| Retained | RMS of series − X at true entries of valid |
| Censored | RMS of series − X at false entries of valid |
| Run | RMS of edges of D[0] |
| Windows | RMS of all edges of D[1] through D[5] together |
| Change | RMS over all 4 × 6 × 6 entries of Aᵀ (D[j+1] − D[j]) A for j from 1 through 4, including diagonal network pairs |
| Cohort | RMS of all edges of E[0] through E[5] together |

Each of 12 hidden acquisition regimes contains two scans. For every axis take the RMS of the two scan errors for each regime. The pooled error is the RMS of the 12 regime errors. All six pooled limits and all 72 regime limits are inclusive and mandatory. No rounding before comparison. Regime labels below identify score rows only and are unavailable to the model.

| Regime | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.1727 | 0.2587 | 0.0397 | 0.0917 | 0.0272 | 0.0761 |
| R02 | 0.1491 | 0.2844 | 0.0449 | 0.1084 | 0.0291 | 0.0820 |
| R03 | 0.1909 | 0.3185 | 0.0478 | 0.1112 | 0.0296 | 0.0784 |
| R04 | 0.1588 | 0.2887 | 0.0408 | 0.0915 | 0.0260 | 0.0796 |
| R05 | 0.1731 | 0.2780 | 0.0411 | 0.0949 | 0.0254 | 0.0803 |
| R06 | 0.1495 | 0.2547 | 0.0365 | 0.0849 | 0.0236 | 0.0796 |
| R07 | 0.1614 | 0.2660 | 0.0411 | 0.0967 | 0.0311 | 0.0802 |
| R08 | 0.1562 | 0.3385 | 0.0438 | 0.1009 | 0.0232 | 0.0808 |
| R09 | 0.1453 | 0.2665 | 0.0366 | 0.0836 | 0.0226 | 0.0801 |
| R10 | 0.1460 | 0.2571 | 0.0388 | 0.0880 | 0.0329 | 0.0790 |
| R11 | 0.1798 | 0.2862 | 0.0434 | 0.0990 | 0.0311 | 0.0803 |
| R12 | 0.2072 | 0.3076 | 0.0524 | 0.1196 | 0.0311 | 0.0787 |
| Pooled | 0.1669 | 0.2849 | 0.0425 | 0.0981 | 0.0280 | 0.0796 |

The score is binary. Any failed check, exceeded limit, exception or timeout yields 0.0. Meeting all requirements yields 1.0. Use CPU only, at most two cores, and stay within 3 GiB total including evaluation. The verifier allows 570 seconds for the entire evaluation inside a 600-second outer timeout. The supplied image has Python 3, NumPy, SciPy and CPU-accessible PyTorch. The single miniature `python3 smoke.py` example checks the call and returned array schema only.
