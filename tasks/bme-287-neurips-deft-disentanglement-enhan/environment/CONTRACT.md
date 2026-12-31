# EEG observation adapter

## Submission and execution

Edit the tail of `model.py` after the line `    # BEGIN EDITABLE`. Maintain the static method
`GaussianBranchDisentangler.prepare(eeg, maps, calibration)`. The prefix including the marker and its LF is byte-checked. Local Python helpers are allowed. Work in /workspace. Only the integrated method counts. Use deterministic CPU computation with the supplied inputs and installed packages. No network, accelerators, checkpoints, verifier access, interprocess data exchange, retained cohort data, workspace writes during verification or stdout from the submission. The verifier compares workspace file paths, sizes and modification times before and after execution, excluding Python bytecode and `__pycache__`.

The harness imports the class once, then calls the method under torch.no_grad once per cohort. An isolated process executes the fixed deployment code. The last cohort is also replayed as the first call in a fresh worker. The largest absolute difference over all three returned float32 arrays must be at most 1e-5. The same interface, silence and workspace rules apply on replay.

Two CPUs, 4096 MiB container memory and 8192 MiB storage are allocated. The verifier has 600 s wall time including generation, scoring and replay. Each worker must start and report import success within 30 s. The 12 original prepare calls together have 240 s of elapsed time. Each request including array I/O must return within 70 s or the remaining prepare budget with a 5 s floor, whichever is smaller. Replay has its own 70 s. The sum of verifier peak RSS and the larger worker peak RSS sampled at response time must be at most 3072 MiB (Linux ru_maxrss in KiB divided by 1024).

Inputs are read-only C-order float32 NumPy arrays. Each cohort contains independent subjects with one trial each. The 96 calibration and 512 query trials have the same acquisition conditions and disjoint subjects. There is no pairing between these two groups, no subject key and no meaning to trial order. The small smoke batch uses two of each and checks shapes and finiteness only.

| Argument | Shape | Meaning |
|---|---|---|
| eeg | B × 16 × 16 × 200 | query trials, windows, electrodes, samples in microvolts |
| maps | B × 16 × 5 | nominal individual sensor fields, electrode by source |
| calibration | tuple of four arrays | (eeg, maps, C, S) for the calibration subjects in corresponding row order |
| calibration C | K × 16 × 6 | clean response coordinates |
| calibration S | K × 6 | clean resting profiles |

B denotes query count and K denotes calibration count. Trial, window, electrode, sample and feature indices start at zero. Sample j in window w occurs at w + j/200 seconds. Every window covers [w,w+1) with no overlap or padding. Use all 16 windows offline. No samples connect different trials. The fixed recurrence resets before window 0 and advances in increasing w. There is no delay correction, alignment search or extrapolation for grading.

## Physical and latent coordinates

The phantom represents two simultaneous rhythms in three broad sensorimotor fields. Electrode order is a four by four grid in frontal to parietal rows, left to right within each row. Columns 0, 1 and 2 of maps are left, midline and right cortical contributions. Columns 3 and 4 carry frontal ocular and temporal muscle interference. Each nominal column has unit absolute peak. These fields can overlap strongly and can have negative lobes. Only the three cortical columns remain exact throughout the trial.

Each source is a signed waveform in microvolts. Within each patch the only source frequencies are integers 8 through 12 Hz (lower band) and 18 through 22 Hz (upper band), endpoints included. Both sine and cosine components occur. Spectral shapes and interference strengths vary. The sources have independently randomized carrier phases. Their envelopes can overlap, and their realized waveforms need not be orthogonal. Band amplitude is time-domain RMS of the entire clean band waveform over the 200 samples with divisor 200. Interference can burst in both bands at once.

The six coordinates in order are lower-band left, midline, right, then upper-band left, midline, right. Define the reference RMS vector R = (8,8,8,5,5,5) microvolts. For clean cortical RMS A the dimensionless log amplitude Z = ln(A/R) obeys

    Z[w,d] = S[d] + exp(0.5 S[d]) C[w,d].

All logarithms are natural. S is constant within a trial. C is exactly zero at windows 0,1,2,14,15. Windows 3 through 13 inclusive can carry lateralized or central suppression, rebound and other variability. Timing and strength vary across subjects. Responses in the two bands can differ in latency. An additional local increase or decrease can occur in just one band, including on the less responsive side. Clean S lies in [−1,0.8] and clean C in [−1.4,0.9]. There are no event labels. The task is to recover both factors despite unknown mixing gains, noise and source interference. Calibration targets fix their scales, signs and channel order.

## Instrument model

All operations below act within a patch. For band b let X_b be the 5 × 200 source matrix with cortical amplitudes A and the two interference rows. M is the supplied 16 × 5 map. Write it as [F, N], with three cortical and two nuisance columns. The actual field matrix is [F, N + F H_w]. There is no rescaling of its columns. Before replacement faults the 16 × 200 recording is

    Y = diag(g) L (sum_b f_b exp(s_b t_w) [F, N + F H_w] X_b + P)
        + ones(16,1) q + U + E.

Here s_b is +1 in the lower band and −1 in the upper band. The clean RMS targets refer to the first three rows of X_b before any field mixing or filtering.

All unobserved quantities may vary across trials unless explicitly shared. The protocol specifies the physical constraints below. The joint distribution, assignments and particular draws are unknown.

* H_w is a hidden 3 × 2 array of signed projections of the two artifact fields onto the three cortical fields. The same projection acts on both bands. Entries remain in [−0.52,0.52]. A trial can have two postures with a common boundary at an integer window in 4 through 12. Some entries can persist. A small random walk with independent, zero-mean Gaussian increments of standard deviation 0.009 acts throughout, including across the boundary, with the sum of posture offset and walk clipped to the entry bounds. The electrical bridge change need not coincide with the posture change. Even noise-free pilot signals carry no direct measurement of H_w.
* The private log tilt t_w is zero except for at most one interval of 2 through 6 consecutive windows starting in 3 through 11 and ending no later than window 13 inclusive. In that interval a signed level of magnitude 0.115 through 0.255 has per-window deviations of at most 0.018 in absolute value. The two private band multipliers have product one. This equalizer acts on all five sources. It has no effect on the test waveform, common pickup or electrode-local bursts. Onset can coincide with posture changes or motor activity.
* The positive band responses f_b are shared across an entire cohort, including calibration. They are constant within four consecutive epochs starting at windows 0, 3–5, 7–9 and 11–13 respectively (integer ranges inclusive). Each band uses each nominal log level −0.16, −0.07, 0.07, 0.16 once in unknown order with up to 0.03 absolute log deviation per epoch. The nominal levels of the two bands are opposite within each epoch. These responses do not affect P.
* P is a known test waveform injected at the electrode inputs. Form W starting from [1] and replacing W with the block matrix [[W,W],[W,−W]] three times. For zero-based electrode e = 4r+c, use row (r+2c) mod 5 of W. For sample j define v(j) as the eight entries cos(2πkj/200), sin(2πkj/200) in that order for k = 31,37,43,49 Hz in increasing order. Then P[e,j] = 2.25 sqrt(2/8) times the dot product of that row with v(j), in microvolts. Phase resets at each patch.
* L is the identity except for disjoint pairs of horizontally or vertically adjacent electrodes. Each pair has the symmetric block [[1−h,h],[h,1−h]] with h in [0.13,0.36]. This mixing conserves the pair sum. Pairings and strengths are fixed until a trial-specific change at a window from 4 through 12 inclusive, then fixed again through window 15. Some pairs may persist. Up to six pairs can be present at once.
* g contains positive electrode gains. Natural log gains lie in [−1,1] with unknown absolute level. Smooth drift, electrode-specific offsets and jitter coexist with a possible jump at the bridge change and an independent common gain step at a window from 3 through 13. No unit-mean constraint applies.
* q is additive pickup common to all electrodes. It occupies both source bands with 5–9 microvolts RMS per band. U can add an isolated burst on at most one electrode per window in the same bands (4–22 microvolts RMS per band). These terms do not affect the test frequencies. Before faults, E is independent zero-mean Gaussian white amplifier noise with cohort-specific standard deviation 1.65–2.00 microvolts.
* Up to six electrode rows per window can instead be replaced completely by a constant or broadband artifact with optional step. Replacement artifacts may cluster or persist across windows and erase the test waveform. There is no fault mask.

Each of four regimes has three independent cohorts. All include the posture and private tilt processes. Wet emphasizes conductive bridging, motion emphasizes contact instability and bursts, overlap emphasizes spatially overlapping interference, and rapid combines signed fields, short responses and low signal levels. Regime labels are unavailable to the adapter. Trial-level instrument states and actual artifact fields are hidden even in calibration. Calibration C and S describe the clean cortical signals before all instrument effects.

## Return value and frozen path

Return a Python tuple (grid, prior, logp) of real floating NumPy arrays or CPU floating tensors. Values are converted to float32 before checks. All must be finite.

| Output | Shape | Inclusive range | Interpretation |
|---|---|---|---|
| grid | B × 1 × 16 × 6 | [-5,5] | calibrated mixed observations in Z coordinates, singleton group axis |
| prior | B × 6 | [-2,2] | initial subject estimate in S coordinates |
| logp | B × 16 × 6 | [-7,7] | natural log of diagonal observation precision in inverse squared log-amplitude units |

The scored outputs are exactly (Ĉ, Ŝ) from a fresh
`GaussianBranchDisentangler(6, num_transition_components=2, remove_gate_init=6).eval().decode(grid, prior, logp)`
per cohort with float32 CPU tensors and torch.manual_seed(0) before construction. The supplied source defines the entire transformation. Each coordinate must be finite and satisfy |Ĉ| ≤ 4, |Ŝ| ≤ 2 and |Ẑ| ≤ 4 where Ẑ is reconstructed from Ĉ and Ŝ by the relation above. These hard limits apply even to faulty windows. They bound physically implausible excursions in this phantom.

## Acceptance

The grader promotes posterior outputs and clean float32 targets to float64 before physical bounds and scoring. Define D = Ĉ − C and compute Z from clean C and S. For each error below take the square root of the arithmetic mean of all selected squared scalar residuals over trials and the indicated indices. Every cohort contains both suppressed and quiet coordinates. All window ranges below include both endpoints.

| Error | Residual and selection |
|---|---|
| Suppression | D where C < −0.35 |
| Subject | Ŝ − S over all six coordinates |
| Change | D[w] − D[w−1] for w = 1 through 15, all coordinates |
| Lateralization | D[w,d] − D[w,d+2] for d in {0,3}, w = 3 through 13 |
| Reconstruction | Ẑ − Z over all windows and coordinates |
| Quiet | D where abs(C) < 0.05 within windows 3 through 13 |

For the pooled row combine all selected scalars across all 12 cohorts before taking each RMS. For every other row compute each RMS separately per cohort and take the maximum of the three cohort scores in that regime for that error. Both comparisons use the following inclusive ceilings.

| Scope | Suppression | Subject | Change | Lateralization | Reconstruction | Quiet |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.1277 | 0.0265 | 0.0601 | 0.0877 | 0.0598 | 0.0418 |
| Wet | 0.1192 | 0.0279 | 0.0564 | 0.0824 | 0.0621 | 0.0430 |
| Motion | 0.1392 | 0.0300 | 0.0611 | 0.0976 | 0.0687 | 0.0461 |
| Overlap | 0.1184 | 0.0269 | 0.0550 | 0.0815 | 0.0607 | 0.0402 |
| Rapid | 0.1541 | 0.0247 | 0.0718 | 0.0971 | 0.0574 | 0.0437 |

There is no rounding, clipping, alignment search or metric tolerance. All interface, integrity, determinism, resource and hard bound checks and every pooled and regime ceiling must pass for reward 1.0. Otherwise reward is 0.0.
