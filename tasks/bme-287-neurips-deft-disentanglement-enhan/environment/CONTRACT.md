# EEG observation adapter

## Submission and execution

Edit the tail of `model.py` after the line `    # BEGIN EDITABLE`. Maintain the static method
`GaussianBranchDisentangler.prepare(eeg, maps, calibration)`. The prefix including the marker and its LF is byte-checked. Local Python helpers are allowed. Work under /workspace. The harness imports the class once and calls the method once per cohort under torch.no_grad on CPU. A separate process executes the fixed deployment code. Do not print to stdout, use files for data exchange, access verifier state, or retain data between cohorts. Use only the current inputs and deterministic computation. No checkpoint, network access, installation or accelerator is needed. Budget 600 seconds for all 12 cohorts with two CPUs and at most 3 GiB total working memory including the harness.

Inputs are read-only C-order float32 NumPy arrays. Each cohort contains independent subjects with one trial each. The 48 calibration and 288 query trials have the same acquisition conditions and disjoint subjects. There is no pairing between these two groups, no subject key and no meaning to trial order. The small smoke batch uses two of each and checks shapes and finiteness only.

| Argument | Shape | Meaning |
|---|---|---|
| eeg | B × 16 × 16 × 200 | query trials, windows, electrodes, samples in microvolts |
| maps | B × 16 × 5 | nominal individual sensor fields, electrode by source |
| calibration | tuple of four arrays | (eeg, maps, C, S) for the calibration subjects in corresponding row order |
| calibration C | K × 16 × 6 | clean response coordinates |
| calibration S | K × 6 | clean resting profiles |

B denotes query count and K denotes calibration count. Trial, window, electrode, sample and feature indices start at zero. Sample j in window w occurs at w + j/200 seconds. Every window covers [w,w+1) with no overlap or padding. Use all 16 windows offline. No samples connect different trials. The fixed recurrence resets before window 0 and advances in increasing w. There is no delay correction, alignment search or extrapolation for grading.

## Physical and latent coordinates

The phantom represents two simultaneous rhythms in three broad sensorimotor fields. Electrode order is a four by four grid in frontal to parietal rows, left to right within each row. The supplied maps are authoritative. Columns 0, 1 and 2 are left, midline and right cortical contributions. Columns 3 and 4 carry frontal ocular and temporal muscle interference. Each column has peak one. The maps act on signed waveforms in microvolts. They can be strongly overlapping.

Within each one-second patch, the cortical sources occupy integer frequencies 8 through 12 Hz and 18 through 22 Hz inclusive. Frequencies refer to sine and cosine components over the 200 actual samples. Band amplitudes are time-domain RMS of the entire clean band waveform over those samples, including both quadratures, with divisor 200. The rhythms have random phases and spectral shapes. Interference occupies the same bands with varying intensity. The five sources add linearly at each electrode according to the maps. A positive unknown electrode gain multiplies that sum. Gains have unit geometric mean across electrodes at each window before contact failures. They vary between subjects and drift smoothly over a trial. Broadband white amplifier noise adds after gain. Some individual electrode windows are instead flat or replaced by broadband artifacts, potentially with a step. Their locations are unknown.

The six coordinates in order are lower-band left, midline, right, then upper-band left, midline, right. Define the reference RMS vector R = (8,8,8,5,5,5) microvolts. For clean cortical RMS A the dimensionless log amplitude Z = ln(A/R) obeys

    Z[w,d] = S[d] + exp(0.5 S[d]) C[w,d].

All logarithms are natural. S is constant within a trial. C is exactly zero at windows 0,1,2,14,15. Windows 3 through 13 inclusive can carry lateralized or central suppression, rebound and other variability. Timing and strength vary across subjects. There are no event labels. The task is to recover both factors despite unknown mixing gains, noise and source interference. Calibration targets fix their scales, signs and channel order.

## Return value and frozen path

Return a Python tuple (grid, prior, logp) of real floating NumPy arrays or CPU floating tensors. Values are converted to float32 before checks. All must be finite.

| Output | Shape | Inclusive range | Interpretation |
|---|---|---|---|
| grid | B × 1 × 16 × 6 | [-5,5] | calibrated mixed observations in Z coordinates, singleton group axis |
| prior | B × 6 | [-2,2] | initial subject estimate in S coordinates |
| logp | B × 16 × 6 | [-7,7] | natural log of diagonal observation precision in inverse squared log-amplitude units |

The scored outputs are exactly (Ĉ, Ŝ) from a fresh
`GaussianBranchDisentangler(6, num_transition_components=2, remove_gate_init=6).eval().decode(grid, prior, logp)`
per cohort with float32 CPU tensors. The supplied source defines the entire transformation. Each coordinate must be finite and satisfy |Ĉ| ≤ 4, |Ŝ| ≤ 2 and |Ẑ| ≤ 4 where Ẑ is reconstructed from Ĉ and Ŝ by the relation above. These hard limits apply even to faulty windows. They bound physically implausible excursions in this phantom.

## Acceptance

The grader promotes posterior outputs and clean float32 targets to float64 before scoring. Define D = Ĉ − C. RMS means the square root of the arithmetic mean of every selected scalar squared, pooled over all selected coordinates, windows and trials **within one cohort**. Each cohort has suppressed coordinates. The suppression mask uses a strict comparison. There is no rounding, clipping, sample weighting, or tolerance.

| Error | Per-cohort computation | Mean ceiling | Single cohort ceiling |
|---|---|---:|---:|
| Suppression | RMS of D where C < −0.35 | 0.102 | 0.1215 |
| Subject | RMS of Ŝ − S over trials and all six coordinates | 0.0406 | 0.050 |
| Change | RMS of D[w] − D[w−1] for w = 1 through 15, all six coordinates | 0.058 | 0.0668 |
| Lateralization | RMS of D[w,d] − D[w,d+2] for d in {0,3}, w = 3 through 13 | 0.1045 | 0.121 |
| Reconstruction | RMS of Ẑ − Z over all windows and coordinates | 0.0585 | 0.0695 |

Z for scoring is computed from clean S and C. Each mean is the unweighted arithmetic mean of the 12 cohort RMS values. Every mean and every single cohort value must be at or below its own ceiling. Equality passes. All interface checks, hard bounds and both sets of metric limits must pass for reward 1.0. Otherwise reward is 0.0.
