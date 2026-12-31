# Acquisition and evaluation contract

## Recording

Each case is a new synthetic subject with two independently started scans. The calibration scan includes regional BOLD measurements. The query scan has no BOLD input. The scans share the subject's vascular response, nominal cap geometry, source order and atlas. They have separate time origins. There is no history across the boundary. No other subject or scan may contribute to the estimate.

All inputs and outputs are finite CPU PyTorch float32 tensors. Indices start at zero. EEG is in microvolts. Each row of `eeg[B,26,200]` contains one second, ordered by electrode then sample. In chronological patch s, sample k is taken at s + k/200 seconds. There is no missing time. A lost channel is identically zero for that patch. There is no further missing-value code. The recording reference is already included. No extra referencing convention is implicit.

Each scan has 15 more EEG patches than BOLD frames. BOLD frame i is at second 16+i. Its available samples span [i, i+16) seconds, exactly patches i through i+15 inclusive in ascending order. There is no sample at the right endpoint, padding, lookahead, external delay correction, wraparound or interpolation across scans. The temporal response is part of the unknown mapping. The first and last complete windows are both scored. In verification there are 375 calibration patches (360 paired frames) and 435 query patches (420 scored frames). The smoke call uses fewer frames.

## Measurement semantics

* `lead[26,8]` contains nominal scalp gains. Column j is the signed electrode voltage pattern per microvolt of equivalent cortical source j. Sources are arranged on a ring in column order with fixed polarities. A source and its immediate successor are neighbors, including 7 and 0. Scalp potentials superpose. The linear geometry is approximate. Small placement errors are scan specific, and channel gains drift during a scan.
* `nuisance[26,3]` is the nominal dimensionless spatial response to three contaminating fields, in reference, frontal and pulse order. Their unknown time series may include rhythms overlapping the cortical bands. Both field matrices use the EEG row order. No nuisance time series or quality mask is supplied. Expect background noise, mains pickup, transients, localized muscle and contact interference, and intermittent lost channels. A minority of electrodes may be severely corrupted simultaneously. Interference can change within and between recordings.
* Each source contributes an amplitude-modulated alpha rhythm (roughly 8–13 Hz) and beta rhythm (roughly 15–26 Hz). The alpha clocks can drift in relative phase. The resting state and task blocks can have different amplitude and coordination statistics. Both latent drives respond to the underlying neural activity before scalp mixing and contamination.
* The instrument expects two signed, dimensionless drives per source. The first describes local alpha phase coordination between j and its successor. In-phase activity is positive, opposite phase is negative and quadrature is neutral. The second describes within-source relative log envelope shifts, increasing with beta activation and alpha suppression relative to subject baseline. Both are vascular responses, with subject- and source-dependent sensitivity, broad positive lobes peaking several seconds after activity and delayed negative rebounds. The two drives at a source share timing. Their relative gains and baselines are unknown. Drive magnitudes are ordinarily of order one.
* `bold[N,32]` is in the instrument's dimensionless BOLD units, in the exact order of the 32 output heads. Calibration and target include temporally correlated measurement noise. The fixed instrument maps the two response vectors to the noiseless regional frame. Calibration gives no direct observations of either drive. Neither per-scan rescaling nor a free temporal alignment is applied by the scorer.

## Submission boundary

Keep the bytes through the `    # EDIT BELOW` line, including its newline, unchanged in each module. Implement the following methods below the respective marker. Additional helpers can be defined there. Imports above the marker are fixed. Only these two files constitute the submission. `pipeline.py` shows the chronological shape conventions. The evaluator supplies its own caller.

1. `spectral.MSSEncoder().forward(eeg, lead, nuisance)` returns [B,D], with 1 ≤ D ≤ 256 fixed within a case. Each row must be a function only of that second and the two geometry matrices. No retained state. This method is called without gradients for both scans. Patches may be permuted and partitioned arbitrarily. The caller restores chronology before window assembly.
2. `model.Decoder().calibrate(windows, bold)` receives all chronological calibration features [N,16,D] and measurements [N,32]. Store any subject-specific state on this instance. Return value is ignored. Gradients are enabled here. The decoder's existing parameters and forward behavior must stay frozen. Calling it with two [N,8] inputs returns [N,32].
3. On that instance, `translate(windows)` receives [M,16,D] and returns [M,2,8]. Axis 1 is phase response first, spectral response second. Each frame may depend only on its own ordered window and calibration state. No gradients are enabled. Query windows may be permuted and partitioned arbitrarily. The caller applies a pristine copy of the decoder to the two returned slices. This is the only route to a scored BOLD sequence.

Use fresh instances per subject, deterministic CPU operations, two threads and at most 3 GiB total working memory including the harness. Do not modify inputs, other files, the caller, or the fixed instrument. Do not access test code, external data, processes, network, hidden targets or random generator state to infer test identities. Use no cross-case state. The worker may persist. Subset repeat checks on features and drive pairs permit absolute differences up to 0.0002 + 0.00002 times the absolute full-batch value, elementwise. This tolerance accommodates floating-point roundoff. It does not authorize cross-row dependence.

## Hard checks and metrics

All shapes, finite values, independence and bounds are mandatory. Absolute drive must be at most 6. Absolute decoded BOLD must be at most 12. Population standard deviation across the 32 regions in every predicted frame and across the 60 frames for every predicted region in every minute must each be at least 0.000001. Undefined metrics fail. The suite has a 600 second verifier timeout.

The evaluator restores query order and scores the 420 frames against their measured targets. Computation after decoding uses float64. Pearson r means the dot product of the two mean-centered vectors divided by the product of their Euclidean norms, with no epsilon or clipping. Every RMSE is the square root of the arithmetic mean of squared differences over the specified entries. All values are errors, lower is better.

* **Amplitude** is RMSE over all frame-region entries.
* **Temporal** is one minus the arithmetic mean of 32 Pearson correlations, each comparing a predicted region's time series to its target.
* **Spatial** is one minus the arithmetic mean of 420 Pearson correlations, each comparing a predicted frame to its target over regions.
* **Scan FC** uses a separate Pearson connectivity matrix for prediction and target. Entry (j,k) is r between regional time series j and k over the whole scan. Score the RMSE over the 496 distinct pairs j < k.
* **Local FC** uses seven consecutive non-overlapping 60-frame blocks starting at indices 0,60,...,360. Recompute the two connectivity matrices within each block, including its first and last frames. Take one RMSE over all 7 × 496 differences.

Average each error over the five subjects in each of 12 acquisition regimes. The pooled value is the arithmetic mean of these 12 means. The worst value is their maximum, separately for each error. Every entry must be at or below its limit. Comparisons use unrounded values and equality passes. No edge ranking or tie breaking affects acceptance. A diagnostic strongest-quarter F1 uses signed edges at or above each matrix's own linearly interpolated 75th percentile, including all ties. It has no threshold.

| Error | Pooled limit | Worst regime limit |
|---|---:|---:|
| Amplitude | 0.107 | 0.126 |
| Temporal | 0.01335 | 0.0175 |
| Spatial | 0.0139 | 0.0186 |
| Scan FC | 0.024 | 0.0278 |
| Local FC | 0.0625 | 0.073 |

The reward is 1.0 exactly when all hard checks and both columns pass, and 0.0 otherwise.
