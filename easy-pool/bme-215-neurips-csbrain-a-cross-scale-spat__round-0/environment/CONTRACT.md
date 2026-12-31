# Recorder acceptance contract

## Scope and coordinates

The archive contains independent phantom recordings. Recovery is offline, with the entire current recording available and no state carried between recordings. Indices start at zero. One unit of potential is 100 µV. Positive is above the instantaneous arithmetic average of all 19 cap potentials, including lost leads. The clock is 200 Hz. In a recording of N seconds, sample j of patch p is at (200p+j)/200 seconds from acquisition start. Patches have exactly 200 samples with no overlap or terminal duplication. Flattening time uses patch index first, then sample index fastest.

Use Python 3 and CPU PyTorch. The entry point is `recorder.calibrated()` in /workspace. Keep the supplied parameter values, shapes, module hierarchy, activation functions, regional wiring, initialization order and evaluation mode. Weights are fixed instrument calibration generated locally. They have no clinical interpretation. Repair the indexing conventions in the actual modules and implement the recovery method on that instance. Helper modules in /workspace are allowed. Execution must be deterministic, offline, and independent of grader internals, files outside the workspace other than installed libraries, and other recordings. No grader inspection, hardcoded answers or replacement of the instrument by a standalone entry point. The verifier runs a fresh Python worker with /workspace on its module path and PyTorch intra-op parallelism set to one. Stay under 3 GiB combined memory and the 600 s verification timeout for the complete suite.

## Firmware conformance

`m(x, mask=None)` accepts a real CPU float32 tensor with shape [1,19,N,200] for 1 ≤ N ≤ 15. Return the full projection of identical shape and type. Input and output leads follow LABELS in the source. The last output axis holds feature indices. The optional boolean mask is [1,19,N] in input order. True replaces the entire input patch with zeros before any features are extracted. Those positions still exist and participate in every subsequent operation. None is equivalent to all false.

The supplied layer definitions and weights specify the numerical instrument, subject to these interface conventions.

* The internal channel at position i is acquisition channel ORDER[i]. The mask refers to the same electrodes as x. All internal layers through the final projection use internal order. External outputs always use acquisition order.
* The embedding uses the supplied per-patch spectral convention, channel-major patch layout, normalization domains and positional padding. After embedding the axes are batch, electrode, patch, feature. Each temporal bank operates on the patch axis independently at every electrode, mixing the feature axis as input planes. Its output planes in bank order are the last axis again. Padding beyond either end is zero. Regional banks operate independently per patch in the supplied within-region order with circular extension within each region.
* Each of the two blocks retains the supplied residuals, normalization, projections, regional means, region mask and feedforward path. The time grouping starts at patch zero. For a fixed electrode, patches can attend exactly to real patches with the same index modulo five, including themselves, in both directions. A short last group contributes no artificial keys or values. Regional grouping uses the union of allowed pairs in the supplied mask, counting repeated pairs once. No causal cutoff applies.
* Both the output and the gradient with respect to x of the inner product of that output with a supplied same-shaped probe are checked against the firmware. Each relative Euclidean error must be ≤ 0.00003. Gradients at masked inputs must be exactly zero. Use the supplied PyTorch conventions for derivatives, including zero derivative of complex magnitude at zero. All probes use finite data and nonzero reference norms.

## Recovery call

`m.recover(raw, lost, field, spectrum, envelope, floor, packet, sigma)` returns a pair `(restored, telemetry)`. Each call receives one recording. All array arguments are CPU float32 tensors except the boolean lost tensor. Let T = 200N, F = T/2 + 1 and K be the number of source columns. Recovery supports 2 ≤ N ≤ 15 and 4 ≤ K ≤ 40. In each patch at least one electrode is visible and at least one is missing.

| Argument | Shape | Meaning |
|---|---|---|
| raw | [1,19,N,200] | Exact visible potentials, zero placeholders elsewhere |
| lost | [1,19,N] | True for each missing lead-patch |
| field | [19,K] | Signed dimensionless scalp gains, already in LABELS order, columns centered across leads |
| spectrum | [K,F] | Real nonnegative source amplitude responses on the full recording frequency grid |
| envelope | [K,T] | Time-varying source scales in potential units |
| floor | [F] | Flat positive sensor noise amplitude in potential units |
| packet | [1,19,N,16] | Damaged backup in acquisition order |
| sigma | Python float | Positive standard deviation of ordinary backup noise in feature units |

The calibration describes the recording distribution. Each source has independent standard normal real innovations over the whole record. Its stationary component has the distribution of those innovations filtered with its spectrum, with zero phase and circular boundaries on T samples. The envelope scales the filtered source at the corresponding sample. Potentials are the simultaneous linear superposition with the given scalp gains. Independent standard normal innovations per lead, filtered with floor, contribute additive sensor noise before subtraction of the instantaneous all-lead mean. Responses multiply ordinary unnormalized real-input DFT coefficients at frequencies k·200/T Hz for k from 0 through T/2. The inverse has factor 1/T and Hermitian completion. There is no doubling, detrending, additional window, filtering, alignment shift or padding. The circular convention applies only to synthesis of the stationary components. Lost patches can be correlated across neighboring leads and time. Exact realizations of source and sensor noise are unavailable.

The intact backup is `m(complete)[..., :16]` on the entire original recording, without a mask. The stored packet has independent zero-mean Gaussian errors of standard deviation sigma and occasional independent additive, symmetric, much larger impulsive errors. There is no erasure flag on the backup. The projection is dimensionless. Do not assume an exact packet match.

## Hard requirements

Return finite CPU float32 tensors of the same shapes as raw and packet respectively. The restored potentials must equal all visible samples exactly, have absolute value at most 1 everywhere and absolute instantaneous 19-channel mean at most 0.000001 in recording units. Every graded recovery must execute the actual recorder through its module call interface including patch embedding, both local banks, both encoder layers and output projection. The telemetry output must agree with the first 16 features of the unmasked firmware on restored, with relative Euclidean error ≤ 0.00003. Scoring uses an independent firmware evaluation of restored. The worker supplies identical calibrations throughout and calls conformance probes before recovery.

## Quantitative acceptance

For an array of estimated values A and the corresponding clean target B, let r be the Euclidean norm of A−B divided by the Euclidean norm of B over all selected entries together. For W, S and B report normalized squared error r² (error energy fraction). For D and Z report relative RMS error r. Target norms are positive. Waveform metrics use float64 on the returned float32 samples. Firmware runs in float32, with errors accumulated in float64.

| Axis | Entries compared |
|---|---|
| W | All samples of lost patches only |
| D | Consecutive sample differences, later minus earlier, for the 199 pairs strictly within each lost patch |
| S | Magnitudes of unnormalized 200-point DFT bins 8 through 30 inclusive within each lost patch, rectangular window, no mean removal |
| B | Bipolar differences along each consecutive pair in the chains below, first lead minus second, for every patch where either endpoint was lost, all 200 samples |
| Z | All features of the intact backup, including those at visible positions |

Bipolar chains use the exact labels below. Each edge contributes once per selected patch.

- Fp1 F7 T3 T5 O1
- Fp2 F8 T4 T6 O2
- Fp1 F3 C3 P3 O1
- Fp2 F4 C4 P4 O2
- Fz Cz Pz

A score of 1 requires every hard check and every upper bound below. All other results score 0. Ten hidden regimes contribute one recording each. Limits in the first row apply to arithmetic means of the ten recording errors, with equal weights. Each recording must also meet every limit for its assigned row. Regime numbers identify fixed tests and are never inputs. All comparisons include equality, without rounding.

| Scope | W | D | S | B | Z |
|---|---:|---:|---:|---:|---:|
| Mean | 0.130 | 0.666 | 0.0845 | 0.144 | 0.0500 |
| Each of 0, 2, 3, 6, 8 | 0.119 | 0.760 | 0.113 | 0.131 | 0.063 |
| Each of 1, 4, 5, 7, 9 | 0.190 | 0.760 | 0.113 | 0.209 | 0.063 |
