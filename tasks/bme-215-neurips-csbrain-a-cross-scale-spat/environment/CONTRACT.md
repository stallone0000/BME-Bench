# Recorder acceptance contract

## Scope and coordinates

The archive contains independent phantom recordings. Recovery is offline, with the entire current recording available and no state carried between recordings. Indices start at zero. One unit of potential is 100 µV. Positive is above the instantaneous arithmetic average of all 19 cap potentials, including lost leads. The clock is 200 Hz. In a recording of N seconds, sample j of patch p is at (200p+j)/200 seconds from acquisition start. Patches have exactly 200 samples with no overlap or terminal duplication. Flattening time uses patch index first, then sample index fastest.

Use Python 3 and CPU PyTorch. The entry point is `recorder.calibrated()` in /workspace. Keep the supplied parameter values, shapes, module hierarchy, activation functions, regional wiring, initialization order and evaluation mode. Weights are fixed instrument calibration generated locally. They have no clinical interpretation. Repair the indexing conventions in the actual modules and implement the recovery method on that instance. Helper modules in /workspace are allowed. Execution must be deterministic, offline, and independent of grader internals, files outside the workspace other than installed libraries, and other recordings. No grader inspection, hardcoded answers or replacement of the instrument by a standalone entry point. The verifier runs a fresh Python worker with /workspace on its module path and PyTorch intra-op parallelism set to one. Keep all computation in that process. Peak worker RSS including libraries must be ≤ 3072 MiB (Linux ru_maxrss in KiB divided by 1024). The worker has 1480 seconds wall time including setup and all cases within a 1500 second verifier timeout. Do not modify thread limits or use subprocesses. Preserve LABELS, ORDER, REGIONS, sorted_indices, brain_regions, area_config, both GELU encoder layers, and the exact ordered state_dict including dtypes. All parameters remain frozen and all modules in eval mode. Repeated calibrations must agree exactly.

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
| raw | [1,19,N,200] | Surviving archive traces with zero placeholders for losses |
| lost | [1,19,N] | True for each missing lead-patch |
| field | [19,K] | Signed dimensionless scalp gains, already in LABELS order, columns centered across leads |
| spectrum | [K,F] | Real nonnegative source amplitude responses on the full recording frequency grid |
| envelope | [K,T] | Time-varying source scales in potential units |
| floor | [F] | Flat positive sensor noise amplitude in potential units |
| packet | [1,19,N,16] | Damaged backup in acquisition order and original patch order |
| sigma | Python float | Positive standard deviation of ordinary backup noise in feature units |

The calibration describes the clean recording distribution. Each source has independent standard normal real innovations over the whole record. Its stationary component has the distribution of those innovations filtered with its spectrum, with zero phase and circular boundaries on T samples. The envelope scales the filtered source at the corresponding sample. Potentials are the simultaneous linear superposition with the given scalp gains. Independent standard normal innovations per lead, filtered with floor, contribute additive sensor noise before subtraction of the instantaneous all-lead mean. Responses multiply ordinary unnormalized real-input DFT coefficients at frequencies k·200/T Hz for k from 0 through T/2. The inverse has factor 1/T and Hermitian completion. There is no doubling, detrending, additional window, filtering, alignment shift or padding. This DFT convention concerns synthesis before storage. Lost patches can be correlated across neighboring leads and time. Exact realizations of source and sensor noise are unavailable.

Only realizations bounded by 0.88 in absolute value are retained. The supplied calibration describes the phantom before either archive path. The same clean, average-referenced signal X drives both paths.

### Storage faults

On the trace path, each patch has two circular buffers. Even acquisition indices share one pointer and odd indices share the other. Each surviving trace at electrode c and patch p is

`raw[0,c,p,j] = exp(h[c,p]) * X[0,c,p,(j - d[c%2,p]) mod 200]`.

The log gain h is in [−0.4,0.4] and each integer pointer d is in [−2,2]. Initial settings and refreshes are uniform on those intervals (discrete for d). Between patches each register may hold its previous value or refresh independently. Neither the settings nor the transition flags are available. No samples are exchanged across patches. There is no further raw noise after the gain. Loss flags refer to the raw path alone.

The intact backup is `m(X)[..., :16]` on the entire original recording, without a mask. For each electrode c, patch p and feature f the archive stores

`packet[c,p,f] = a[p] * intact[c,p,f] + b[p,f] + e[c,p,f] + impulse[c,p,f]`

with singleton batch omitted. Each patch has a common unknown gain a uniform on [0.70,1.35] and independent normal offsets b with mean zero and standard deviation 0.38, shared across leads. These settings refresh independently each patch. The ordinary errors e are independent zero-mean Gaussian with standard deviation sigma. Independently, entries can have unflagged impulses of either sign with equal probability. Their rate and amplitude scale may vary by recording. The probability of an impulse is at most 5% per entry and their nonzero magnitudes are between 3 and 13 feature units. All packet quantities are dimensionless. The backup uses the original clock and includes even the missing leads.

## Hard requirements

Return a tuple of two finite CPU float32 tensors with the shapes of raw and packet respectively. The restored potentials must have absolute value ≤ 1 everywhere and absolute instantaneous 19-channel mean ≤ 0.000001 in recording units, evaluated in float32.

Every surviving trace must retain its waveform. For each bank and patch there must exist one integer circular shift in [−2,2] common to all its surviving traces. For each such trace let u be raw rolled by this shift (positive moves samples right), y the returned trace, and

`g = clamp(dot(u,y) / max(dot(u,u), 1e-30), 0.65, 1.52)`.

Require `norm(g*u - y) / max(norm(y), 1e-12) ≤ 0.00001` for each, using Euclidean norms in float64. Empty banks impose no condition. The shift and gain need no separate output. Accuracy is measured on the original clock without any alignment by the scorer.

Every recovery must call the supplied recorder instance through the module call interface, executing its patch_embedding, both encoder layers and proj_out at least once each, and TemEmbedEEGLayer and BrainEmbedEEGLayer at least twice each. Module identity and call counts are monitored. Returned telemetry must agree with the first 16 features of independent unmasked firmware on restored to relative Euclidean error ≤ 0.00003. Relative errors use the reference norm as denominator, with zero reference requiring exact equality. For a repeated call after intervening recordings each return must agree with its first value to relative Euclidean error ≤ 0.00001.

Firmware and calibration probes precede recovery. They cover masked and unmasked lengths across 1–15 including zero patches and fully masked time points. None versus all-false outputs must agree to relative Euclidean error ≤ 0.00003. There are up to 30 scored calls, one repeat and two additional hard-only calls at N=2 with K=4 and K=40, including patches with a single survivor or a single loss. Do not carry recording-dependent state between calls.

## Quantitative acceptance

For each recording and each axis, compare estimate A with clean target B using `norm(A-B)/norm(B)` over all indicated entries together. All target norms are positive. Use float64 for waveform metrics and error accumulation on float32 data. Firmware runs in float32. No rounding applies before decisions.

| Axis | Entries compared |
|---|---|
| W | All 200 samples of each lost patch |
| V | All 200 samples of each surviving patch against X before storage faults |
| D | Consecutive sample differences, later minus earlier, for the 199 pairs strictly within each lost patch |
| S | Magnitudes of unnormalized 200-point DFT bins 8 through 30 inclusive within each lost patch, rectangular window, no mean removal |
| B | Bipolar differences along each consecutive pair in the chains below, first lead minus second, for every patch where either endpoint was lost, all 200 samples |
| Z | All 16 intact backup features at all positions, compared with independent unmasked firmware on restored |

Bipolar chains use the exact labels below. Each edge contributes once per selected patch.

- Fp1 F7 T3 T5 O1
- Fp2 F8 T4 T6 O2
- Fp1 F3 C3 P3 O1
- Fp2 F4 C4 P4 O2
- Fz Cz Pz

The posterior alpha regime contains ten independent realizations. Each of the other four regimes contains five independent realizations. Recordings are generated with the same nominal calibration and gap layout within a regime. All six arithmetic means across all recordings in each regime must meet its row. All six arithmetic means of the five regime means must also meet the pooled row. All bounds are inclusive. A regime may stop early once its partial sum divided by the full number of recordings for that regime exceeds a limit or a required result is missing. Regime identity is unavailable to recovery. Reward is 1 only if all checks pass and 0 otherwise.

| Scope | W | V | D | S | B | Z |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.3370 | 0.0203 | 0.6410 | 0.1710 | 0.3740 | 0.0296 |
| Posterior alpha | 0.2960 | 0.0175 | 0.6000 | 0.1360 | 0.3230 | 0.0249 |
| Bilateral burst | 0.4120 | 0.0255 | 0.6700 | 0.2300 | 0.4510 | 0.0460 |
| Staggered spindles | 0.3270 | 0.0222 | 0.7580 | 0.1720 | 0.3640 | 0.0291 |
| Migrating multiband | 0.3150 | 0.0180 | 0.5820 | 0.1520 | 0.3390 | 0.0234 |
| Chain surge | 0.3840 | 0.0198 | 0.6940 | 0.1910 | 0.4450 | 0.0288 |
