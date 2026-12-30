# Wearable telemetry reconstruction

## Deliverable and execution

Complete `DenseHead.forward` at the marked point in `network/model.py`. Keep the first 35 lines through the assignment of `wearable` byte-for-byte unchanged, including line breaks. You may append code and add Python modules under `network/`. Keep `network/__init__.py`, `network/backbone.py` and `network/receiver.npy` unchanged. The supplied weights and channel-indexed projection are part of the receiver. The reconstruction must use its signal. No external entry point is called.

The runner creates `DenseHead()` once, loads the supplied weight and bias strictly, and calls it in evaluation mode under `torch.no_grad()`. Input and output are CPU tensors. Calls are independent. No patient recurs across calls. This is retrospective reconstruction of one subject at a time. All beats and all samples within the call are available together. There is no causality or latency constraint within a call. Query rows are separate beat windows with no useful ordering or adjacency. Do not use information from other calls, access test files or processes, use a network, modify the runner, or write to stdout. Diagnostic output may go to stderr. The runner transfers fixed-size results through stdout. Return deterministic results and leave inputs unmodified.

The hidden suite contains 12 acquisition regimes, each with 24 independent subjects and 48 query beats per subject. Verification uses two CPU cores with single-threaded numerical libraries and a 570 second limit for the whole grading process inside the 600 second verifier allowance. Keep total peak memory below 3 GiB. No training, checkpoint download, device access or patient data is needed.

## Tensor interface

`head(tokens, ids, lost, calibration)` returns a finite float32 or float64 tensor of shape `[B,12,200]` in mV. B is the query beat count. C is the number of received channels. Return every sample in input beat order, then standard lead order, then increasing time. The optical signal is never an output.

| Argument | Type and shape | Meaning |
|---|---|---|
| tokens | float32 [B,C,8,48] | Frozen receiver output, ordered by beat, received channel, patch and feature. No class token here. |
| ids | int64 [C] | Distinct channel identifiers in the order used in tokens and lost. Each call has 1 to 3 electrical channels from {0,1,7,10} plus channel 12, in arbitrary order. |
| lost | bool [B,C,8] | True indicates a packet replaced by zeros **before** encoding. Packet p covers samples [25p,25p+25). A learned output may still be nonzero there. Other packets may contain artifacts. |
| calibration | float64 [2,9,13,200] | Clean simultaneous measurements from the same subject at two conduction patterns and nine effort settings. Channel index is the identifier. |

The receiver uses the same sampling clock and physical units for all records. Its `wearable` projection is float32 [B,C,200], a learned estimate of the sensor signal in mV for ECG and dimensionless pulse units for the optical channel. This includes residual receiver error, even on retained packets. The raw query signal is unavailable. The calibration bypasses the receiver.

| Identifier | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Channel | I | II | III | aVR | aVL | aVF | V1 | V2 | V3 | V4 | V5 | V6 | PPG |

## Physical and temporal conventions

All indices are zero based. Every interval [a,b) includes a and excludes b. A window consists of 200 instantaneous samples at 250 Hz. Sample j is at (j−70)×4 ms relative to the segment trigger. There is no resampling, clock skew, padding, wraparound, or overlap between examples. Targets are defined only on this grid. There is no shift, normalization, trimming, sign correction or alignment by the grader.

Calibration pattern 0 is narrower and pattern 1 has delayed ventricular conduction. Within each pattern the effort coordinate at index k is −1 + k/4. The calibration depolarization reference is at sample 70. This denotes the center of the main ventricular source component, which need not be a positive peak or an extremum in any particular lead. Each query is from one of these patterns at a continuous effort in [−1,1]. Neither label is given. The subject's lead geometry is fixed. The clean ECG is a time-varying cardiac dipole viewed through these lead fields. The effort dependence is smooth within each pattern and can change electrical axis, waveform amplitudes, durations, ST displacement, repolarization timing, pulse amplitude and peripheral delay. The optical pulse is positive going, has a delayed upstroke and a reflected component. Effort and conduction pattern both affect the optical response.

The query depolarization reference can be displaced from the trigger by a fractional offset of up to 10 samples in either direction. This common displacement affects all channels **and the reconstruction target**. Further beat variation includes up to 25% change in QRS duration about that reference, up to 12 samples of separate repolarization displacement, up to 6 samples of variation in optical arrival, and up to 5% intrinsic amplitude variation. Calibration and target are free of device drift, motion, electronic noise and packet loss. The query sensor has positive channel gains with subject-specific deviations of up to 20% from unity, small additional random beat variation and relatively stable optical gain. Channels can have independent slow baseline wander, broadband noise, mains pickup, localized contact transients and missing packets. There is no requirement that a particular packet be available in every beat. Only the underlying clean electrical potentials are scored, including those in received channels. No particular physiological model outside these windows is assumed.

## Hard requirements

Every returned sample must be in [−4,4] mV. At every beat and sample each of the following identities must hold to absolute error at most 0.00001 mV, using the returned I and II values.

- III = II − I
- aVR = −(I + II)/2
- aVL = I − II/2
- aVF = II − I/2

No abstention or exclusion mask is accepted. These are engineering checks on a synthetic recording. They imply no diagnostic validity.

## Scoring

Let X be the returned array, Y the hidden clean array, and E = X − Y in mV. For one beat and lead, let M(A,a,b) be the arithmetic mean of samples of A in [a,b). Let R(A) be the maximum minus the minimum of A in [40,106). Tied extrema have the same value and no index is used. Each row below defines one error per beat and lead. Multiply by 1000 to convert to µV, or µV per sample for slope.

| Metric | Error before conversion | Pooled maximum | Maximum in each regime |
|---|---|---:|---:|
| Waveform | mean of abs(E[j]) over j in [0,200) | 11.85 | 16.00 |
| QRS slope | mean of abs(E[j+1] − E[j]) over j in [40,105) | 5.12 | 8.45 |
| QRS excursion | abs(R(X) − R(Y)) | 37.35 | 39.30 |
| ST level | abs(M(E,102,116) − M(E,4,14)) | 15.75 | 18.35 |
| T level | abs(M(E,116,188) − M(E,4,14)) | 7.20 | 8.40 |

The intervals are fixed relative to the segment trigger for all beats, independent of the true displacement. For each metric average uniformly over the 12 leads and all beats of each subject, then uniformly over subjects in that regime. The pooled value is the unweighted mean of the 12 regime values. Arithmetic uses float64 with no rounding before comparison. Limits are inclusive. Reward is 1 only if all five pooled limits, all 60 regime limits, and all interface and physical requirements hold. Otherwise reward is 0.

The single `python3 smoke.py` call checks shapes and finiteness on a degenerate zero input with B=2. It assesses no accuracy. The incomplete starter raises after the token shape is printed.
