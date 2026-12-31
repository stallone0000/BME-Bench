# Contact recovery and directional feature transfer

## Deliverable and execution

Edit both methods named below in place, changing their Python syntax trees. Keep the class names, inheritance, method signatures and all other existing methods intact. You may add imports, helpers and local Python modules under /workspace. Leave pipeline.py, util/utils.py and both package initializers unchanged. The fixed code in /opt/reference defines the measurement standard. Do not modify it or interfere with evaluation. Use only the arrays in the current call and fixed code or constants. No external data, cross-record adaptation, test introspection, case identification, network, GPU, subprocesses or additional services. Deterministic clip-independent caches of fixed quantities are fine. Leave stdout for the runner. Use at most two CPU threads and 3 GiB total memory including the harness. The entire verifier has 600 seconds.

The verifier checks method edits and fixed files and calls pipeline.process(phone, scope) once per clip in a persistent Python worker. Both classes are constructed afresh. Inputs are NumPy arrays. Return real floating arrays with the exact shapes and inclusive limits below. Nonfinite values, malformed results, execution failures or a missing integration fail the task. A separate executable is never called. The same clip must have the same result in isolation. All three seconds are available offline with no causality restriction.

## Acquisition

* phone is float32 [2,144000] at 48000 Hz. Row 0 is chest contact and row 1 is the ambient microphone. Both start at sample zero and share a clock. scope is float32 [12000] at 4000 Hz from an earlier breath at the same site, with independent timing and a different spectral response. Never assume sample correspondence between devices.
* Samples are signed linear pressure in common arbitrary digital units, without automatic clipping or per-channel normalization. All indices start at zero. Index i at rate R represents i/R seconds in [0,3). No recording continues across calls.
* On a 4 kHz acoustic grid the desired phone signal is a scaled sum of a unit-RMS background, a possible wheeze W and a possible crackle train C. The background includes respiratory modulation of colored air flow and low-frequency cardiac motion. The events are sustained drifting, sometimes harmonic tones and short damped oscillations respectively. Either, both or neither can occur. A common positive gain in [0.01,0.05] applies to both phone channels and the scope. W and C below are in pre-gain units.
* The ambient mic contains a burst-modulated mixture of broadband friction and voiced sound plus an unknown constant positive instantaneous fraction of the desired signal (below one third). The contaminant reaching the contact mic is a filtered version of that ambient mixture before lung leakage. Its direct gain varies smoothly around unity and several weaker reflections of either polarity have fixed integer delays up to 3 ms on the acoustic grid. Their gains can vary independently within the breath, with modulation below 12 Hz. Unavailable earlier samples are zero. The ambient mixture has a dimensionless amplitude envelope E in [0,1], with a theoretical peak of one before overall level scaling. E refers to the common modulator, not the observed waveform magnitude. There is also unshared contact disturbance and sensor noise.
* The acoustic signals are interpolated to the phone clock by scipy.signal.resample_poly with up=12, down=1 and library defaults along time. Additional high-frequency microphone noise can occur. The clean references use the same interpolation and float32 rounding with no disturbances. No latent components, envelopes, transfer parameters or event labels are provided.

## Signal and feature interfaces

Recording.recover(self, phone, scope) returns the estimated **event-bearing** clean phone waveform, shape [12000], range [-1,1]. The reference Y is Recording.align applied to the clean phone row with its leading singleton channel dimension, taking row zero of the result. No shift, gain fit, edge exclusion or polarity adjustment is performed. The aligned convention is fixed by the provided code, including the eighth-order 1000 Hz zero-phase low-pass at 48000 Hz (SciPy SOS forward-backward, default odd extension, 27 samples each side), float32 conversion and the installed audio resampler with its default kernel and zero boundary extension. Sample k corresponds to phone sample 12k.

FrequencyTransfer.estimate(self, source, observed, recovered, phone, wave) returns a pair (location, scale). Both have shape [128]. Location lies in [-20,30] and scale in [0.00099,20]. The goal here is the **event-free** clean phone background, i.e. the same breath with W and C removed before interpolation. Retain its physiological modulation. The moments for this target are time means and square roots of time sample variances (denominator 397) plus 1e-6 inside the root, one per log band. No clean target is supplied.

The first three inputs are float32 [398,128] feature maps of the scope, aligned noisy contact and returned waveform respectively. phone is the original two-channel array and wave the returned waveform converted to float64. The provided util.utils.features defines all feature maps, including the hidden event-free map from the aligned background. The exact installed operations in the image are normative.

* Conversion starts with float32 samples, 4000 to 16000 Hz at default resampler settings. Append the first 16000 samples of that result to the 48000 samples and apply the supplied linear fade to the final 1000 samples (gain one through zero, endpoints included).
* Row j uses the half-open interval [160j,160j+400) of that stream. No centered padding. Incomplete frames are dropped. All rows count, including those spanning the repeat boundary and fade. Columns are in ascending frequency in the supplied 128-band natural-log power representation. Windowing, pre-emphasis, FFT padding, floors and filter geometry follow generate_fbank with the installed defaults.
* The fixed pipeline.render uses the provided forward operation in float32 on two rows, scope first (domain 1) and phone second (domain 0). The target contribution is 0.8. Only the scope map is transformed. The ideal uses the event-free target with no moments override. The submitted result uses the recovered target with the submitted moments override. Neither call can change the phone map. No random masks or stochastic mixing are used.

## Measurements and binary reward

There are 12 regimes of 16 independent paired recordings. The same metrics and limits apply across the suite. No ordering or identity information is part of the input. The verifier uses the following six clip errors, all smaller is better.

For each waveform mask M define relative error as

    sqrt(sum over k in M of (wave[k] - Y[k])^2 / sum over k in M of Y[k]^2).

Use the following independent sample sets at 4000 Hz on the original three seconds. Membership uses the latent pre-interpolation events and modulator, with no filtering, rounding, dilation, padding or time shift. Equality is excluded. A sample may count in several sets.

1. Wheeze preservation uses abs(W[k]) > 0.20.
2. Crackle preservation uses abs(C[k]) > 0.32.
3. Interference rejection uses E[k] > 0.60.
4. Quiet fidelity uses E[k] < 0.15.

Omit a clip from a waveform metric only if its denominator is zero. Every regime has eligible clips in every metric. The last two metrics use every clip. Define D as the submitted transformed scope map minus the ideal transformed scope map, restricted to columns 2 through 44 inclusive, all 398 rows. Let d[f] be the arithmetic mean of D[:,f] over rows.

5. Spectral offset is sqrt(mean over bands of d[f]^2).
6. Modulation error is sqrt(mean over all retained entries of (D[j,f] - d[f])^2).

For each metric take the arithmetic mean of eligible clip errors over the entire suite, then separately within each regime. The pooled mean and **each** regime mean must meet their respective ceilings. Use float64 after conversion from the fixed float32 maps and references. No rounding before comparison. Ties at ceilings pass. In addition, every clip must have a full-length Euclidean norm ratio ||wave|| / ||Y|| in [0.70,1.30]. Reward is 1.0 only when all integration, validity, gain and quantitative checks pass, otherwise 0.0.

| Error | Pooled maximum | Maximum in each regime |
|---|---:|---:|
| Wheeze preservation | 0.0650 | 0.1012 |
| Crackle preservation | 0.0422 | 0.0520 |
| Interference rejection | 0.0748 | 0.0910 |
| Quiet fidelity | 0.0450 | 0.0650 |
| Spectral offset | 0.1075 | 0.1750 |
| Modulation error | 0.0760 | 0.0865 |
