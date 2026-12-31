# Round 1 system design

## Experimental question

Can a frozen static and dynamic EEG decomposition retain a real motor change when cap movement, filter transitions and an intermittent reference disturbance are equally plausible explanations of a band-power change? The output is a pair of physiological trajectories in fixed coordinates. The experiment is a synthetic forward-model stress test of the observation stage. It has no diagnostic endpoint.

## Why the prior fit fails

The earlier sensor model allowed the same smooth positive scalar to explain all departures of an electrode from a fixed five-column field. A constraint on the geometric mean removed the ambiguity of overall amplitude. Here a conductive pair changes the direction of a field row. A cap shift changes multiple directions simultaneously. Even exact electrode gains leave unaccounted reference voltage and a session-specific band tilt. Broadband quality flags cannot locate in-band movement or separate a pilot tone from a contact problem. Subject calibration fixes the scale of the unobserved responses without providing paired subjects or hidden sensor states.

## Instrument and physiology

The pre-contact 4 × 4 montage and the fine structure of the mu and beta sources follow the previous independent phantom. A calibrated injection signal enters before neighboring electrodes exchange potential. Each pair block preserves the sum and has smallest eigenvalue at least 0.28. The two partial matchings, change time and strengths differ across subjects. The instrumentation filter has unknown epoch boundaries, opposite nominal log responses across bands and independent perturbations. A common and an electrode-specific step can occur at different times. Reference pickup and localized muscle-like motion enter after gain. White noise and destructive contact failures complete the acquisition path.

The recording is offline. No causality claim is made. Two CPUs, measured elapsed time and combined peak process RSS bound computation. The external decoder runs all four frozen inference layers on the candidate observation grid, subject prior and diagonal precision. See PROVENANCE.md for the pinned extraction and the distinctions between the research implementation and this test instrument.

## Private reference fit

1. Calculate quadratures and an off-carrier noise estimate. Project the pilot onto electrode codes. For each adjacent edge accumulate a two-dimensional scatter matrix using both endpoint directions. The dominant axis estimates contact mixing after profiling out gain. Select a common transition by pooled evidence, suppress competing edges at a contact and estimate each gain from its resulting pilot pattern.
2. Fit the five sources and a common pickup waveform. Trim a high-leverage electrode using the residual normalized by its residual projector diagonal. Refine gains from the profiled spectral residual and the pilot likelihood together. Propagate sensor noise through the resulting spatial filters.
3. Compare calibration log amplitudes with the labeled response and resting profile. Robustly pool residuals by band and time to remove acquisition tilt. Estimate an empirical temporal and spatial covariance using paired spatial permutations and timing jitter. Jointly condition active content and the uncertain resting profile. Downweight positive departures that exceed calibrated rebound levels before they destabilize other coordinates. Compensate partially for shrinkage and decoder lag.
4. Return all three arrays through prepare. The reference fit reads only the public arguments. No seed, protocol ID, source waveform or true gain is available in the adapter.

## Trade-offs

Aggressive removal of weak negative observations helps quiet windows but can erase true suppression. Excess temporal smoothing degrades onsets and rebound. Spatial pooling improves noisy central sites at the expense of lateralization. An inaccurate resting profile changes both the offset and scale of recovered content. Clean reconstruction penalizes shifting errors between the two factors. All six RMS errors have pooled limits and four separate worst-session limits. Resource and physical bounds are additional binary checks.
