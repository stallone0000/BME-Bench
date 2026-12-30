# Independent streaming verification

**Disposition — needs_a_repair.** The native oracle satisfied the source, interface, memory and separation requirements in every session. It missed 75 of 78 accuracy limits, including all six pooled limits. Its worst margin was −18.5756% for Alternans waveform error. Both final Harbor 0.28.0 jobs finished with zero exceptions. Oracle verification took 85.344805 s, giving 7.03× coverage under the 600 s budget. Nop took 22.111154 s.

## Reproducible failure

The public receiver noise specification gives a range of 0.38–2.59 µm for standard deviations. The independent generator draws them uniformly on that interval, one per receiver and epoch, shared across driven and quiet recordings. Each session uses NumPy default_rng with entropy [8721041, session index]. No threshold or workload was changed after looking at the solution.

In the paired run only the map from those same uniforms to noise scales changed, to log-uniform with identical endpoints. This preserved Gaussian draws, truth, motion, pilots, reflections and pacing. Pooled R fell from 1.4477951908176707 to 1.0750207293067984 ms against 1.387 ms. The paired oracle passed all 78 accuracy checks. Alternans Wave still had only 11.1207% reserve, with 0.016602650514878945 mV against 0.01868 mV. Thus changing noise sampling alone cannot establish the required reserve. The paired experiment is diagnostic and excluded from acceptance.

Role A should validate both noise populations and the pacing mix together. Improve the estimator or recalibrate all 78 limits using independent panels. If calibration relies on a narrower distribution of receiver scales or an association between fast pacing and reflections, state that acquisition design in the contract. Fast pacing occurs in every family here, including alternating contractions at the 108-sample boundary. At the observed Alternans Wave error, a 15% reserve would require a ceiling of at least 0.02605873346507711 mV with the current estimator. Recheck strong and round-0 discrimination after changes.

## Independence and coverage

The public handoff matched all 12 file hashes. The public surface contains no identified provenance or private infrastructure strings. The authorized ARM64 neuro-signal image has no user override. The task uses real upstream solver code. Running the local upstream numerical bodies against the verifier copy on 81 trajectories of length 200 gave bitwise agreement and zero maximum absolute difference.

The first complete verifier was written before inspecting the solution or prior tests. The first serial timing trial was interrupted to switch to two CPU lanes with preloaded SciPy. Moving that preliminary trial directory before Harbor finished logging caused a file error in that discarded run. The final native runs use fresh directories. The generator, scoring equations and thresholds stayed fixed. The private serial and final SHA-256 manifests record the change.

Four equal 40-session families exercise ramped pacing and load recovery, alternating contraction, frequent overlapping echoes, and posture jumps with gain and delay endpoints. Sparse and Dense have 80 sessions each. Fast has 64 and Long has 96, split evenly by density. Intersections have 32 or 48 sessions each. Each group uses equal session weights, with 160 sessions counted once in the pooled mean. All checks are mandatory.

The fixture audit covered 640 epochs and 7,680 driven beats. Nominal norms spanned 71.00010–75.97253 µm. First anchors reached 90 and 135, final margins were 125.03785–159.97922 samples, and controls reached both endpoints. The minimum generated interval is 108 samples. Subtracting cumulative binary64 positions reproduces this to within 1.2e−13 samples. No malformed input outside the promised interface is scored.

Only supplied source modules are staged. Byte checks cover protected code. An unprivileged child per session calls both heads, receives one epoch at a time and returns fixed-length numerical bytes before the next input. The parent checks row type via the child, finiteness, bounds, global 90-sample spacing, exit status and peak RSS below 3 GiB. It renders both populations with a separate trusted readout. Standalone artifacts are ignored. This is process isolation under the documented offline rules, not a hardened sandbox against hostile native code. Separate negative probes rejected changed readout bytes and nonfinite rows.

## Receipts

Times are Harbor verifier spans for oracle and nop and internal grading seconds for Docker controls. Peak KiB is the maximum among completed valid sessions. A zero means no valid session was recorded. The strong classical implementation uses pilot regression with robust weights, covariance whitening, ordered dynamic programming, fractional template fits, iterative echo subtraction, shared orientation and both carried loads. The archived winner is replayed from b-controls/winner/nets. The standalone control compiles and writes predictions outside the two heads. Static emits uniformly spaced anchors and zero controls.

| Run | Reward | Seconds | Passed | Failed | Valid sessions | Accuracy passed | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
