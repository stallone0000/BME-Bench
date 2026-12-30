# Round 1 • Streaming reconstruction under receiver switching

## What changed

The archived winner already modeled unequal receivers, common motion, transient noise, orientation and overlapping returns. It achieved 1.0 on 108 independent recordings. Its two files are preserved in `a-controls/r0_winner/nets`. The trial was `bme-sol-bme-123-ieeetmc-radarode-r0-a1-1798580059/bme-123-ieeetmc-radarode-an-ode__X9skewJ`. I replayed the source edits in launch order from agent/codex.txt against the archived stubs, excluding diagnostics and temporary test scripts. The saved replay.sh contains those edits. The archived verifier reproduced all 174 checks exactly, including all recording metrics, bounds and aggregate values. Only peak RSS differed. See `r1/replay/proof.log` and `r1/replay_check.py`.

Both module signatures, return convention, public numerical code and upstream parameterization are unchanged. The new task combines three structural changes.

1. Five banks of receivers have separate gains and dispersive terms for each vibration. Only newly switched banks receive pilots. A noisy estimate for a bank that stays connected can affect all subsequent epochs. The first 1200 calibration samples are free of pilot excitation. The two pilot pulses see independent receiver disturbances as well as coherent motion. Each epoch has a new motion field, receiver scales and orientation trajectory.
2. Two persistent load variables couple preceding contractions and durations to the current electromechanical delay, amplitude ratio and closure lag. True mechanical states advance across all 48 beats. Only the original electrical controls drive the PQRST ODE. The estimates must explain both vibration timing and ECG shape. Concatenated assembly includes the three cross-epoch intervals and their effects on neighboring T times and waveforms.
3. Each session runs in its own unprivileged child. The parent generates and sends only one epoch, waits for its copied 12 × 3 response, and then advances the generator. A candidate can use the entire current epoch. Future epoch lookahead and retroactive edits are excluded by transport. Full sessions are scored with both regime and pooled limits. The minimal public check uses arbitrary noise.

The four regimes each contain 40 sessions of four epochs. Recovery lengthens the beat intervals over a session. Alternans couples changing contraction and duration to short and long intervals. Reflection superposes near-coincident returns with closure packets and includes extreme duration values. Reposition combines epoch-scale shifts of contraction with high common-mode motion and receiver bursts. There are 7,680 ordinal beats per seed. The switch schedule and operating envelopes are public. Seeds, distributions and realizations stay private.

## Grounding and scope

The pinned checkout is at 7ac6a7f73031aed8ff2b0cb1773563f241e02bc8. The upstream crosswalk in PROVENANCE.md identifies the acquisition path, two vibrations and PQRST oscillator. The numerical core still uses the original signed phase convention, initial conditions and Euler integration. In Docker the 81 × 200 upstream trajectories reproduced bitwise with maximum absolute difference zero. See `r1/grounding.log`. This is a simulated calibrated bench extension. The switch electronics, pilot schedule, load equations and limits are synthetic engineering choices. The exercise makes no patient accuracy or clinical safety claim.

The solution fits motion loadings and receiver variances from the background, identifies impulsive contamination of the pilots and solves for active bank transfer coefficients. A precision-weighted filter scores both nominal and posture packets with neighboring-shift inner products. The decoder links primaries and closure evidence under count and timing constraints. It discounts skips consistent with a reflected packet. The estimator refines fractional centers, gains, smooth tilt and echoes, inverts mechanical mixing, and carries the resulting load states forward. It sees no regime labels, seeds or truth.

## Contract and controls

The source check stages only the supplied modules. The 3 GiB child RSS ceiling uses polling and wait4. The worker restricts Python I/O and process creation. These hooks are not a containment guarantee for arbitrary native code. The parent renders both sets of coordinates with its own upstream code. The suite has 191 checks consisting of integrity, 160 session checks and 30 error limits. A missing session fails its group and pooled aggregates with null values. A failed run cannot earn partial credit.

* The Round 0 winner runs unchanged. Its per-record inversion has no switched transfer calibration or persistent mechanical model.
* The upgraded strong control fits the joint pilot design with covariance whitening and excess receiver variance, carries switched bank settings, tracks dual matched filters with a counted dynamic program, performs fractional least squares with iterative echo cancellation, smooths shared tilt, and inverts both load states. It uses a stationary spatial whitening operator during driven acquisition.
* The decoupled model uses the final calibrated decoder and the same echo and tilt reconstruction as the reference. It assumes instantaneous actuator response when converting mechanical observations back to electrical controls.
* The standalone predictor performs a numerical four-beat reconstruction in Docker and writes beats.npy outside the heads. Its artifact is ignored. The nop control leaves the starter unchanged.

