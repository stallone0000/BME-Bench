# Receiver contract

This is a retrospective synthetic bench test of a forearm acquisition chain. There are no clinical labels or treatment decisions. Both streams refer to the same clock. The goal is accurate recovery of the muscle-only electrode signal while remaining consistent with the corrupted acquisition.

## Submission and execution

Implement `Receiver.recover(self, case)` in `receiver.py`. Keep the entire file through the indented `# Receiver extension` line byte-for-byte. You can replace everything below that line, including adding module-level definitions, and add local helper modules in /workspace. Keep `device.py` and `params` unchanged. There is no separate executable. The verifier imports Receiver and calls the method on a device loaded by `device.load_device(Receiver)` in evaluation mode with frozen parameters.

Return a finite CPU torch.float64 tensor of shape (200,7) in the order below. It is the estimate of all seven source traces, in mV. All errors are calculated from these traces. Use the supplied network in recovery. Each call must include at least one complete evaluation via `self(...)` or `self.telemetry(...)` and at most 256 patch-embedded windows in total. One call of `self.patch_embedding` on B windows costs B, including calls inside other methods and recomputations. Backpropagating through an existing graph costs no extra windows. Use the actual supplied instance and its module calls for all device evaluations. No bypass, substitute model, direct calls to forward, instrumentation changes, or edits to the frozen modules or weights.

Windows are independent. A worker can reuse its device but estimates may depend only on the current case, the fixed device and constants. No cross-window adaptation, suite inspection, external data or verifier interaction. Use deterministic CPU computation. Two worker processes share two CPU cores with single-thread math defaults. The entire check has 600 s. Keep aggregate memory below 3 GiB. `python3 smoke.py` checks the interface on a single quiet frame outside the scoring distribution.

## Clock and arrays

Each window covers [0,100) ms at 2000 Hz. All indices start at zero. Sample t is at 0.5t ms. Patch p covers samples 20p to 20p+19 inclusive, without overlap or tail padding. Channel c is a physical electrode slot, in order around the band. There is no time offset between channels beyond the calibrated taps. The whole window is available together, including future samples inside it. No samples from outside it are available. The returned traces have no warm-up exclusion, permutation, sign, gain or lag alignment.

`case` is a dictionary of CPU tensors. Real fields are float64 and flags are bool.

| Key | Shape | Meaning |
|---|---|---|
| a, b | each (200,7) | calibrated lag-one and lag-two coefficients |
| sigma | (200,7) | positive innovation SD in mV |
| taps | (16,7,5) | dimensionless signed transfer gains in order of increasing delay |
| pad | (16,) | true on unused slots following the n active channels, 12 ≤ n ≤ 16 |
| blank | (16,10) | true on active patches lost at the sensor before encoding |
| keep | (16,10) | true where raw samples were delivered |
| raw | (16,200) | electrode readings in mV, zero in undelivered positions |
| sd | (16,1) | positive raw noise SD in mV by channel, constant within the window |
| bank | (8,20) | calibrated projection with orthonormal rows |
| link | (16,10,8) | observed companion stream, in projected device units |
| tau | scalar, shape () | positive companion noise SD in projected units |

## Signal and link definition

The following defines the observations and scoring target. There is no required estimation algorithm.

* The latent array Z has shape (200,7). Columns 0 through 4 are stochastic muscle-group drives. Column 5 is movement pickup and 6 is mains pickup. Z at negative indices is exactly zero. For each t and j the quantity Z[t,j] − a[t,j] Z[t−1,j] − b[t,j] Z[t−2,j] is an independent centered normal random variable of SD sigma[t,j]. Coefficients are indexed by the current output time, including at t=0 and 1. The supplied calibration captures changing recruitment and spectral content. No additional unknown delay, bias, clipping or rescaling is applied.
* The full electrode array U in mV is the sum over j=0…6 and k=0…4 of taps[c,j,k] times Z[t−k,j] at (c,t). The muscle-only array X uses the same sum over j=0…4. Both are defined even in missing regions. Padded slots have zero taps and false keep and blank flags. Functions `device.electrodes(Z,case)` and `device.electrodes(Z,case,clean=True)` define these transfers. Hat notation means the same transfer applied to your estimates.
* Raw readings on kept patches are U plus independent centered Gaussian noise with SD sd[c,0]. No blank patch is kept. A patch can be neither kept nor blank due to radio loss after encoding. Losses can be isolated or simultaneous across all channels for consecutive patches. The flags are exogenous. A delivered zero is a valid reading.
* The noiseless companion stream D(U) is precisely `self.telemetry(U,case)`. It takes the full U before raw readout noise, with 1 mV represented by the number 1. The supplied device handles blank tokens and padding. Blank patches on active channels still supply contextual outputs. The radio loss flags do not affect this stream. Tokens run in channel-major order, time increasing within each channel and restarting at each boundary. The network and bank multiplication run in float32. On every active output, link equals D(U) promoted to float64 plus independent centered Gaussian noise of SD tau. Padded outputs are zero. Both noise fields and source innovations are mutually independent.
* Regimes vary electrode coverage, cross-talk, propagation, recruitment, damping, motion, mains pickup, contact outages, radio losses and noise. All required instrument settings are provided per case. There are no class IDs to infer or external training samples.

## Binary acceptance

Each score is computed per window in float64 except for D. Let R(A,B) be the Euclidean norm of flattened A−B divided by the Euclidean norm of flattened B. All reference norms are positive in scored cases. M consists of all samples on active patches with keep false (including blank), V of all samples with keep true. Neither is empty.

| Axis | Per-window score | Pool limit | Regime limit |
|---|---|---:|---:|
| Lost waveform | R(X̂[M],X[M]) | 0.070 | 0.091 × q |
| Received waveform | R(X̂[V],X[V]) | 0.058 | 0.0765 × q |
| Spectral power | R(P(X̂),P(X)) | 0.052 | 0.0685 × q |
| Activation | R(E(X̂),E(X)) | 0.0248 | 0.033 × q |
| Companion discrepancy | RMS of (D(Û)−link)/tau on active outputs | 0.625 | 0.690 |

P takes each active channel's full 200-sample unnormalized forward DFT with negative exponent, no taper, centering or padding, and retains squared magnitudes at bins 2 through 45 inclusive (20 through 450 Hz). No doubling, averaging or logarithm. E contains a separate RMS for each active channel and each original 20-sample patch. RMS always means the square root of the arithmetic mean of elementwise squares. No missing regions are excluded from P or E.

There are 12 hidden regimes with eight windows each. Each regime has a fixed n. The redundancy factor q = 9/(n−5) references a 14-slot recording with five muscle generators. Each axis must meet its limit both as an arithmetic mean of all 96 window scores and as an arithmetic mean within **every** regime. Denser arrays have tighter limits on waveform, spectral and activation errors. There is no ranking, rounding, trimming, averaging between axes or tie break. Equality passes.

Every window must also satisfy all physical checks. Both reconstructed electrode arrays must be exactly zero in padded slots and have absolute values at most 2 mV everywhere. The RMS of (Û−raw)/sd on V must be at most 1.25. Any invalid result, interface, budget or physical violation, or missed score limit gives reward 0. Passing all checks gives 1.
