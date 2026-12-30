# Independent verification of the calibrated chest phantom

**Decision — needs_a_repair.** The oracle passed every contractual check. Four of 65 continuous accuracy limits leave less than the requested 15% margin. The strongest classical control failed five regimes and all five pooled limits. The prior winner failed eleven regimes. No change was made to the public limits or the frozen recordings after scoring.

## Reproducible shortfall

| Axis | Oracle | Ceiling | Margin | Oracle target at current ceiling | Suggested ceiling if retaining this oracle |
|---|---:|---:|---:|---:|---:|
| Fast-rate continuous ECG (mV) | 0.013572406491562541 | 0.015 | 9.517% | 0.01275 | 0.016 |
| Pooled R (ms) | 0.6839836057146995 | 0.79 | 13.420% | 0.6715 | 0.81 |
| Pooled T (ms) | 0.8376552407892282 | 0.975 | 14.087% | 0.82875 | 0.99 |
| Pooled cycle (mV) | 0.0020654181532039624 | 0.00238 | 13.218% | 0.002023 | 0.00245 |

Use regime index 4 and replicates 0 through 8 with seed vector [905017, 4, j]. The intervals are 105–124 samples. Replicate 2 yields 0.018938766851445202 mV RMS, the largest of the nine. The gate applies to the nine-record mean. Shorter spans put the same normalized waveform into fewer samples, so an anchor shift can cause a larger voltage residual. Improve timing and shape recovery or validate the proposed ceilings on fresh seeds. Applying 0.016 to all regime ECG limits and the proposed pooled limits would still reject the strong control on all five pooled axes. The table below permits direct comparison. The fixed corruption gates are reported separately. Their spacing floor is close to the physical minimum of 525 ms by design.

## Blind design and integration

All 12 handoff hashes matched. The public files disclosed no identifying publication, origin URL, host, user, mirror or internal path. The authorized neuro-signal ARM64 base inherits root. Harbor 0.28.0 ran with no-network and zero GPUs. The calibration, row order, first-maximum convention, readout and acceptance rules were sufficiently specified. I moved the previous tests unopened to b-controls/blind3/previous-tests, wrote the new suite and recorded its hashes before accessing the solution or previous controls.

The harness verifies regular source files, sizes, fixed bytes and marker prefixes. A clean temporary package receives only the six named modules. A separate unprivileged numeric process forks a fresh child per recording. It invokes both PyTorch heads in evaluation mode under no_grad and passes a fixed-length float64 response to the scorer. The parent alone generates truth. An independent copy of the supplied PQRST ODE, parameter conversion, taper and interval-dependent assembly renders both populations. Precomputed files have no scoring path. A 3 GiB data limit and child peak RSS check cover the CPU worker. The 575-second watchdog and default zero cover crashes and hangs. Python audit hooks restrict file and process operations but cannot guarantee containment against arbitrary native code. The 600-second Harbor timeout is 6.62 times the measured 90.593105-second oracle verification.

Every regime contributes nine recordings to the equally weighted pool. Each recording contains 32 beats. The generator randomizes shared and independent chest modes, gain, orientation, channel phase, fractional deposition, motion envelopes, receiver scales and respiratory phase. The regimes cover steady rhythm, acceleration, alternating intervals, bradycardia, tachycardia, orientation sweep with actuator endpoints, strong correlated motion, dense receiver bursts, frequent echoes, near-coincident echoes, weak coupling and combined disturbances. The independent audit checked shapes, finite values, norms, margins, intervals and actuator ranges on all 108 inputs.

The static control uses uniform timing and neutral shape. Standalone-bypass supplies a separate estimator and predictions file while leaving the required heads untouched. Unclipped is the previous winning implementation with covariance whitening, dual correlations, count-constrained dynamic programming, fractional fits, smoothed orientation and actuator inversion. Strong adds residual matched pursuit for delayed returns, subtracts the fitted echoes and refits vibration 1 before shared orientation refinement. It passes seven complete regimes. Malformed probes cover nonfinite values, dtype, shape, bounds, exceptions and fixed-module changes.

## Replay from the repository root

The Harbor script replaces the two named verification jobs. The private control directory contains the frozen manifest, control sources, logs and per-case JSON.

```bash
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
b=authoring/$id/b-controls/blind3
(cd tasks/$id/tests && sha256sum -c "../../../$b/frozen.sha256")
bash "$b/harbor.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/replay.sh" nop standalone-bypass static strong unclipped nan dtype shape bounds crash tamper
docker rmi -f bmebench-b-$id:verify || true
python3 "$b/metrics.py"
```

