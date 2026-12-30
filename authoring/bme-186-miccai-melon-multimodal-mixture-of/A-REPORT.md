# Role A | Round 1 engineering report

## Scope and evidence

This T08_BSWS task runs offline on linux/arm64 with the neuro-signal base, two CPU cores and no GPU or additional installs. I read the entire previous B report before editing. The previous A report and status are under `r0/`. The archived task in `easy-pool` is unchanged. The existing B and C reports and statuses describe Round 0.

The pinned upstream code and paper mapping are in PROVENANCE.md. The 20 Hz triaxial wrist signal, overlapping 60 s statistics, signed elevation, 64/32 mean-channel log spectrum, gated temporal embedding, sparse and shared experts, additive multimodal attention and four sigmoid heads remain on the numerical path. The synthetic mechanical system and compact fixed weights are engineering extensions. There are no patient records, supervised training, or claims about clinical efficacy.

The private scalar replay in `check/physics.py` checked each component of pickup over 2400 samples, including lag taps across clock changes, with maximum absolute error 8.62e−14 g. The same check observed all five packet run lengths. In `r1/final/trace.log`, hooks observed the embedding, shared expert, sparse dispatch, spectral branch, attention and first head once each on a complete shift. Replacing just A with its ideal counterpart changed mean absolute output by 0.000820. Replacing just D changed it by 0.000760. The public smoke passed and exposes only shape, dtype and finiteness on a single clean synthetic call.

## Structural escalation

Each shift has 24 bursts of 7200 triaxial readings. The bed stream now has 288 unknown whole and fractional alignment offsets per shift. Each 30 s reset can split a minute and cuts across the histories of the two lag taps. The aligned reference feeds a signed quadratic, multi-axis mechanical transfer. Gains drift between minute knots. A directional state and a bounded loading state driven by the *clean* wrist waveform modify the transmitted force. Both retain history through clock jumps, gain knots, glitches and lost packets. Noise, clustered spikes and denser runs of missing packets are applied at the receiver. Treating the contaminated wrist as the mechanical state feeds bed motion back into its own correction. The acquisition model is retrospective to preserve the whole-shift readout.

The oracle profiles competing alignment hypotheses and refines fractional timing against a local fit. It alternates an inverse directional transformation, robust shared-knot regression and updates of both contact states. A movement-dependent precision refit precedes overlapping waveform estimates with gaps and candidate transients projected out. Earlier experiments retaining only one fractional solution sometimes locked to the wrong branch near half-sample delays. The final implementation retains and compares competing solutions. No phantom state or seed is passed to the estimator.

Twelve shifts exercise rapid drift, nonlinear shocks, in-band tones, fast harmonics, long packet loss, clustered transients, high read noise, rest during transport, steep elevation, heterogeneous activity, correlated reference axes and combined stress. Each receives a fresh waveform, reference, contact trajectory, gains, delays and telemetry. Temporal alignment, movement fidelity and spectral fidelity compete across both rest and motion. Each of the six errors has a pooled mean limit and an individual limit enforced on every shift. Structural checks include the registered entry points, byte and parameter integrity, whole-shift input values after the float32 cast, array recomputation, a repeated probe and the process RSS bound. Timing covers generation and scoring. Instrumentation is a correctness test inside the same interpreter and does not isolate malicious code.

## Winner recovery

`recover.py` replays the reviewed source edits from the winning trial's trajectory. It respects both reversions and includes the final Cholesky edit. A transcript check matches both sizes and the first 250 printed lines at step 70. `r1/final/replay.txt` records the trajectory and recovered file digests. The recovered code in `a-controls/r0_winner/` passes the archived verifier with 23/23 checks and 1.0. Every reported regime metric agrees with the original Harbor result. The same files enter Round 1 without a wrapper, changed call signature or forced failure.

## Calibration and revalidation

An early holdout with seed offset 811375193 exposed a one-sample alignment error in regime 10. This run remains in `r1/pre_repair.log`. The solver now uses the shared-knot residual to identify suspect epochs and compares more candidate phases in those epochs. The previously failed shift and all other shifts pass on replay. That set became a regression test. A second pilot with offset 119312851 passed, but the maximum active first-difference RMS margin was 12.96%. The original active RMS mixed the error of packet interpolation into a measurement of ordinary movement. The final active metric uses first-difference MAE on received active pairs. Every missing sample is still scored by lost RMS and downstream views. A further pilot (offset 203086609) passed but raw active and lost errors varied with the motion intensity and the difficulty of the missing intervals. Its worst active margin was 12.03%. The final contract therefore measures the relative change error against clean change magnitude, and the gap error against the interpolation difficulty of the actual gaps with ideal endpoints. Quadrature floors keep denominators positive. Both scales are fixed independently of X. The signal generator and solver stayed fixed during the change to relative errors. All calibration and regression sets are separate from the final validation.

The oracle does not import the verifier. Development uses shift seeds 479300 through 479311 and probe seed 479007. The final validation offset was drawn after freezing the task. It changes all thirteen seeds and nothing else. Each validation call uses the same array rules, frozen files, runtime instrumentation, physical model and scoring code.

The validation offset is 206007719, recorded in `r1/final/heldout_seed`. `r1/final/frozen.sha256` covers the public files, verifier and installed solution sources. `verify_runs.py` checks the hashes, exact replay, two-run agreements, negative controls, headroom and runtime.

## Docker evidence

| Run | Reward | Checks passed | Elapsed s | Peak RSS MiB | 540 s / elapsed |
|---|---:|---:|---:|---:|---:|
| `dev1` | 1.0 | 23/23 | 48.287 | 1046.18 | 11.18× |
| `dev2` | 1.0 | 23/23 | 42.823 | 1031.35 | 12.61× |
| `fresh1` | 1.0 | 23/23 | 49.326 | 1031.18 | 10.95× |
| `fresh2` | 1.0 | 23/23 | 41.312 | 1038.46 | 13.07× |
| `correction` | 1.0 | 23/23 | 47.627 | 1045.48 | 11.34× |
| `r0_winner` | 0.0 | 5/23 | 115.416 | 667.60 | 4.68× |
| `strong_competent_baseline` | 0.0 | 7/23 | 40.025 | 1028.99 | 13.49× |
| `decoupled_or_static` | 0.0 | 5/23 | 37.064 | 1041.59 | 14.57× |
| `standalone_bypass` | 0.0 | 9/23 | 49.637 | 1044.43 | 10.88× |
| `nop` | 0.0 | 3/23 | 4.607 | 615.40 | 117.21× |

The five required control sources are in `a-controls/`. All five ran the actual verifier. Each scored result log in `r1/final/` contains the JSON, numeric reward and cgroup peak in bytes. Runtime above is the verifier's internal elapsed time. Headroom uses the inner 540 s deadline, stricter than the 600 s outer limit. The 1280 MiB RSS check includes the evaluator.

* The recovered winner still passes the integration checks. Every shift breaches all six error limits.
* The upgraded baseline keeps the full fractional alignment, shared-knot fit and iterative two-state inverse. A band-limited pilot, repeated impulse screening, cubic gap repair and local multiaxis Wiener attenuation replace the final covariance-based estimation. This control preserves both views and the readout. It improves the mean movement-change error from 0.0973 to 0.0888, but its mean gap error rises from 0.437 to 1.386. It misses four pooled limits.
* The decoupled control keeps synchronization, continuous knots, nonlinear reference channels, precision refit and gap posterior. It assumes the coupling is independent of wrist motion.
* The standalone estimator produces the same 72 reported shift errors as the oracle through an alternate module. It fails the required preprocessing entry points even with correct numeric outputs.
* The untouched starter stops at the missing restore method. Its recorded exceptions come from the real call path.

| Source | Regimes failed | Pooled limits failed | Quiet | Active | Lost | A | D | P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 0/12 | 0/6 | 0.00106964 | 0.0973201 | 0.43677 | 0.0166179 | 1.30079 | 0.00168155 |
| r0_winner | 12/12 | 6/6 | 0.0362897 | 2.49553 | 3.5905 | 1.87199 | 17.1475 | 0.32415 |
| strong_competent_baseline | 12/12 | 4/6 | 0.00205812 | 0.08876 | 1.38625 | 0.0274592 | 1.52437 | 0.00317621 |
| decoupled_or_static | 12/12 | 6/6 | 0.00480827 | 0.216513 | 0.947392 | 0.0757255 | 3.32576 | 0.0177144 |
| standalone_bypass | 12/12 | 0/6 | 0.00106964 | 0.0973201 | 0.43677 | 0.0166179 | 1.30079 | 0.00168155 |
| nop | 12/12 | unavailable | — | — | — | — | — | — |

## Error ceilings

Each margin is 100 × (1 − error / ceiling). The pooled error is the unweighted mean over twelve shifts. The individual column reports the largest error across the twelve independently enforced ceilings. Both repeats agree for all 72 errors in each battery. Values below are rounded only for presentation.

### Development

| Error | Mean | Limit | Margin | Worst shift | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| quiet_rms | 0.0010696446 | 0.00134 | 20.18% | 0.0013666174 | 0.001705 | 19.85% |
| active_relative | 0.097320077 | 0.123 | 20.88% | 0.11682444 | 0.15 | 22.12% |
| gap_relative | 0.43676997 | 0.55 | 20.59% | 0.50847063 | 0.65 | 21.77% |
| A_mae_scaled | 0.016617918 | 0.0209 | 20.49% | 0.022631964 | 0.0277 | 18.30% |
| D_rms_clipped | 1.3007948 | 1.64 | 20.68% | 1.5537818 | 1.99 | 21.92% |
| P_mae | 0.0016815454 | 0.0021 | 19.93% | 0.0022733162 | 0.0029 | 21.61% |

### Held-out validation

| Error | Mean | Limit | Margin | Worst shift | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| quiet_rms | 0.0010715927 | 0.00134 | 20.03% | 0.0013639438 | 0.001705 | 20.00% |
| active_relative | 0.097913908 | 0.123 | 20.40% | 0.1213892 | 0.15 | 19.07% |
| gap_relative | 0.43569584 | 0.55 | 20.78% | 0.50895028 | 0.65 | 21.70% |
| A_mae_scaled | 0.016441761 | 0.0209 | 21.33% | 0.023298953 | 0.0277 | 15.89% |
| D_rms_clipped | 1.302105 | 1.64 | 20.60% | 1.57106 | 1.99 | 21.05% |
| P_mae | 0.0016593467 | 0.0021 | 20.98% | 0.0023886566 | 0.0029 | 17.63% |

## Reproduction

Use `./reproduce` from this private directory on the ARM64 host for a full sequential rerun. It replaces the corresponding logs. For individual runs, use `./build`, `./run replay`, `./run oracle`, `./run oracle "bash /check/stress.sh $(cat r1/final/heldout_seed)"` and `./controls`. Repeat the two oracle commands to compare metrics. Run `./run oracle 'python3 smoke.py && python3 /check/physics.py && python3 /check/trace.py'` for the scalar comparison and hooks. The private runner uses disposable containers, no network, a 3 GiB cgroup without swap and all four two-thread settings. The build tag is `bmebench-a-bme-186-miccai-melon-multimodal-mixture-of:r1`. Remove it after testing.

As an independent arithmetic check, `verify_runs.py` parses the public table, recomputes all six aggregate comparisons and checks the two scaled errors against saved raw results and the separate mask calculation in `check/severity.py`. The public handoff lists SHA-256 digests for the eleven public files. The anonymity scan covers the task tree, including private test and solution text. The private provenance record, transcript replay, controls and results remain outside the task. The synthetic shifts and two seed batteries qualify this benchmark only. They do not establish generalization to all seeds or real patients.
