# Role A validation

## What runs

Each assessment pairs a calibration cycle with a six-second field recording at 100 Hz. A deterministic phantom builds site-specific roll, pitch, yaw, translation, foot strikes and side-dependent motion. Relative rotations yield local angular velocity and the inverse attitude maps vertical gravity into each sensor. Pace, asymmetry, tremor, gain and site phase evolve between and within walks. Rotating straps, bias, impacts, noise and packet losses obscure the nominal motion. Each condition contains 24 separate subjects. The private phantom uses independent generator streams indexed by suite, condition and subject. All outcomes are simulated.

The public repair points extend the upstream FoldStandardizer and HierarchyConsistencyLoss. A separate worker receives just the stride and damaged walk, then the ten restored-signal head arrays. A pristine evaluator checks the model and tensors by digest, applies the original calibration-only channel transform, evaluates both recordings using the released four-expert model and verifies the two probability marginals and symmetric divergence with the original loss class. Thus every subject exercises ten windows of actual neural inference across the two recordings. No patient-level labels, downloads, model fitting or GPU are needed. An independent strict-load comparison on three seeded 200 by 36 inputs had maximum absolute difference zero for all ten outputs. The cleaned model has 611,684 parameters.

The checkpoint diverges from the descriptive architecture in the paper and lacks historical scaler state, as detailed in PROVENANCE.md. The objective is preserving clean responses under a defined calibration protocol. It carries no claim about diagnostic accuracy. Hard inference coherence extends the paper's soft loss. The clean heads are separately scored even where they disagree.

## Reference and controls

The reference estimates cyclic phase using a robust path over multisite invariant magnitudes. For each site it then refines phase, local rotations and two amplitude fields together using robust reweighting and a banded second-order smoothness system. It retains supported residual motion and enforces gravity length. Screening mass is reconciled across three levels, then conditional odds are redistributed and the supplied marginalization matrices close the tree.

The static control interpolates each channel, filters spikes, smooths and enforces gravity. The strong solver shares the global alignment and the same full probability treatment as the reference. It alternates local proper rotations by weighted SVD, multiresolution phase search, velocity-informed regularized gain fitting, outlier reweighting and filtered residual fusion. Its gravity length is valid, but its direction errors persist when sensor rotation competes with changing stride timing. The standalone control independently interpolates, smooths, enforces gravity and estimates stride rate by spectral analysis. It runs successfully on a sample file but leaves the required classes unchanged. The no-op leaves the starter entirely untouched.

## Test design and reproducibility

Harbor 0.28.0 parsed task.toml. Validation used the prescribed ARM64 dev image, solution installer and in-container tests/test.sh via the private run script. Each invocation used an auto-removed network-disabled container with two CPUs, four thread variables set to two and a 3 GiB cgroup limit. Peak bytes come from memory.peak. The 600 s verifier includes an inner 550 s process timeout. Raw logs are retained alongside this report. One pre-lock repeat under heavy shared-host contention took 121.246 s wall time (53.367 s user CPU), just over the 120 s target. Wall time is not a scoring metric. The table records the runs using the locked ceilings.

The calibration pilot used 32 subjects per condition. A preliminary seed 826419 exposed instability in a provisional split of the regime ceilings, especially for impact differences. The final design uses one universal per-condition ceiling for each axis. Both final suites run the same thresholds and code, changing only the generator seed in a temporary private verifier copy. Development uses 28713 and the final held-out stress test uses 5914231. The solver was frozen before the stress runs. After the first stress run, the global worst G ceiling was tightened from 0.070 to 0.0694 to bring 24.60% headroom within the target band. No other limit, signal generator, seed or method was changed in that adjustment. The two locked runs of each suite produced identical full-precision result dictionaries and also match both earlier runs before that tightening. Control scores were checked against the locked values using the original full-precision condition means. The change cannot turn an earlier failure into a pass.

| Run | Seconds | Peak bytes | Timeout multiple | Reward |
|---|---:|---:|---:|---:|
| dev-locked1 | 80.642 | 722112512 | 7.44× | 1.0 |
| dev-locked2 | 62.301 | 721965056 | 9.63× | 1.0 |
| stress-locked1 | 87.886 | 721944576 | 6.83× | 1.0 |
| stress-locked2 | 63.339 | 722485248 | 9.47× | 1.0 |
| nop | 5.026 | 713740288 | 119.38× | 0.0 |
| standalone_bypass | 5.789 | 714203136 | 103.64× | 0.0 |
| decoupled_or_static | 60.129 | 720035840 | 9.98× | 0.0 |
| strong_competent_baseline | 111.382 | 723824640 | 5.39× | 0.0 |

## Dual locks

L, W, G, D and H denote component errors for linear acceleration, angular velocity, gravity, foot acceleration increments and mean ten-head error respectively. Headroom is 100 times (limit minus error) divided by limit. Each worst row takes the maximum across the twelve condition means separately per column. The worst conditions need not be the same across columns.

| Lock | L | W | G | D | H |
|---|---:|---:|---:|---:|---:|
| Pooled limits | 0.19100000 | 0.06200000 | 0.05600000 | 0.07600000 | 0.03380000 |
| Pooled Dev | 0.1553033 (18.69%) | 0.0506321 (18.34%) | 0.0455319 (18.69%) | 0.0615670 (18.99%) | 0.0276246 (18.27%) |
| Pooled Stress | 0.1522044 (20.31%) | 0.0490704 (20.85%) | 0.0438288 (21.73%) | 0.0602462 (20.73%) | 0.0264311 (21.80%) |
| Worst limits | 0.23800000 | 0.07650000 | 0.06940000 | 0.10300000 | 0.03865000 |
| Worst Dev | 0.1922020 (19.24%) | 0.0629583 (17.70%) | 0.0589419 (15.07%) | 0.0838741 (18.57%) | 0.0327819 (15.18%) |
| Worst Stress | 0.1937024 (18.61%) | 0.0590395 (22.82%) | 0.0527798 (23.95%) | 0.0866277 (15.90%) | 0.0299011 (22.64%) |

All hard tests passed in each reference run. For 288 subjects per suite, 288 waveforms and 1,440 probability triples had valid shapes, finite values and bounds. All 691,200 gravity lengths met the 0.0001 tolerance. Probability confidence bounds, sum and marginal errors, and the unit-weight divergence met the contract. The discrete requirement is zero violations. There is no percentage slack for a zero-violation rule.

| Control | Reward | Pooled axes failed | Conditions failed | Conditions failing ≥2 axes |
|---|---:|---|---:|---:|
| nop | 0.0 | interface failure | unscored | unscored |
| standalone_bypass | 0.0 | interface failure | unscored | unscored |
| decoupled_or_static | 0.0 | LWGDH | 12 | 12 |
| strong_competent_baseline | 0.0 | WGDH | 12 | 4 |

| Control detail | L | W | G | D | H | Failed |
|---|---:|---:|---:|---:|---:|---|
| Static pooled | 1.04161046 | 0.35566902 | 1.18398305 | 0.27793028 | 0.27207619 | LWGDH |
| Strong pooled | 0.19065539 | 0.06424553 | 0.09164814 | 0.08547423 | 0.03453487 | WGDH |
| Strong 0 slow asymmetric | 0.17267139 | 0.06158128 | 0.10098643 | 0.07085220 | 0.03323762 | G |
| Strong 1 fast impacts | 0.20022157 | 0.06225528 | 0.08582319 | 0.10838213 | 0.03476519 | GD |
| Strong 2 variable pace | 0.16171132 | 0.05544048 | 0.08180004 | 0.07475305 | 0.03008255 | G |
| Strong 3 lateral lag | 0.16464515 | 0.05619451 | 0.08608420 | 0.07072162 | 0.03171317 | G |
| Strong 4 mount rotation | 0.12660611 | 0.04438864 | 0.07421800 | 0.05716965 | 0.02851379 | G |
| Strong 5 long packet losses | 0.19066321 | 0.05681659 | 0.07076642 | 0.08843340 | 0.03134926 | G |
| Strong 6 vibration | 0.19691367 | 0.06953521 | 0.10725766 | 0.09115928 | 0.03502352 | G |
| Strong 7 strap shocks | 0.20890049 | 0.07338428 | 0.09707932 | 0.08391091 | 0.04101342 | GH |
| Strong 8 slow drift | 0.19334831 | 0.06814599 | 0.09946476 | 0.07840455 | 0.03445713 | G |
| Strong 9 uneven fast | 0.23212174 | 0.07222064 | 0.09180700 | 0.11369761 | 0.03760729 | GD |
| Strong 10 combined faults | 0.22363999 | 0.07209441 | 0.09571552 | 0.09804314 | 0.03813054 | G |
| Strong 11 tremor | 0.21642181 | 0.07888903 | 0.10877512 | 0.09016329 | 0.03852491 | WG |

The controls demonstrate measured discrimination. No independent frontier agent trial has been run in Role A.
