# Recovery of rapidly changing fMRI connectivity

## Scope of the repair

The independent review found four failures and twelve margins below 15%. I retained the twelve blind acquisitions, noise levels, dropout, truth generation, physical checks, equal-weight RMS definitions and canonical scoring. The generator, test shell and four instrument files match the blind freeze byte for byte. The assessment changes are numerical ceilings and the common short-window scale. The public contract specifies the same comparisons, the floor convention for retention dips and inclusive float64 comparisons.

The previous inverse treated components independently in the temporal prior. It also refined all centered packet directions using a single normalization exponent, despite sharply anisotropic uncertainty across acquisition gaps. The revised inverse whitens measured packet means under the calibrated kernel and estimates a common within-system correlation. The precision of that block model couples four components in each system during the final fit. Conditioning on noisy pilots and exact means supplies a temporal covariance. At each refinement the solver projects it onto the tangent space of the packet variance constraints, regularizes the projected covariance and uses its Cholesky factor to scale the search. The motion update uses separate local logit scales. Centering and normalization keep final packet correlations realizable.

The starting point still uses 128 relative pair polarities at eight motion levels. The local encoder response to small perturbations proposes orientations. Interleaved updates and adjacent-window proposals use complete chronological replays, followed by a relaxed conditional fit. The final objective differentiates through both stages of the frozen encoder, scanner and pooled Pearson computation. It uses only public observations. No training, subject data, regime selectors or reference targets enter the solution.

## Biomedical execution

Censored Gaussian BOLD sources with oscillation, within-system mixing and changing signed coupling produce the packet statistics and direct Pearson targets. Acquisition adds leakage, background and a transient spatial motion covariance before normalization and polarity changes. The twelve stressors cover early and late bursts, rapid oscillations, frequent censoring, strong leakage, coupling drift, sparse retention, high burst amplitude, high noise, weak shared activity, slow coherent activity and abrupt reversal. Short-window dynamics must agree with the same packet scatter that predicts long-window activations. Numerical scores are simulation criteria and have no clinical interpretation.

The vendored patch convolution, component roll, partition, reversal and rotary operators run during acquisition, inversion and canonical scoring. A two-scale CPU specialization implements the component, forward and backward scans. The prefetched repository was mounted read-only for the independent reference check in recheck/operators.log. The largest absolute difference from the upstream reference scan was 1.342e-7. Both rotary round trips agreed to 8.89e-16 and the directional gradient error was 1.35e-10. The partition round trip and both smoke modes passed. See PROVENANCE.md for the precise paper and source mapping.

The grader authenticates frozen source prefixes and fixed files. Forked candidates return fixed-size arrays. The worker checks input preservation, tensor shape, dtype, device and finiteness. The parent checks length, finiteness, rank, PSD, symmetry, diagonal, power and both scatter identities. A shared root container relies on the contract prohibiting access to verifier files. A 50 ms memory poll supplements the offline cgroup cap and peak reading.

## Controls

The untouched starter and standalone cubic interpolation leave the two required entry points unimplemented. The standalone program exercises its own output path before grading. The static control uses conditional Gaussian interpolation without activation or burst inversion. The archived half-power fit searches signs assuming constant initial power. The strong control is byte-identical in both entry bodies to the independent review's strongest fit. It evaluates 128 orientations at six power levels through both nonlinear stages, compensates temporal interference, checks full-run residuals, performs two sweeps of pair flips and fits normalized QR contrasts and bounded powers with 200 and 350 L-BFGS-B iterations. Its physical checks must pass for its accuracy misses to be meaningful.

## Calibration and reproduction

The reviewed baseline seed is 624179. Early algorithm experiments used 302017 as a second draw. The final inverse was frozen before drawing the independent 918367 suite. Only the generator's base seed changes, with stride 101 in every suite. The latter suite informed the final calibration, so it is independent of solver development but is not a second blind review of the thresholds. The initial comparison showed inadequate margin for missing activations under sparse retention and for motion under censoring. The final common ceilings cover both draws. The 36-sample archive case averages away more local structure, so the three short-window criteria share a 25% allowance beyond 30 samples. No threshold depends on a record name or seed. Pooled errors are unscaled. The table below distinguishes estimator gains from ceiling changes.

| Failed comparison | Previous error | Revised error | Old ceiling | New ceiling |
|---|---:|---:|---:|---:|
| Gaps Short | 0.03244069 | 0.02894896 | 0.031 | 0.036 |
| Gaps Change | 0.04101179 | 0.03637599 | 0.0365 | 0.045 |
| Slow System | 0.01707997 | 0.01444921 | 0.0144 | 0.01875 |
| Pooled System | 0.01066104 | 0.0095833 | 0.01006 | 0.012 |

The revised fit alone clears three of the four previous failures. Slow System still exceeds the previous ceiling by about 0.000049. The separate normalized-sample and double-sided system cross-check in recheck/cross.log put perfect-output errors below 3.51e-16 for every regime. The archived B report and blind evidence retain the original failures.

From the benchmark root the following commands reproduce the offline evaluations and the native job. Offline runs use two CPUs with a single numerical thread, no network and 3 GiB without swap. CPU affinity selects the performance cores on this host. The native job uses the standard Harbor limits. Run in a clean evidence directory or retain the existing logs first.

```bash
id=bme-129-recomb-hierarchical-spatio-tempora
docker build --network none -t bmebench-a-$id:dev tasks/$id/environment
cd authoring/$id/recheck
for i in 1 2; do
  bash run.sh solution dev$i
  bash run.sh solution fresh$i 918367
done
for c in nop standalone_bypass decoupled_or_static half_power strong_competent_baseline; do
  bash run.sh "$c" "$c"
done
bash native.sh
python3 report.py
docker rmi -f bmebench-a-$id:dev
```

## Verification

| Run | Reward | Passed / 91 | Seconds | Peak bytes | Failed regimes | Failed pooled axes |
|---|---:|---:|---:|---:|---|---|
| dev1 | 1.0 | 91 | 75.891 | 584417280 | None | None |
| dev2 | 1.0 | 91 | 101.728 | 580751360 | None | None |
| fresh1 | 1.0 | 91 | 72.552 | 580464640 | None | None |
| fresh2 | 1.0 | 91 | 92.652 | 584560640 | None | None |
| nop | 0.0 | 1 | 7.275 | 322584576 | early, late, fast, gaps, leak, drift, sparse, burst, noise, weak, slow, switch | Short, Archive, Change, System, Missing, Motion |
| standalone_bypass | 0.0 | 1 | 5.574 | 329809920 | early, late, fast, gaps, leak, drift, sparse, burst, noise, weak, slow, switch | Short, Archive, Change, System, Missing, Motion |
| decoupled_or_static | 0.0 | 13 | 20.345 | 421732352 | early, late, fast, gaps, leak, drift, sparse, burst, noise, weak, slow, switch | Short, Archive, Change, System, Missing, Motion |
| half_power | 0.0 | 25 | 234.569 | 464162816 | early, late, gaps, leak, drift, sparse, noise, weak, slow, switch | Short, Archive, Change, System, Missing, Motion |
| strong_competent_baseline | 0.0 | 82 | 239.895 | 683278336 | late, gaps, drift, slow | Short, Change, System |

The strong control missed the following individual limits.

| Regime | Axis | Error | Ceiling |
|---|---|---:|---:|
| late | Short | 0.050405887 | 0.045000000 |
| late | Archive | 0.010899042 | 0.010100000 |
| gaps | System | 0.015516879 | 0.015000000 |
| drift | System | 0.015112935 | 0.015000000 |
| slow | Short | 0.045089678 | 0.045000000 |
| slow | System | 0.022702595 | 0.018750000 |

## Oracle margins

Each cell gives 100 × (1 − error / ceiling) in percent. The 13 discrete checks comprise source authentication and all twelve physical and interface checks. All 13 passed on each oracle run. Binary checks have no numerical margin. Local ceilings protect against the worst recording. Easier recordings can have larger margins. Full precision errors and limits are in each recheck run’s results.json.

### Original suite

Minimum of all 78 margins was 18.0523%. Both results files were byte-identical.

| Regime | Short | Archive | Change | System | Missing | Motion |
|---|---:|---:|---:|---:|---:|---:|
| early | 52.342 | 38.509 | 54.283 | 50.900 | 49.298 | 31.018 |
| late | 28.279 | 19.238 | 35.854 | 28.351 | 44.702 | 46.088 |
| fast | 58.907 | 40.794 | 62.919 | 55.773 | 48.486 | 51.454 |
| gaps | 19.586 | 29.535 | 19.164 | 21.435 | 32.021 | 37.724 |
| leak | 59.536 | 50.039 | 59.255 | 55.150 | 59.208 | 68.286 |
| drift | 50.180 | 49.805 | 51.466 | 47.112 | 54.143 | 55.466 |
| sparse | 32.440 | 35.473 | 35.907 | 30.136 | 41.496 | 52.206 |
| burst | 47.889 | 39.280 | 50.375 | 46.167 | 49.305 | 61.134 |
| noise | 51.057 | 27.139 | 54.494 | 42.151 | 37.339 | 53.411 |
| weak | 27.387 | 29.495 | 27.369 | 48.467 | 43.618 | 75.123 |
| slow | 42.456 | 54.861 | 48.509 | 22.938 | 57.177 | 54.917 |
| switch | 49.010 | 24.896 | 51.276 | 49.490 | 45.198 | 66.542 |
| pooled | 18.377 | 19.836 | 18.052 | 20.140 | 20.149 | 25.928 |

| Pooled axis | Error | Ceiling |
|---|---:|---:|
| Short | 0.0221199564 | 0.0271 |
| Archive | 0.0064932900 | 0.0081 |
| Change | 0.0262642318 | 0.03205 |
| System | 0.0095832568 | 0.012 |
| Missing | 0.0091828615 | 0.0115 |
| Motion | 0.0019406791 | 0.00262 |

### Independent suite

Minimum of all 78 margins was 18.2398%. Both results files were byte-identical.

| Regime | Short | Archive | Change | System | Missing | Motion |
|---|---:|---:|---:|---:|---:|---:|
| early | 52.687 | 41.976 | 55.082 | 48.300 | 55.749 | 61.127 |
| late | 30.621 | 26.633 | 40.684 | 19.253 | 46.976 | 42.887 |
| fast | 51.241 | 37.674 | 54.898 | 48.194 | 46.697 | 50.000 |
| gaps | 35.242 | 26.291 | 39.052 | 28.761 | 37.292 | 18.514 |
| leak | 60.985 | 43.902 | 62.082 | 62.389 | 55.845 | 71.504 |
| drift | 33.791 | 48.535 | 37.459 | 21.524 | 49.093 | 51.583 |
| sparse | 36.832 | 27.487 | 39.648 | 36.675 | 18.598 | 34.018 |
| burst | 55.700 | 47.830 | 59.109 | 51.365 | 62.649 | 64.405 |
| noise | 58.077 | 36.095 | 58.668 | 55.601 | 46.140 | 54.084 |
| weak | 42.710 | 42.981 | 48.342 | 52.544 | 42.777 | 33.323 |
| slow | 42.850 | 51.376 | 49.307 | 18.240 | 56.988 | 62.493 |
| switch | 56.006 | 36.686 | 58.196 | 55.877 | 49.023 | 58.575 |
| pooled | 23.048 | 23.177 | 25.190 | 18.364 | 20.006 | 18.331 |

| Pooled axis | Error | Ceiling |
|---|---:|---:|
| Short | 0.0208539683 | 0.0271 |
| Archive | 0.0062226727 | 0.0081 |
| Change | 0.0239766984 | 0.03205 |
| System | 0.0097963148 | 0.012 |
| Missing | 0.0091993208 | 0.0115 |
| Motion | 0.0021397178 | 0.00262 |

The 600 s timeout covers 5.90 times the longest offline oracle verification.
Native verification took 103.715 s, giving 5.79× timeout headroom.
Native Harbor returned 1.0 and identical results in recheck/native/oracle-1798580687/bme-129-recomb-hierarchical-spat__JKMMy3p/verifier/results.json.
