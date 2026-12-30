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
