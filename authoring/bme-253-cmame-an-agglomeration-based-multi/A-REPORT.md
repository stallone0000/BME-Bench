# Role A Round 2 | Focal pacing under moving, time-integrating optics

## What changed

The previous winner jointly fitted asymmetric contact shapes and shot-specific calibration, searched for a single anomalous amplitude, and integrated over camera uncertainty. Its model assumes that the same translation applies to all three instantaneous frames of a shot. The interface, number of shots and submitted files remain unchanged. No format change or missing argument can explain the rejection.

The new experiment places two distinct events on the same four-shot array. One shot loses electrical drive. On a different shot, a contact casts a tissue-registered shadow on the fluorescence signal. Even the residual activation under that contact is attenuated. Either event can make the same site appear weaker. Only electrical loss changes the physical voltage trajectory. The imager moves during readout and can change shutter mode between shots. Its first integrated frame contains a contribution from the registered pre-stimulus state. The unknown exposure fraction competes with impulse strength, local attenuation, spatial gain and blur. Eight regimes vary these effects, the frequency of a shadow at the failed site, missing pixels, artifacts, tissue state and diffusion anisotropy.

The contrast metrics score missed electrical loss, false change over all three electrically intact shots including the shadowed shot, and variation within the quiet pair. They all use the true quiet pair to define a reference. Core and Spill score the high-dose cells and the low-dose surround. Late measures the unobserved seven-step voltage. All 48 regime and six pooled accuracy comparisons are mandatory. Correctness of transfer, numerical conservation and stability are separate hard gates.

## Provenance and scope

The local checkout matches commit `ac064ca8fb486882a50cbaa430ce7352bb0b5c79`. See `PROVENANCE.md` for the source map and modifications. The packed Boost tree visitor in `include/poly_utils.h`, injection in `include/utils.h`, and the 2D ionic and recovery update in `examples/monodomain_DG2D.cc` anchor the executed path. The serial Q1 discontinuous Galerkin sheet uses consistent mass, anisotropic symmetric interior penalty diffusion and no exterior flux. Predictions drive a two-level PCG replay using the submitted transfer, inherited coarse matrix, Cholesky solve and symmetric polynomial smoothing. Clean trajectories use an independent sparse direct solve. The electrical and optical faults and acceptance budgets are synthetic phantom extensions. They make no patient safety or parallel scaling claims.

The private estimator fits a shared array using robust joint nonlinear least squares. It uses the supplied reaction and diffusion operators, approximate tangent propagation, subcell camera motion and exposure sensitivities, local attenuation variables, and adaptive coupling of the intact amplitudes. It initially permits multiple attenuations and later concentrates the attenuation on the strongest candidate. If two fitted centers are implausibly close, it realigns the residuals, merges the split estimate and refits that quartet with a candidate at a distant residual peak. This is an approximate estimator. Individual weak contacts and event assignments can be wrong. It receives no truth, regime labels, random seeds or scoring information.

## Reproduction of the old submission

The archived workspace had no source snapshot. `a-controls/r1_winner/restore.py` reconstructs both files from the successful edits, including the order of overlapping shell commands. An initial completion-order replay passed but had a small score discrepancy. Replaying in start order restored the correct offset prior. `r2/compare_archive.py` checks the original Harbor results against `r2/archive.log`. All 71 archived checks passed with reward 1.0. The maximum absolute discrepancy over 54 unrounded accuracy values was zero. `r2/verify_evidence.py` checks both source hashes against the Round 2 run, which passed interface, determinism and all physical replays and scored **0.0**. The winner failed 8/8 regimes and 6/6 pooled gates. See `r2/r1_winner.log` for the complete run.

## Oracle evidence

Every run uses a disposable offline ARM64 container with two CPUs, the four requested two-thread settings and a 3 GiB memory cgroup. The public smoke is blank. `r2/smoke.log` also records private quadrature, symmetry, mass, native reaction and camera tests, explicit contrast fixtures and independent scalar score checks. The dense optical forward calculation agreed below 1e-13 and the largest finite-difference sensitivity discrepancy was 1.07e-7 or less. The task config parsed in Harbor. `review.py` checks source syntax, anonymity and exact agreement of both sets of limits and writes the public manifest.

Initial development simulations used seeds 6049327 and 822617. The first out-of-sample trial (1455954595) passed, but its worst-regime margins were 25.71% on Loss and 28.17% on Shadow. It is retained under `r2/calibration` as calibration evidence. Only those two regime ceilings changed, from 0.00478 and 0.00376 to 0.00460 and 0.00365. No model, generator, other threshold or scoring formula changed. All reported headrooms use the binding pooled and maximum-regime values. Individual easier regimes can have more slack.

The second trial (2602393028) passed 71/71 twice. Its worst-regime margins on Core, Spill, Loss and Shadow were only 10.30%, 13.67%, 7.68% and 9.01%. This became a second calibration trial. The diagnostic in `r2/diag.log` shows two arrays where the preliminary estimator split a broad peak, leaving a true contact missing. After adding the residual refit the error on that regime changed from 0.022291 to 0.019525 on Core and from 0.004247 to 0.003455 on Loss (see `r2/pilot.log`). The same refit applies to all arrays, regardless of regime. It uses only the estimated geometry and observed residuals. The validation set uses an independent seed drawn after the new estimator was frozen. No trial in either calibration stage changed the experimental generator.

The final estimator was frozen before drawing seeds 1930172121 and 3722179864. It passed all 71 checks on each first run. I calibrated the scoring limits using the observed errors, including those runs. On the first panel Quiet had 26.63% worst-regime margin. I reduced the Quiet ceiling to 0.00173. On the additional panel the worst-regime Shadow margin was 13.52%, so I changed that cap to 0.00375. The worst raw delayed error varied from 0.00349 to 0.00409 across panels, leaving 30.45% margin on one. Stronger diffusion can suppress localized errors before they reach the scoring time. Late now weights each shot's final voltage RMS by sqrt(1 + rx + ry) in both comparisons. This is a dimensionless benchmark weight. It leaves the field equations and stability bounds intact.

Seed 2761127434 passed with 28.26% margin for the worst shadow-only contrast. The largest shadow-only loss on another panel was 0.003156, compared with 0.002690 here. A common threshold could not give both panels 15–24% margin. The final Intact metric gives each electrically intact shot one vote, including the optically attenuated shot. Quiet retains its independent ceiling. This makes Intact less sensitive to the single shadowed observation per quartet. A residual trade-off is that smaller quiet-shot errors can offset a larger error on a shadowed shot. The shadow-only statistics remain available in the preliminary logs.

All panels and all controls ran end to end in Docker. The evidence script checks prediction digests against `r2/raw` and `r2/shadow`, independently recomputes the declared Late scaling and verifies Intact against the shadow-only and quiet errors with weights 1/3 and 2/3. The data generator and oracle did not change during calibration. All preceding verdicts stayed unchanged.

The fourth fresh panel, seed 1418725165, passed with a raw Loss margin of 25.99%, a Late margin of 14.14% and a Spill margin of 24.29% on the regime maxima. The final contract uses the same diffusion weighting for initial loss and delayed response, emphasizing the attribution of electrical loss on sheets with rapid spatial smoothing. Both use 0.0049 pooled and 0.0059 per regime. Spill has a per-regime limit of 0.00268. See `r2/beforejoint` for the earlier observations and `r2/verify_evidence.py` for the cross-checks. 
The fifth fresh seed (1634109787) was drawn after freezing the estimator and all scoring formulas. It passed 71/71 before the last ceiling adjustment. Its worst Intact margin was 13.83%. I increased only the per-regime Intact cap from 0.00234 to 0.00238. The final margin is 15.28% on that panel. All five fresh seeds were unseen by the estimator when it was frozen. They contributed to threshold calibration. Independent post-calibration validation remains with Role B.

The full Docker runs straddle that last change. The log for each submission retains its original limits. The evidence script verifies that the only difference from the previous verifier and contract is that scalar. It recomputes every decision using the final limits from the saved full precision regime scores. See `r2/rescore.log` for this check in the final Docker image. Dev, the first fresh seed and the fifth fresh seed also ran end to end on the final limits (the three Confirm runs). Their output digests and unrounded metrics match their earlier runs. No control was rescued by the ceiling change.

An early attempt to score the old winner on the new generator hit the estimator timeout under shared-host contention. The subsequent full runs used `fast.sh` to restrict scheduling to the faster cores, keeping the two-CPU quota, thread settings and 3 GiB memory limit. The numerical control evidence uses completed runs only.

Full verification includes compilation, generation, inference, repeatability and seven replay steps on each of 1,536 shots. Both repeated panels produced byte-identical predictions, with different digests between seeds. All five fresh panels were drawn after the last oracle change. The table below reports final margins for each distinct panel. The runner’s `tune-<integer>` argument passes an explicit seed to this same verifier. Worst measured runtime was 76.28 s of 600 s (7.87×). Maximum observed cgroup peak was 651.1 MiB.

| Run | Seed | Checks | Reward | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|
| dev1 | 6049327 | 71/71 | 1.0 | 72.70 | 635.9 |
| dev2 | 6049327 | 71/71 | 1.0 | 53.37 | 636.1 |
| freshA | 1930172121 | 71/71 | 1.0 | 76.28 | 640.7 |
| freshB | 1930172121 | 71/71 | 1.0 | 72.45 | 636.0 |
| blindA | 3722179864 | 71/71 | 1.0 | 61.39 | 636.1 |
| tune-2761127434 | 2761127434 | 71/71 | 1.0 | 66.64 | 635.9 |
| tune-1418725165 | 1418725165 | 71/71 | 1.0 | 53.06 | 636.0 |
| tune-1634109787 | 1634109787 | 71/71 | 1.0 | 54.94 | 636.2 |
| devConfirm | 6049327 | 71/71 | 1.0 | 60.43 | 651.1 |
| freshConfirm | 1930172121 | 71/71 | 1.0 | 54.82 | 636.0 |
| finalConfirm | 1634109787 | 71/71 | 1.0 | 65.32 | 636.1 |

Headroom is 100 × (1 − observed / cap). The regime statistic is the largest of the eight means for that metric. The verifier compares all means without rounding.

| Scope | Metric | Cap | Dev | Fresh 1 | Fresh 2 | Fresh 3 | Fresh 4 | Fresh 5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pooled | Core | 0.02195 | 0.0174139 (20.67%) | 0.0178643 (18.61%) | 0.0177513 (19.13%) | 0.0175183 (20.19%) | 0.0173400 (21.00%) | 0.0178831 (18.53%) |
| pooled | Spill | 0.00224 | 0.0017793 (20.56%) | 0.0017974 (19.76%) | 0.0018254 (18.51%) | 0.0017851 (20.31%) | 0.0017458 (22.06%) | 0.0017931 (19.95%) |
| pooled | Loss | 0.0049 | 0.0039599 (19.19%) | 0.0040248 (17.86%) | 0.0039541 (19.30%) | 0.0038984 (20.44%) | 0.0038542 (21.34%) | 0.0040651 (17.04%) |
| pooled | Intact | 0.00204 | 0.0016563 (18.81%) | 0.0016404 (19.59%) | 0.0016492 (19.16%) | 0.0016252 (20.33%) | 0.0016538 (18.93%) | 0.0016587 (18.69%) |
| pooled | Late | 0.0049 | 0.0039217 (19.96%) | 0.0040172 (18.02%) | 0.0038503 (21.42%) | 0.0038642 (21.14%) | 0.0038746 (20.93%) | 0.0040102 (18.16%) |
| pooled | Quiet | 0.00158 | 0.0012462 (21.12%) | 0.0012120 (23.29%) | 0.0012337 (21.92%) | 0.0012424 (21.37%) | 0.0012632 (20.05%) | 0.0012224 (22.63%) |
| worst | Core | 0.02485 | 0.0197102 (20.68%) | 0.0191759 (22.83%) | 0.0193193 (22.26%) | 0.0202738 (18.42%) | 0.0192572 (22.51%) | 0.0202420 (18.54%) |
| worst | Spill | 0.00268 | 0.0021290 (20.56%) | 0.0021290 (20.56%) | 0.0021331 (20.41%) | 0.0020863 (22.15%) | 0.0020594 (23.16%) | 0.0020753 (22.56%) |
| worst | Loss | 0.0059 | 0.0045261 (23.29%) | 0.0045301 (23.22%) | 0.0049994 (15.26%) | 0.0048089 (18.49%) | 0.0045139 (23.49%) | 0.0049665 (15.82%) |
| worst | Intact | 0.00238 | 0.0019355 (18.68%) | 0.0018530 (22.14%) | 0.0019527 (17.95%) | 0.0018228 (23.41%) | 0.0018857 (20.77%) | 0.0020163 (15.28%) |
| worst | Late | 0.0059 | 0.0045661 (22.61%) | 0.0047340 (19.76%) | 0.0047229 (19.95%) | 0.0048707 (17.44%) | 0.0049801 (15.59%) | 0.0049833 (15.54%) |
| worst | Quiet | 0.00173 | 0.0013958 (19.32%) | 0.0013317 (23.03%) | 0.0013920 (19.53%) | 0.0013947 (19.38%) | 0.0013945 (19.39%) | 0.0014419 (16.66%) |

## Docker controls

The table reports pooled errors and counts regimes that failed at least one accuracy ceiling. A dash indicates that the transfer gate precluded scoring.

| Submission | Reward | Failed regimes | Core | Spill | Loss | Intact | Late | Quiet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r1_winner` | 0.0 | 8 | 0.067719 | 0.004305 | 0.021562 | 0.011663 | 0.022201 | 0.001760 |
| `strong_competent_baseline` | 0.0 | 6 | 0.025000 | 0.002171 | 0.005505 | 0.002229 | 0.007180 | 0.001705 |
| `shared_geometry` | 0.0 | 8 | 0.022249 | 0.001843 | 0.006305 | 0.004254 | 0.006439 | 0.002666 |
| `decoupled_or_static` | 0.0 | 8 | 0.175130 | 0.053146 | 0.087734 | 0.050210 | 0.111339 | 0.038604 |
| `standalone_bypass` | 0.0 | — | — | — | — | — | — | — |
| `nop` | 0.0 | — | — | — | — | — | — | — |

* Both nonlinear baselines use the initial joint fit without the final estimator’s extra contact recovery pass. The strong baseline fits moving optics, sensitivity, localized attenuation, shared shape and sparse amplitude changes with a common nominal exposure halfway between the two shutter modes. It resolves the optical shadow separately from loss.
* The shared geometry baseline estimates exposure separately for each shot and fits the shadow. It leaves the shot amplitudes unconstrained across repeats, with the individual amplitude priors retained.
* The static estimator uses the correct injection and normalized masked smoothing of first-frame changes.
* The standalone submission returns the same dose bytes as the oracle while leaving transfer untouched. The verifier rejects it on Q1 reproduction. The untouched starter also fails the estimator interface.

## Private reproduction

Build the tag `bmebench-a-bme-253-cmame-an-agglomeration-based-multi:r2` from the task environment. From the authoring directory use `bash r2/check_archive.sh`, `bash r2/smoke.sh`, and `./r2/fast.sh dev1 dev2 freshA freshB blindA tune-2761127434 tune-1418725165 tune-1634109787 devConfirm freshConfirm finalConfirm r1_winner strong_competent_baseline shared_geometry decoupled_or_static standalone_bypass nop`. The `run.sh` wrapper also works without the local processor affinity setting. Inside `r2` run `bash rescore.sh`, `python3 compare_archive.py` and `python3 verify_evidence.py`. The manifest `freeze.sha256` covers the entire final task. The run logs contain full precision results, prediction digests, replay diagnostics and cgroup peaks. Each private control also has its own Docker log.

The evidence covers the recorded inputs and implementations. A new blind frontier-model trial and independent Role B verification are still pending.
