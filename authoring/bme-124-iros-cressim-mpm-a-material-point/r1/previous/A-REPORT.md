# Role A repair and release measurements

## What changed

The frozen B suite is preserved at round3/regression. It matches b-controls/blind3/frozen.sha256. An offline rerun with the original image contents reproduced Cauchy 91/91 (round3/reproduction.json). Its largest relative error increase was too small for a fair change of limits. Restoring the old suite was also inadequate.

The new 12 calibration maneuvers require inference of a common subframe sampling pattern from two asynchronous instruments and partially visible tissue markers. A load-dependent multiplexer error can select the complementary phase on one tool, with gain loss and pickup. Both tools can plausibly agree with different timings. At least one reaction vector is present without this fault at each exposure. Detections must generalize to an independent drive with rotated thread, different inertias and a repeating clock. Scoring uses raw full-field midpoint checks, then exposure-integrated impulses and moments, raw tissue motion, raw final strain-related deformation and both normalized parameter groups. Even a perfect clock cannot compensate for incorrect raw transfer or tissue and interface estimates.

Preload repeatability is a synthetic model of calibration uncertainty. Fixed hidden changes of 1.064–1.736% and 0.266–0.434% of the respective parameter widths separate calibration and target in the tissue and interface groups. The full uncertainty is included in the measured errors below. No subtraction, score offsets, relative advantage over controls or oracle-dependent grading. These are simulator tolerances without a patient safety interpretation.

## Physical execution

The hot path is the extracted host solver in engine.cpp and core. Each of 512 particles visits the quadratic 27-node stencil on a 16³ grid, carries a finite-deformation gradient and advances its own fading stress. Active nodes query the finite arc and the closest segment of the driven strand. The reference eliminates shared nodal velocities and solves for both twists, returning impulses to tissue. The observer recomputes the opposite linear and angular reactions and enforces the final relative velocity law on every call, including numerical sensitivities. The fixed gather advances positions and deformation gradients. See PROVENANCE.md for equation and release mappings.

The independent reference binary in b-controls/blind3/ref supplies clean calibration, midpoint and replay fields. The oracle infers integer shifts from the acquisition edges, fits ten constitutive and interface parameters jointly with all exposure phases, and projects out sensor drift and frame registration. It also re-evaluates competing tool-specific phase fits using their transverse residuals and robust drift estimates. This prevents the common clock estimate from remaining near a faulty readout during local optimization. Oracle inputs consist exclusively of public data passed to the compiled solver.

The protocol specifies frame origin, units, pressure and impulse conventions, sample ordering, prehistory, phase repetition, reaction signs, angular reference, dropout precedence, load ranking ties, stencil boundaries, segment ties, clock edges and scoring reductions. The only smoke fixture is a one-particle, one-frame interface exercise. Starter and reference both pass it. All fixed source digests and the public anonymity inventory were regenerated.

## Validation design

The frozen panels use separate seed ranges for new acquisitions and sensor errors, marker draws, parameter perturbations and replay speed variations. They share the twelve physical protocol strata, nominal specimen families, preload directions, replay geometry and nominal drive directions. This checks repeat acquisitions within those strata. It does not establish a guarantee for arbitrary new phantoms. The 12 strata cross three acquisition lengths and four sensor noise scales with 36–80 replay frames, needle masses from 8 to 41 mg and relaxation times from 0.240 to 0.564 ms. The second instrument is 4 mg heavier during replay. Only five to nine markers are visible per frame.

From round3 use bash gen.sh with an empty output directory name and seed 4287701 or 8042781 to regenerate the JSON data, then compare against echo and fresh respectively. The final scoring scripts are in the task tests and fresh. The pre-holdout manifest locks algorithm and ceilings. The envelope audit adjusted the free speed description to cover the analytic bound of the blended drive. No changes to oracle, score rules or thresholds were made from holdout results.

Run python3 audit.py final fresh and python3 verify.py final fresh, then bash batch.sh and python3 report.py. The runner builds only the authorized dev tag, uses offline disposable Docker containers with two CPUs and 3 GiB and mounts the evaluation files read-only. Remove the dev image after verification. All paths below are relative to round3 unless indicated. The final logs supersede the exploratory runs.

## Binding error gates

Margin is 100 × (1 − score / ceiling). Worst is the maximum of 12 errors for that axis. The same individual cap applies to every specimen. Both pooled and worst margins are checked independently.

| Gate | Axis | Ceiling | Development | Margin | Holdout | Margin |
|---|---|---:|---:|---:|---:|---:|
| mean | tissue | 0.0171 | 0.013628565 | 20.301% | 0.013510578 | 20.991% |
| mean | interface | 0.00425 | 0.003388078 | 20.281% | 0.003390158 | 20.232% |
| mean | impulse | 0.00141 | 0.001117013 | 20.779% | 0.001114808 | 20.936% |
| mean | moment | 0.00181 | 0.001462516 | 19.198% | 0.001464524 | 19.087% |
| mean | markers | 0.00478 | 0.003802151 | 20.457% | 0.003792795 | 20.653% |
| mean | deformation | 0.0117 | 0.009366592 | 19.944% | 0.009275491 | 20.722% |
| worst | tissue | 0.02235 | 0.018073224 | 19.135% | 0.017620495 | 21.161% |
| worst | interface | 0.00547 | 0.004363288 | 20.232% | 0.004390955 | 19.727% |
| worst | impulse | 0.00219 | 0.001714688 | 21.704% | 0.001757677 | 19.741% |
| worst | moment | 0.00256 | 0.002045507 | 20.097% | 0.002058660 | 19.584% |
| worst | markers | 0.0064 | 0.005085699 | 20.536% | 0.005070008 | 20.781% |
| worst | deformation | 0.01725 | 0.013432884 | 22.128% | 0.014003879 | 18.818% |

## Docker checks

Each run includes build and isolation, 12 midpoint comparisons, 72 specimen scores and six mean scores. A failed simulation vetoes the affected checks. The final two columns count independent numerical failures by family and specimens with two or more failed score axes. Cgroup peaks are bytes. Time covers test.sh including the static build.

| Run | Pass | Fail | Reward | Seconds | Peak | Numerical failures | ≥2 axes |
|---|---:|---:|---:|---:|---:|---|---:|
| final-oracle1 | 91 | 0 | 1.0 | 23.252 | 527163392 | none | 0 |
| final-oracle2 | 91 | 0 | 1.0 | 40.424 | 526233600 | none | 0 |
| fresh-oracle1 | 91 | 0 | 1.0 | 30.741 | 526606336 | none | 0 |
| fresh-oracle2 | 91 | 0 | 1.0 | 32.932 | 526307328 | none | 0 |
| final-nop | 1 | 90 | 0.0 | 4.899 | 126115840 | tissue 13, interface 13, impulse 13, moment 13, markers 13, deformation 13 | 12 |
| final-standalone_bypass | 1 | 90 | 0.0 | 2.871 | 509820928 | tissue 13, interface 13, impulse 13, moment 13, markers 13, deformation 13 | 12 |
| final-decoupled_or_static | 1 | 90 | 0.0 | 6.331 | 448757760 | tissue 13, interface 13, impulse 13, moment 13, markers 13, deformation 13 | 12 |
| final-cauchy | 14 | 77 | 0.0 | 37.638 | 526090240 | tissue 12, interface 13, impulse 13, moment 13, markers 13, deformation 13 | 12 |
| final-strong | 13 | 78 | 0.0 | 29.455 | 526934016 | tissue 13, interface 13, impulse 13, moment 13, markers 13, deformation 13 | 12 |
| final-adapted | 65 | 26 | 0.0 | 52.575 | 520298496 | impulse 13, moment 13 | 12 |
| final-joint | 65 | 26 | 0.0 | 39.352 | 520142848 | impulse 13, moment 13 | 12 |

The repeated results files are byte-identical within each panel. Slowest verification took 40.424 s, leaving 14.84× timeout coverage. All four oracle runs pass the host gate, parameter and phase ranges, all 12 raw midpoint checks, grid containment, positivity and replay determinant limits, inactive pair zeros and simultaneous contact checks. These are vetoes with no percentage margin. The numerical margins span 18.818% to 22.128%. Per-specimen values and limits are retained in each results JSON.

## Wrong controls

The starter and standalone predictor leave the graded host untouched. The latter builds and runs a separate predictor before verification. The static alternative uses prescribed twists without feedback and violates the observer. The final four controls use the independent full coupling implementation in a-controls/blind-core. All pass raw midpoint and build checks.

* cauchy and strong are byte-identical copies of the B Cauchy and Huber estimators in b-controls/blind3. They retain the default phase and are also evaluated for physical parameter recovery.
* adapted uses pairwise visible marker differences, a median initialization, iterative robust phase regression and applies exposure to the physical predictions and sensitivities. It alternates with the coupled Cauchy fit for up to 15 iterations.
* joint is the strong competent baseline for this repair. It fits all ten parameters and all 48–56 clock variables simultaneously by bounded damped Gauss–Newton with full vector Cauchy weights, exact edge-based integer alignment, weighted drift and registration elimination and up to 15 iterations. Both faulty and clean phases are legal values. On the pre-repair timing pilot it passed 91/91 (clock-results/final-joint.json). With competing phases it fails both sampled load families on 12 specimens. See a-controls/joint.cpp and final-joint.json. This comparison isolates a numerical failure after successful physical integration, independent of any changes to the output schema.
