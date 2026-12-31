# Role A engineering report

## Scope and fit

The pinned repository implements image-based semi-supervised organ regression. It lacks phantom data and code for generating the original simulations. The full training experiment also assumes pretrained image features and many epochs. The regression mechanism is explicitly model-agnostic in III.B. A compact CPU implementation of that mechanism ran offline inside the authorized ARM64 base. The benchmark evaluates a calibrated inverse imaging problem for six organs, with no clinical use implied. The source map and attribution are in PROVENANCE.md and UPSTREAM-LICENSE.

## What runs

Each of 12 sites generates two independent cohorts, each with 176 subjects and 400 acquisitions. The 48 labeled and 48 paired subjects train the model. The 80 distinct query subjects contribute two independent repeats. This gives 9,600 scans and 23,040 scored organ predictions. Test images come from ellipsoidal tissue chord lengths with coronal overlap. The blood input decays at a patient-dependent rate. Each compartment integrates transfer from that input with biological and radioactive loss. The diagnostic scan samples at 2 h. The therapy target integrates the corresponding transfer and washout through 480 h, scales by decays and local energy per decay, and applies a small lognormal residual. This is reduced, synthetic, local-deposition dosimetry. The benchmark does not claim clinical fidelity, exact energy transport, or reproduction of the study cohort.

The reference estimates organ activity by profiling seven regional amplitudes over detector-frame translations and two distinct abdominal displacements, one for kidneys and another for the remaining upper abdominal organs. It uses Gaussian response templates, batched correlation windows and Gram matrices, followed by variance-aware robust fitting to suppress unsegmented foci. Its registration score approximates cropping at the margins by shifting blurred templates. Log organ concentration and nonlinear background terms describe uptake and clearance. Coefficients and site effects are learned from images and labeled or paired data. There are no hidden seed lookups.

The trusted grader runs the adapted upstream training loop after a separate process returns descriptors. The retained operations include the stacked weak-view model pass, subject-specific gating, detached mean target, supervised and weak/strong L1 errors, accepted-label normalization, backpropagation and optimizer step. Changes from upstream include a three-view budget, a regularized initial log-dose fit, six batched heads, a site correction, and a fixed 100 full-batch updates. Reshaping retains subject identity across view-major storage. Only the target computation is detached. The original source puts the strong prediction error inside the no-gradient region. The loader keeps quantitative scale in place of display normalization. The model code separates an editable encoding from the trusted scalar heads. Both editable modules must change. The two protocol streams are essential as tested by the additional training ablation.

Site variation combines anisotropic resolution, count density, respiratory excursion, spill-in, overlapping anatomy, site-dependent nonlinear recovery and shifts in binding and renal clearance. Site indices 0 through 11 follow SITES in tests/phantom.py. Each parameter tuple is fixed before generating any subjects. Public checks cover shape and finiteness on one artificial two-row batch. The contract specifies origin, orientation, shift sign, padding, detector truncation, units, times, pairing, repeat checks, tie order, quartile size and every score. There is no causal history. Independent numerical quadrature checked both kinetic calculations. Matching checks validated all paired views and distinct organ masks within each main batch. Exact-prediction and unequal-repeat fixtures checked score arithmetic. See numeric_check.py and numeric.log.

## Protocol

The harness in run builds on the image tagged bmebench-a-bme-286-physicsinmed-semi-supervised-learn:dev. The build context is the task environment. All manual containers have automatic removal, no network, two CPUs, four numerical thread settings at two, and a 3 GiB cgroup with swap disabled. GPU count is zero. All work runs in the main container. The public hash ledger is PUBLIC-HANDOFF.md. The locked build includes the final contract and scoring limits. Executable sources are checked against tests/source.sha256.

An initial version assumed one common respiratory displacement. The fixed rigid control failed, but a second control with local motion refinement passed (prior/deformable.log). This exposed the simplifying effect of rigid motion within the abdomen. The final design adds differential renal motion and requires reliable separation of neighboring organs. The prior controls were rerun. Single-cohort pilot results (second-calibration.log and stress-probe.log) showed that repeatability was sensitive to the sampling of focal contamination. Each site now averages two independent cohorts, with distinct fits and separate quartiles. The development seeds are 286731 and 912607. The independent pair was 861209 and 1487085. On its first use the oracle and all five pooled limits were already fixed. The initial worst-site checks had 24.81% and 25.52% headroom on this pair. Those safeguards were initially tightened from 1.32 and 1.46 to 1.28 and 1.40. The subsequent quartile check below finalized the individual limits. The verifier now keeps imports resident between cohorts in an isolated extractor process. Both suites were rerun twice with final settings. The stress pair is independent of the solver and pooled calibration. Its observed margins informed the final site guard tightening. Seed changes regenerate anatomy, physiological parameters, contamination, motion, acquisition noise, splits by generated subject order and the pairing permutation. Criteria are applied without rounding. Memory is the container high-water mark in bytes, cumulative for a multi-run container. Time is diagnostic only. Component maximum denotes the largest individual site loss divided by its own individual site cap. Joint site risk is the largest root mean square of each site's five normalized losses. Percentage headroom is 100 times one minus observed divided by cap. Schema, file checks, finite positive dose within the physical envelope and batch invariance are pass/fail gates.

## Final calibration

| Error or gate | Cap | Development | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Bulk | 7.4000 | 5.926866 | 19.91% | 5.866960 | 20.72% |
| Small | 20.7000 | 16.609270 | 19.76% | 16.787567 | 18.90% |
| Tails | 9.0000 | 7.127379 | 20.81% | 7.399718 | 17.78% |
| Repeat | 13.6000 | 10.895480 | 19.89% | 10.344704 | 23.94% |
| Balance | 10.5000 | 8.430724 | 19.71% | 8.247472 | 21.45% |
| Maximum site RMS | 1.2800 | 1.057293 | 17.40% | 0.992545 | 22.46% |
| Maximum component ratio | 1.0000 | 0.798453 | 20.15% | 0.766946 | 23.31% |

A further blind pair used the first seven hexadecimal digits of SHA-256 of the task ID, interpreted as an integer, plus the same cohort offset. This gave 31628136 and 32254012 after the pooled limits, joint ceiling and solver were fixed. The initial blind run passed with a narrow 3.31% margin on a single-site quartile loss. Its smaller sample size made the uniform site multiplier sensitive to sampling. Final per-site caps use 1.60 times the pooled limit for that loss and 1.37 for the other four. The blind result informed this last guard change. The solver, phantom generator, five pooled limits and joint site RMS ceiling were unchanged. All three suites were then rerun twice.

| Error or gate | Blind | Margin |
|---|---:|---:|
| Bulk | 5.904056 | 20.22% |
| Small | 17.300248 | 16.42% |
| Tails | 7.499530 | 16.67% |
| Repeat | 10.502479 | 22.78% |
| Balance | 8.321633 | 20.75% |
| Maximum site RMS | 1.076656 | 15.89% |
| Maximum component ratio | 0.847992 | 15.20% |

The final untouched holdout used the next seven hexadecimal digits of the same hash, giving 229982880 and 230608756. Both seeds were evaluated twice after the last adjustment. Neither the algorithm nor any limit was changed after these runs.

| Error or gate | Holdout | Margin |
|---|---:|---:|
| Bulk | 5.857799 | 20.84% |
| Small | 16.329102 | 21.12% |
| Tails | 7.401091 | 17.77% |
| Repeat | 10.178680 | 25.16% |
| Balance | 8.307945 | 20.88% |
| Maximum site RMS | 0.966761 | 24.47% |
| Maximum component ratio | 0.807242 | 19.28% |

The five pooled axes and both site gates on development and the two stress suites are within 15–24%. On the final untouched holdout four pooled axes meet that band. Repeatability has 25.16% headroom and the maximum site RMS has 24.47%, both within the 28% outer bound. These measurements were retained without further calibration.

| Run | Seconds | Timeout factor | Cgroup peak MiB | Failed sites | Reward |
|---|---:|---:|---:|---:|---:|
| dev 1 | 33.846 | 17.73× | 887.6 | 0 | 1 |
| dev 2 | 46.413 | 12.93× | 888.5 | 0 | 1 |
| fresh 1 | 31.924 | 18.79× | 894.7 | 0 | 1 |
| fresh 2 | 46.882 | 12.80× | 896.9 | 0 | 1 |
| blind 1 | 28.340 | 21.17× | 886.1 | 0 | 1 |
| blind 2 | 46.455 | 12.92× | 895.7 | 0 | 1 |
| holdout 1 | 42.669 | 14.06× | 883.8 | 0 | 1 |
| holdout 2 | 26.215 | 22.89× | 887.6 | 0 | 1 |

All eight passed module, shape, batch independence probe, finite dose and physical bound checks. All printed site vectors match across consecutive runs within each suite. Consult final-dev.log, final-fresh.log, blind.log and holdout.log for the individual rows.

## Controls

| Control | Bulk | Small | Tails | Repeat | Balance | Failed sites | Sites exceeding two or more individual caps | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | — | — | — | — | — | module gate | — | 0 |
| standalone_bypass | — | — | — | — | — | module gate | — | 0 |
| decoupled_or_static | 28.69806 | 45.34868 | 41.15551 | 17.37577 | 42.30758 | 12 | 12 | 0 |
| strong_competent_baseline | 12.57282 | 22.46016 | 14.11170 | 15.31902 | 23.66495 | 11 | 10 | 0 |
| rigid | 16.35927 | 31.36952 | 21.00123 | 16.25335 | 30.96995 | 12 | 12 | 0 |
| ablation | 19.60764 | 32.07069 | 12.80260 | 12.63633 | 32.31710 | 12 | 12 | 0 |

The four required wrong controls are counted in A-STATUS.json. Two supplementary checks are listed separately here.

* nop leaves the task as shipped. standalone_bypass adds an independent mask-based log-dose regression CLI and leaves both required integration points untouched. Neither reaches scoring.
* decoupled_or_static estimates uptake by summing over projected support, normalizes by organ volume and supplies log uptake and log volume to the same training loop.
* strong_competent_baseline starts from full translation search with profiled tissue concentrations. It refines all seven concentrations and two continuous axial motions jointly over seven variance-weighted, robust Gauss-Newton steps, interpolates the shifted PSFs, enforces motion bounds, and uses the same clearance-aware encoder and full semi-supervised training as the reference. A common respiratory offset cannot represent the new relative renal displacement. This is the same additional solver that passed before hardening.
* rigid is a separate classical comparator with all 25 whole-image translations, joint regional inversion and five iterations of robust variance reweighting. It also uses the same kinetic features and trainer.
* ablation is a private experiment replacing the trainer in memory with the supervised initialization alone while retaining oracle image recovery and encoding. Its score measures dependence on the adaptation mechanism. It is outside the four submitted control classes.

Per-site failure lists in the individual logs show component violations. The failed regime count also includes joint RMS violations. Reproduction uses the run script with a control name and dev, or oracle followed by dev dev or 861209 861209. Build the declared image first. The two supplemental score vectors were obtained before tightening the site guards. Their raw data in prior/two-cohort/rigid.log and prior/two-cohort/ablation.log were rescored under the final limits. All four mandatory controls were executed on the final image. These controls establish observed discrimination. No independent agent trial has been performed.
