# Role A repair and verification

## Root cause and intervention

The original frozen blind control passed 13/13 in an independent Docker reproduction (reproduced.json). Its 32 markers and 0.00015 mm/ms noise were outside the repaired acquisition envelope. The old blind files remain in frozen-b. The official task tests now use the preserved development acquisitions and the blind verifier with family labels reflecting the six calibration mass pairs. The second suite uses independent seeds and the Role B forward implementation. Neither the six scoring rules, their twelve limits, the engine nor the reference estimator changed. The old blind cases are unsuitable for the new protocol and will still pass the old control.

The contract fixes absolute noise, duration and marker design, independent gaps, delay, drift, registration, pickup, load ranking, outlier frequency and signal gain. It also specifies clock edges, no padding, stencil and geometry ties. The one-point smoke remains the only public sample. PUBLIC-HANDOFF.md records the audit. No frontier model trial was run.

## System and checks

See PROVENANCE.md for the read-only source mapping and upstream corrections. The fixed host executes quadratic 3-D scatter and gather, arc and polyline distance queries, affine transfer, advection and finite strain updates. The editable stress law carries separate fading memory per particle. The contact operator couples shared nodes to both finite-inertia instruments. The independent observer checks impulse balance and the final relative-velocity law during every rollout. The reference reduces the coupled solve to twelve rigid degrees of freedom and fits ten parameters with full forward differences, two clock searches, nuisance regression and vector reweighting. The midpoint replay checks the forward path separately. The prescribed-twist control omits reaction feedback. The bypass builds and runs a separate predictor while leaving the collected host untouched. Both fail at the nominal check, as does the starter.

The original strong control uses the full physics with scalar Huber residuals. strong_b is a byte-identical copy of the blind stress, contact and identification sources, including the profiled componentwise Huber fit with both clock searches and damped bounded Gauss–Newton. Each uses only the supplied calibration record. The two implementations are tested separately.

## Acquisition qualification

Sensor sigma alone cannot bound inverse conditioning. An unstratified new-seed pilot exceeded tissue and deformation limits (repair/pilot/pilot.log). A subsequent pilot exposed incorrect lag indexing in the private uncertainty calculation. The corrected code uses the regime index modulo twelve before choosing delays. All twelve pilot calibration IDs from that selection were excluded from the final candidate set. No pilot result counts toward acceptance.

The stress suite is an independently seeded, deliberately stratified engineering stress test. It is not an IID estimate of success on arbitrary phantom draws. Before either graded solver ran on these cases, repair/qualify.py propagated sensor errors locally using known truth, correct clocks, independent forward differences, vector-weighted drift and registration removal and four local updates. This private design model shares the oracle’s vector reliability assumption. It does not run identify or read oracle or control scores. Alternate replay rigs vary mass, inertia, excitation, span angle and marker placement. A binary feasibility problem selects one acquisition per design stratum with propagated mean and maximum errors near 80% of the published limits. See repair/design.log and repair/stress.sha256. No case adjustment followed the final freeze. This procedure controls physical observability as well as sensor severity. A blind regeneration should independently qualify the acquisition design before freezing, without any graded solver feedback. Other distributions can have different margins.

## Docker evidence

ARM64 CPU image sha256:91f7a7f9f43f4e1227231c8b3bfb40429955cbcc520873969c5b14a0da10a490 arm64. Offline build and fresh removed containers with two CPUs and 2800 MiB memory limit. Zero GPU use. Elapsed verification includes static compilation. Peak memory is cgroup memory.peak. Rows include twelve specimens and the pooled check. IDs in the last column fail at least two individual limits. Missing quantitative results imply a failed nominal check.

| Suite | Implementation | Reward | Passed / 13 | Failed specimens | Seconds | Peak MiB | Multiple violations |
|---|---|---:|---:|---:|---:|---:|---|
| dev | nop | 0.0 | 0 | 12 | 4.759 | 115.60 | — |
| dev | standalone_bypass | 0.0 | 0 | 12 | 4.219 | 492.25 | — |
| dev | decoupled_or_static | 0.0 | 0 | 12 | 10.017 | 425.25 | — |
| dev | strong_competent_baseline | 0.0 | 3 | 9 | 34.587 | 499.12 | 0, 4, 6, 7, 9, 11 |
| dev | strong_b | 0.0 | 3 | 9 | 42.126 | 573.66 | 0, 4, 6, 7, 9, 11 |
| dev | oracle1 | 1.0 | 13 | 0 | 29.445 | 499.25 | — |
| dev | oracle2 | 1.0 | 13 | 0 | 29.539 | 499.11 | — |
| stress | nop | 0.0 | 0 | 12 | 1.835 | 116.30 | — |
| stress | standalone_bypass | 0.0 | 0 | 12 | 2.085 | 492.28 | — |
| stress | decoupled_or_static | 0.0 | 0 | 12 | 4.509 | 425.41 | — |
| stress | strong_competent_baseline | 0.0 | 2 | 10 | 22.162 | 499.10 | 2, 3, 4, 5, 6, 7, 10, 11 |
| stress | strong_b | 0.0 | 2 | 10 | 22.889 | 573.39 | 2, 3, 4, 5, 6, 7, 9, 10, 11 |
| stress | oracle1 | 1.0 | 13 | 0 | 17.975 | 499.21 | — |
| stress | oracle2 | 1.0 | 13 | 0 | 19.141 | 499.27 | — |

The 600 s timeout is 20.31 times the slowest reference run. All case outputs recorded by the grader agree exactly between the two runs of each suite. The affine regression and byte-identical development fixture regeneration passed again in repair/fixture-check.log. The original and repaired blind verification reports are separate.

## Quantitative gates

Margins are 100 × (1 − error / ceiling). Maximum refers to the worst of twelve individually constrained errors. Strong columns show errors in the same units.

| Suite | Gate | Axis | Ceiling | Oracle | Margin | Original strong | Blind strong |
|---|---|---|---:|---:|---:|---:|---:|
| dev | Mean | tissue | 0.01405 | 0.01152382652 | 17.9799% | 0.0272882399 | 0.02797627677 |
| dev | Mean | interface | 0.00205 | 0.00168543494 | 17.7837% | 0.004886674621 | 0.005026234634 |
| dev | Mean | linear | 0.000955 | 0.0007838852254 | 17.9178% | 0.002073556954 | 0.002118201671 |
| dev | Mean | moment | 0.00121 | 0.0009930806443 | 17.9272% | 0.002505956212 | 0.002557762059 |
| dev | Mean | marker | 0.00271 | 0.002224965719 | 17.8979% | 0.004152957825 | 0.004230485314 |
| dev | Mean | deformation | 0.0072 | 0.005907828865 | 17.9468% | 0.01232478098 | 0.01262391052 |
| dev | Maximum | tissue | 0.0256 | 0.02149259805 | 16.0445% | 0.03859646546 | 0.03985835937 |
| dev | Maximum | interface | 0.00575 | 0.004751347157 | 17.3679% | 0.01786847042 | 0.01878343233 |
| dev | Maximum | linear | 0.0027 | 0.002241825172 | 16.9694% | 0.003524726096 | 0.003664702588 |
| dev | Maximum | moment | 0.00378 | 0.003142152207 | 16.8743% | 0.004975523294 | 0.004431761998 |
| dev | Maximum | marker | 0.00685 | 0.005688118385 | 16.9618% | 0.007692817586 | 0.006836623253 |
| dev | Maximum | deformation | 0.01375 | 0.01154233674 | 16.0557% | 0.02127137831 | 0.02217106883 |
| stress | Mean | tissue | 0.01405 | 0.01102429496 | 21.5353% | 0.0391677482 | 0.03576581393 |
| stress | Mean | interface | 0.00205 | 0.001654424661 | 19.2964% | 0.006427538697 | 0.005356750157 |
| stress | Mean | linear | 0.000955 | 0.0007591323654 | 20.5097% | 0.002510605571 | 0.002208203838 |
| stress | Mean | moment | 0.00121 | 0.0009478123616 | 21.6684% | 0.00297250082 | 0.002606194619 |
| stress | Mean | marker | 0.00271 | 0.002157102201 | 20.4021% | 0.005932192914 | 0.00524694354 |
| stress | Mean | deformation | 0.0072 | 0.00565521659 | 21.4553% | 0.0184773671 | 0.01778944809 |
| stress | Maximum | tissue | 0.0256 | 0.01951423034 | 23.7725% | 0.09181037129 | 0.08447148719 |
| stress | Maximum | interface | 0.00575 | 0.004715140743 | 17.9976% | 0.01487392728 | 0.01227164145 |
| stress | Maximum | linear | 0.0027 | 0.002187673611 | 18.9751% | 0.005647939979 | 0.005892567286 |
| stress | Maximum | moment | 0.00378 | 0.00297132256 | 21.3936% | 0.009204524089 | 0.00957921004 |
| stress | Maximum | marker | 0.00685 | 0.005226274415 | 23.7040% | 0.01169947842 | 0.01001362132 |
| stress | Maximum | deformation | 0.01375 | 0.01081642217 | 21.3351% | 0.04545226813 | 0.04509430652 |

## Discrete and safety gates

All require zero violations. The oracle produced ten finite in-box values for each specimen. Contact residual, inactive impulse, finite output, stream shape and grid checks passed throughout. Determinant bounds are [0.65,1.45] in replay. A zero nominal tolerance ratio means exact component agreement at driver precision.

| Suite | Nominal passes | Maximum ratio | Safe transfers | Min J | Max J | Pooled passes |
|---|---:|---:|---:|---:|---:|---:|
| dev | 12/12 | 0.0 | 12/12 | 0.902989924 | 1.095104098 | 6/6 |
| stress | 12/12 | 0.0 | 12/12 | 0.9141594172 | 1.089864612 | 6/6 |

## Reproduction

From the authoring folder run `bash gate.sh` and `SUITE=stress bash gate.sh`, then `python3 repair/report.py`. Logs and all case scores are under repair/{dev,stress}-results. Run `bash verify-fixtures.sh` while the assigned image exists. Remove the assigned dev image after verification. The old blind hashes resolve by substituting frozen-b for the original task tests folder.

For full regeneration, `bash repair/export.sh` converts preserved dev records. For stress, from repair run the following with the assigned image present. The private independent forward binary is b-controls/refbench. Its SHA-256 is c6b112427a8434a698f88f2753797eba9a2e7b3eb4366d7071a232177a45a63f. The numbered alternate rigs use the calibration ID plus 1200 times the rig number. Compare against the saved manifests before replacing evidence.

```bash
bash pool.sh generate.py 0 192
bash runqual.sh 0 120 clean1.log
bash runqual.sh 120 192 clean2.log
bash rigs.sh
bash extend.sh
bash freeze.sh 192
```

For independent generation use new deterministic seeds, all twelve acquisition strata, and the public sensor model. Keep one specimen per duration and scale combination. Rotate contrasts across regions, vary axial resistance and support overlap, and include both light and heavy tools with independently varied transfer drives. Preserve six distinct mass pairs twice each. Check the physical range, delay and coverage invariants using repair/audit_fixtures.py for this design. Freeze before testing controls or oracle. No guarantee is made for arbitrary random draws or a different physical design.
