# Role A engineering report

## Scope and source integration

The task is mechanistic cardiovascular identification under measurement corruption. The complete scalar residual can execute offline even though the original fitting scripts cannot run unchanged. The source and citation map is in PROVENANCE.md. No patient data, model weights, external licensed solver or GPU is required.

The build consumes 143 retained, nonblank lines directly from dXdTDAE.m. The emitter produces the actual C++ residual and observable operator used in both the clean replay and candidate engine. The four geometric constraints couple left and right cap volume to septal force equilibrium. Three contractile states affect wall stress and ventricular pressure. Pressure-dependent valve flows couple the ventricles through the atria, venous return and arterial load. The eight compartment rates sum to zero. The same 11 recovered modifiers affect a second beat after simultaneous changes to rate and two vascular resistances.

The solver supplies the singular mass time step and the fitting module inside that pipeline. A frozen state and a nominal vector are the only starter behavior. For each fit the worker requires a compiled-model call, then obtains 192 frames from the submitted step. The verifier separately rebuilds the locked equations and reference step, validates the submitted trajectory at the fitted parameters, checks state signs and conserved blood volume, and scores the trusted replay against hidden truth. The fit worker gets observations only. Its read access excludes the tests, reference and solution. Docker retains the root default for Harbor.

An independent scalar-expression check (audit_model.py and results/translation.log) compared all 15 interval residuals and 16 outputs on 2,304 frames spanning all profiles. Maximum absolute residual was 1.994e−9 or less and observable disagreement was below 1.49e−11. Both the starter and solution passed the single interface smoke.

## Identification and calibration

The reference uses an implicit right-end solve with pivoted Newton corrections. It fits bounded natural-log factors and three instrument offsets and slopes, using local perturbations of the full dynamics. The update eliminates within-channel calibration coefficients and shared gate motion with block linear algebra. It compares possible paired zero-shift intervals while accounting for two influential impulse samples per row, drops missing gates, and repeats robust relinearization. The fit uses only public case fields.

An early jump-based control tracked the pilot closely. The final acquisition separates clock groups from pairs sharing sensor zero faults and includes shared motion, missing gates and two impulses per row. The 28-case calibration batches left too little margin in the worst stress regime. Increasing to 40 cases per regime reduced sampling variation. The development seed is 312904, auxiliary calibration seed 791063159 and independent validation seed 624885304. The solver was fixed before independent validation. After the first validation we tightened the per-regime pressure ceiling from 0.427 to 0.421 and fixed cleanup of failed workers. Both suites were rerun twice against final grading. No cases were removed. These are engineering targets on synthetic phantoms, with no clinical validation implied.

## Dual limits

Headroom is 100 × (limit − error) / limit. Each worst value is the maximum of 12 individual regime means on that axis. Exact metrics and unrounded results are in the logs.

| Lock | Axis | Limit | Development | Headroom | Independent | Headroom |
|---|---|---:|---:|---:|---:|---:|
| mean | log parameters | 0.055 | 0.0446496 | 18.82% | 0.0455739 | 17.14% |
| mean | pressure | 0.347 | 0.2793980 | 19.48% | 0.2817100 | 18.82% |
| mean | volume | 1.29 | 1.0656151 | 17.39% | 1.0574875 | 18.02% |
| mean | flow | 1.678 | 1.3260109 | 20.98% | 1.3811798 | 17.69% |
| mean | stress | 1.81 | 1.4535449 | 19.69% | 1.4723595 | 18.65% |
| worst | log parameters | 0.066 | 0.0535104 | 18.92% | 0.0532559 | 19.31% |
| worst | pressure | 0.421 | 0.3460835 | 17.79% | 0.3213492 | 23.67% |
| worst | volume | 1.6 | 1.2722026 | 20.49% | 1.2193521 | 23.79% |
| worst | flow | 2.095 | 1.6143294 | 22.94% | 1.7153679 | 18.12% |
| worst | stress | 2.206 | 1.6888115 | 23.44% | 1.7449979 | 20.90% |

All 480 fits in each run used the model, met bounds, finiteness and positivity, and passed all 192-frame replay and mass checks. Binary requirements have zero allowed failures. The replay tolerance is 2e−4 in native units, the mass tolerance 1e−5 mL. These are numerical invariants and are excluded from performance margin calibration.

| Suite | Run | Reward | Seconds | Timeout factor | Peak MiB | Max mass drift (mL) | Max replay difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 1 | 1.0 | 57.11 | 10.51× | 120.98 | 1.1368683772161603e-12 | 0.0 |
| Development | 2 | 1.0 | 37.78 | 15.88× | 120.83 | 1.1368683772161603e-12 | 0.0 |
| Independent | 1 | 1.0 | 57.74 | 10.39× | 120.54 | 9.094947017729282e-13 | 0.0 |
| Independent | 2 | 1.0 | 40.19 | 14.93× | 120.52 | 9.094947017729282e-13 | 0.0 |

The SHA-256 over every returned log parameter, state and observable was identical across the two runs within each suite.

* Development `125e8d26455348a8b83e64b9a5dcd72a1be980ab5447fdd61f77b99b3221401e`
* Independent `f8d63bc9b33eb3b0197a183e32570ea63b113dd6413b553a1a5dcdc6e253f7a9`

## Negative controls

The standalone control estimates from signed flow and pressure summaries without the engine. The static control uses the full accurate step with a single nominal sensitivity matrix, bounded robust ridge updates and nominal clocks. The strong control uses the same accurate step, full nonlinear perturbations, clock registration, all calibration modes, joint motion elimination, bounded robust reweighting, spike rejection and repeated paired shift detection by opposite signed edge contrasts with gap interpolation. It passes replay and physical checks. It loses accuracy when missing frames and impulsive errors disrupt those contrasts.

| Control | Reward | Pooled log | Pressure | Volume | Flow | Stress | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| nop | 0.0 | — | — | — | — | — | no model call in fit |
| standalone_bypass | 0.0 | — | — | — | — | — | no model call in fit |
| decoupled_or_static | 0.0 | 0.1084259 | 0.9485117 | 3.6530619 | 4.1579230 | 5.1288765 | all five pooled limits and regime limits |
| strong_competent_baseline | 0.0 | 0.0725954 | 0.5256226 | 1.8023366 | 2.3426670 | 2.6766990 | all five pooled limits and regime limits |

The strong control missed two or more individual ceilings in 12 of 12 regimes. Below are its mean errors and number of failed axes.

| Regime | Log | Pressure | Volume | Flow | Stress | Misses |
|---|---:|---:|---:|---:|---:|---:|
| 0 mixed reference load | 0.07837126 | 0.49156353 | 1.94527446 | 2.18862623 | 2.68023188 | 5 |
| 1 weak LV activation | 0.06820483 | 0.43852876 | 1.70888382 | 2.04258558 | 2.38214287 | 4 |
| 2 weak RV activation | 0.08080981 | 0.54990201 | 1.86026549 | 2.54633591 | 2.79224070 | 5 |
| 3 stiff LV and restricted filling | 0.07208786 | 0.60313086 | 1.97187079 | 2.26020279 | 3.22213035 | 5 |
| 4 pulmonary vascular load | 0.07068926 | 0.58729928 | 1.71856297 | 2.10247609 | 2.70335861 | 5 |
| 5 dual AV regurgitation | 0.06127606 | 0.45832284 | 1.51188291 | 2.31748074 | 2.41212717 | 3 |
| 6 pericardial loading | 0.06956812 | 0.48672254 | 1.68738885 | 2.09769220 | 2.05141943 | 4 |
| 7 semilunar reflux | 0.07043744 | 0.52627910 | 1.71848485 | 2.51130601 | 3.08592133 | 5 |
| 8 rapid rhythm | 0.07421488 | 0.56570907 | 1.92598561 | 2.61110224 | 2.90101451 | 5 |
| 9 aortic and mitral obstruction | 0.09072115 | 0.64307341 | 2.50091562 | 2.82335445 | 3.23041036 | 5 |
| 10 bilateral stiffness | 0.06665023 | 0.53871063 | 1.55540008 | 2.57234348 | 2.33022341 | 4 |
| 11 combined low activation and reflux | 0.06811421 | 0.41822969 | 1.52312357 | 2.03849837 | 2.32916740 | 2 |

## Reproduction

From the benchmark root build the environment with the exact development tag, then use the private verify.sh driver. It uses disposable network-disabled ARM64 containers with two CPUs and a 3 GiB memory limit, mounts the solution and verifier separately and changes only the suite seed for independent runs. The logs record verifier elapsed time and container cgroup memory. The 600 s Harbor timeout exceeds four times the slowest oracle verification. The results establish separation from the tested controls. A blind agent trial remains for Role B.

```bash
id=bme-178-npjdigitalme-identification-of-dig
docker build -t bmebench-a-$id:dev tasks/$id/environment
authoring/$id/verify.sh dev-final1 dev-final2 fresh-final1 fresh-final2 nop-final standalone_bypass-final decoupled_or_static-final strong_competent_baseline-final
docker rmi -f bmebench-a-$id:dev
```
