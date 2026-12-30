# Role A repair, Round 3

## Reproduction and design

The pre-repair Docker replay of B's harmonic submission passed 25/25 with pooled material error 0.0889781305 mm. See r3/harmonic.json. Its four files under a-controls/harmonic-r3 match b-controls/round2/harmonic byte for byte. B's 278/278 auxiliary result is from the previous verifier. This repair targets the inference problem that allowed both passes.

The new phantom interleaves camera motion, range calibration, tissue rate and load history. Three exposed acquisitions identify patient compliance and a phase origin. Three covered acquisitions require extrapolation. The visible portions of six response fields coincide with the wave quadratures up to scale. Their bed extensions are different. A current-frame fit can therefore predict visible depth well while moving hidden material incorrectly. The true phase advances with pressure, load, motion and nonlinear bed response. The patient-specific modes and their extra response in the bed are supplied to every solver.

Each exposure has a clean-hit rank and dilation check. It includes quadratures during probing and checks their dependence on active modes after retraction. The first three drives have a lower singular value bound. These are local observability conditions, with no claim of global pose uniqueness. Independent truth histories, measured lower bounds on the initial rigid error, geometric barriers, swept signed volumes and ordered hidden surface scoring prevent an easy view from compensating for a failed patient. Each of ten regimes has two patients. They stress roll, spikes and decoys, sensor drift, shutter motion, relaxation, tool coverage, alternating pressure, depth dropout, traction reversal and combined perturbations.

The reference uses the upstream depth lift, confidence normalization and weighted proper rotation. The estimator fits both exposures with robust surface and projected descriptor Jacobians. It estimates constrained quadratures from exposed tissue and accumulates a circular phase estimate in a common time frame. During coverage it transports the phase and fits the remaining active displacements. A causal compliance estimate supplies hidden commands. The fixed adapter and grader replay the original Euler and gated deformation operators. The solver sees no future observations or hidden labels. PROVENANCE.md records the source mapping and the distinction between the paper and the phantom.

## Strong controls

The transported control extends B's complete coupled fit. It rotates the fitted complex coefficients by the published phase advance, initializes the next estimate there and centers the quadratic prior there. It uses the estimated tissue rate and the estimated bed commands. The quadratures remain free linear variables. The original baseline and this extension share the same sensor, descriptor, load, pose and history logic. Neither reads hidden data.

At a visible response of 0.30 mm per coefficient the original failed and the extension still passed. At 0.095 the extension also passed. At 0.065 only two regimes missed both material and bed limits. The released response is 0.05, with larger independent motion in the exposed bed. This increases the consequence of confusing phase with displacement. The final material, bed and lift ceilings are close to Round 2. The initial ceiling now reflects the measured rigid deformation range. The increment ceiling accounts for the change from independent phases to transported motion. All six axes were calibrated on development data before drawing the final independent seed.

The image builds from the authorized ARM64 base and runs as root. The worker runs as UID 65534. The tests are streamed separately into disposable offline containers. To reproduce from the task authoring directory run `bash r3/check.sh`, then remove the development image after reviewing the receipts. Seeds are 385021 and 578778971 plus the patient index. Only the seed differs between suites. See r3/freeze.sha256 for the task snapshot and r3/check.log for the run record.

The extraction script reproduced the deployed operator bytes. The independent vectorized rasterizer from the previous verifier agreed exactly on all 240 midpoint depth arrays, hit triangle indices and barycentric arrays, and every edge set. See r3/geometry.py and r3/geometry.log. Both suites also test 480 exposure rank conditions in total. The release audit compares the private replay adapter and operators against their public counterparts and verifies every source file against the anonymity deny list. There are no archives or external assets.

## Final offline runs

| Run | Reward | Passed / 31 | Wall s | Cgroup peak bytes | Working bytes sampled |
|---|---:|---:|---:|---:|---:|
| dev | 1.0 | 31 | 31.358 | 923418624 | 908668928 |
| repeat | 1.0 | 31 | 48.151 | 915435520 | 900366336 |
| unseen | 1.0 | 31 | 31.324 | 926703616 | 906989568 |
| unseen2 | 1.0 | 31 | 51.465 | 916725760 | 906608640 |
| nop | 0.0 | 0 | 3.969 | 731148288 | 729903104 |
| standalone_bypass | 0.0 | 0 | 1.378 | 342368256 | 0 |
| decoupled_or_static | 0.0 | 0 | 11.425 | 835465216 | 831381504 |
| harmonic-r3 | 0.0 | 0 | 47.025 | 940990464 | 925032448 |
| strong_competent_baseline | 0.0 | 3 | 46.592 | 935223296 | 920883200 |
| fresh-exact | 0.0 | 0 | 61.283 | 945729536 | 926601216 |
| fresh-strong | 0.0 | 2 | 66.242 | 942735360 | 920715264 |

Every case requires all six limits. A worker or source failure leaves pending cases failed. Nop stops at the first unimplemented method. The standalone estimator replaces the fixed adapter. The static estimator uses robust pose matching and zero deformation. The last two controls are the exact harmonic solver and the transported ridge solver. The fresh controls use the same independent seed as the fresh oracle.

## Accuracy and discrimination

Each entry is the pooled mean or maximum of the respective means. Margins equal 100 × (1 − error / ceiling) from unrounded numbers. Strain is in percent and all other errors are in mm.

| Scope | Axis | Limit | Dev | Margin | Fresh | Margin | Exact | Transport |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pool | initial | 0.68 | 0.5451566 | 19.83% | 0.5498748 | 19.14% | 0.5450753 | 0.5451566 |
| Pool | material | 0.11 | 0.0886019 | 19.45% | 0.0885949 | 19.46% | 0.6912378 | 0.1262936 |
| Pool | bed | 0.085 | 0.0686156 | 19.28% | 0.0684904 | 19.42% | 0.5424955 | 0.0987549 |
| Pool | lift | 0.0825 | 0.0662092 | 19.75% | 0.0662005 | 19.76% | 0.1022874 | 0.0674418 |
| Pool | strain | 0.325 | 0.2610601 | 19.67% | 0.2613864 | 19.57% | 1.0603777 | 0.2968682 |
| Pool | increment | 0.138 | 0.1099261 | 20.34% | 0.1104760 | 19.94% | 0.4194305 | 0.1204311 |
| Regime | initial | 0.74 | 0.5750454 | 22.29% | 0.5838325 | 21.10% | 0.5749506 | 0.5750026 |
| Regime | material | 0.112 | 0.0892741 | 20.29% | 0.0895253 | 20.07% | 0.7454833 | 0.1444030 |
| Regime | bed | 0.0865 | 0.0693949 | 19.77% | 0.0696935 | 19.43% | 0.5891177 | 0.1131073 |
| Regime | lift | 0.0835 | 0.0664610 | 20.41% | 0.0666445 | 20.19% | 0.1115583 | 0.0682831 |
| Regime | strain | 0.333 | 0.2657036 | 20.21% | 0.2670926 | 19.79% | 1.1611207 | 0.3180694 |
| Regime | increment | 0.142 | 0.1126568 | 20.66% | 0.1120998 | 21.06% | 0.4808373 | 0.1271334 |
| Patient | initial | 0.769 | 0.5856924 | 23.84% | 0.6151415 | 20.01% | 0.5854816 | 0.5856112 |
| Patient | material | 0.114 | 0.0896005 | 21.40% | 0.0906270 | 20.50% | 0.8021669 | 0.1533226 |
| Patient | bed | 0.088 | 0.0700895 | 20.35% | 0.0718703 | 18.33% | 0.6401212 | 0.1183272 |
| Patient | lift | 0.085 | 0.0664836 | 21.78% | 0.0669812 | 21.20% | 0.1229044 | 0.0692580 |
| Patient | strain | 0.34 | 0.2722768 | 19.92% | 0.2758179 | 18.88% | 1.2901566 | 0.3322477 |
| Patient | increment | 0.145 | 0.1129057 | 22.13% | 0.1148266 | 20.81% | 0.5347105 | 0.1280200 |

Number of failed axes in each regime mean, excluding any extra individual patient misses.

| Regime | Exact | Transport | Exact fresh | Transport fresh |
|---|---:|---:|---:|---:|
| roll | 5 | 2 | 5 | 2 |
| spikes | 5 | 2 | 5 | 2 |
| bias | 5 | 2 | 5 | 2 |
| shutter | 5 | 1 | 5 | 2 |
| relaxation | 5 | 2 | 5 | 2 |
| occlusion | 5 | 2 | 5 | 2 |
| pressure | 5 | 2 | 5 | 2 |
| dropout | 5 | 2 | 5 | 2 |
| reversal | 5 | 2 | 5 | 2 |
| combined | 5 | 2 | 5 | 2 |

Both repeats reproduced every frame score exactly. The minimum margin was 18.329% and the maximum was 23.837%. All 120 epoch barriers and interface checks held per run. The 600 s outer and 480 s worker limits give at least 11.66× and 9.33× the slowest full wall duration. No GPU was allocated. Peak bytes include container overhead. The sampled measure sums anonymous, shared and kernel memory. The fixed-source rejection happens before sampling.

The full-precision receipts are in r3. The audit recomputes all 186 comparisons per complete run from the frame vectors. The report covers direct Docker runs. Independent blind verification is pending.
