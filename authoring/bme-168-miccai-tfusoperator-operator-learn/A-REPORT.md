# Round 2 Role A verification

## Scope

A single field-reconstruction task now couples the array to a thermal controller and to a moving, phase-wrapped optical bridge. The 48 frozen operator outputs still set every sector envelope. Calibration and the three-dimensional coherent sum share the same physical coordinates and frequencies. Only readings and commanded drives enter the worker. No direct temperature, trim, piston or deformation labels enter the stream.

A block heats the gel in proportion to local squared pressure, absorption and effective dwell. Three conservative substeps exchange energy across the heterogeneous grid before cooling. Eight local temperature averages set the next block’s nonlinear delay and transmission trim, including the first monitor slot. Fast pad motion and creep now progress at different rates during a partial scan. The lagging hydrophone observes the transition under slips, drift and impulses. Eight interferometric paths observe the endpoint through a changing sensitivity matrix with a shared unknown displacement and wrapped phases.

The four regimes pair difficulties previously separated across six groups. They cover tilted incidence, shadow plus late motion, persistent creep plus detector lag and slow cooling, and split delay clusters plus aperture dropout. Each regime has 76 independent sessions. Each suite commits 2,736 responses covering 32,832 three-dimensional fields. Scoring commits each response before requesting the next packet. Two complete sessions are repeated in reverse order in a new process. All 30 limits are inclusive. Commission and Tracking score unwrapped complex log response. Peak uses the worst volume within each block, replacing the former pointwise 12% check. Field and Half-max retain the full volume and support measures. Thermal scores deposited energy and the accumulated temperature map after every block. Each pooled ceiling is stricter than the mean of the corresponding four regime ceilings.

## Grounding and physical checks

The official checkout is at a51acc7c6f0e2626703f02bf4137d1ce3daa30f2. PROVENANCE.md maps the paper and source. All five operator modules, the institutional MIT notice, bank loader and 93,980 float32 parameters match the archive byte for byte. The independent reference executes the dual encoder, CT stem, conditioned latent transformer and decoder using only verified immutable modules and prefixes. The servo, phantom heat exchange, pressure synthesis and optical fixture are synthetic engineering extensions. This benchmark has no patient validation or clinical dose interpretation.

The off-image check in r2/bench_checks.py compared a scalar interior-face loop, the vectorized grader and the solution on one additional phantom per regime. Across 36 blocks the largest temperature difference was 1.78e-15 K. The energy balance was checked before and after cooling. Even using the true fields, retaining just the two latest drive blocks produced mean 400 kHz trim errors of 0.0449, 0.1000, 0.0735 and 0.1007 over the subsequent transitions in those examples. See r2/bench_checks.log.

## Archive reproduction and interventions

The first reconstruction from shell writes passed the archive but its metrics differed. The raw rollout revealed three additional edits. The final recovery script replays command items 9, 12, 14, 20 and 23 against the archived starter and applies all three edits from zero-based rollout lines 129, 162 and 231. Digests are in r2/recovery.log. The unchanged installer copies the resulting four files from a-controls/r1_winner/models. The final archive check compares every regime and pooled metric, peak diagnostic and check count against the original Harbor receipt.

The oracle fits commissioning phasors and circular bursts, then propagates the joint load and creep covariance. It compares shock hypotheses after acoustic refinement. It conditions the result on the correlated phase differences, integrating over plausible integer lifts and updating the full covariance. The temperature recurrence runs on the committed coherent field. No seed or regime label enters the solution.

The acoustic baseline retains the complete heat recurrence, two mechanical time courses, covariance, discrete shock comparison and detector registration. The local phase variant also uses the optical data, resolving each difference separately against a shared reference. The decoupled variant retains joint optical and acoustic inference but assumes fixed electronic trim. The standalone control uses a CT-integral attenuation model with the supplied free field. The nop leaves all starter methods untouched.

## Docker and reproducibility

All manual containers used the requested ARM64 tag, automatic removal, network disabled, 2 CPUs, 3072 MiB with no swap expansion and no GPU. The setup and grader ran outside the public image. Each candidate ran under uid and gid 65534 without supplementary groups. The public commissioning-only check passed on dummy inputs. An import-time library lookup in the base runtime intermittently spawned ldconfig. The runner resolves the installed libdl soname directly during the PyTorch import and restores the standard resolver immediately. The single-process check remains active from launch.

The development root was 86233174. Pilot work included 2797786309 and 99846712. The first 400-session freeze passed on development and on 50254351167464 but two thermal margins reached 27.64% and 27.82% on that holdout. Under concurrent CPU load verification took up to 142.659 s, giving less than 4× against the inner deadline. Those runs became calibration data. I stopped the superseded matrix before all repeats and controls were collected. Its two complete oracle receipts are in r2/first-freeze.

The second design used 64 sessions per regime with the same physics and number of epochs. It scores both each block’s deposited energy and each cooled temperature prefix. This keeps an isolated deposition error visible when diffusion smooths the accumulated map. The compact calibration runs in r2/compact, compactB and compactC used 86233174, 2797786309 and 50254351167464. They measured all six axes before the updated limits were fixed. The archive, phantoms and solution use no result-based selection or session retries.

The second freeze passed 59/59 on both roots. At 262471800258561, oblique Commission had 25.43% headroom and shadow Thermal had 14.81%. This freeze is recorded under r2/second-freeze. That root was promoted to calibration. With identical physics, session counts, metrics and oracle, r2/locks.py re-centered the ceilings on all four compact calibration suites. The comparison in r2/third-freeze/locks.log uses the same data for all six losses.

The next holdout at 141116323263927 still earned 1.0, but some Memory margins fell to 7.76% and several Shadow margins exceeded 24%. See r2/third-freeze. This prompted a change to the sensing design. I widened the optical pitch from 0.155–0.190 to 0.200–0.235 path units and increased the sample size from 64 to 76 sessions per regime. This reduces sensitivity to phase errors in the persistent regime. Neither the oracle nor the scoring formulas changed. Runs wide through wideE remeasure the design on all five roots (86233174, 2797786309, 50254351167464, 262471800258561 and 141116323263927 respectively). The table in r2/fourth-freeze/locks.log shows the five calibration suites. The superseded limits remain in their respective freeze directories. Each of the superseded freezes earned full reward on both development and holdout. The extra authoring checks on headroom motivated these revisions.

At 52802230618368, the fourth freeze passed all 59 checks and one margin was outside the authoring interval. Dropout Half-max had 14.40% headroom. This run joined the calibration set and the same range-aware ceiling rule was applied to the six suites, with unchanged physics, metrics and estimator. That table is in r2/fifth-freeze/locks.log. The six suites cover 180 values with margins from 15.03% to 23.97%. Each local limit starts at the multi-suite mean divided by 0.801, each pooled limit at its mean divided by 0.814. r2/locks.py bounds these choices with the calibration range and a stricter pooled cap. These receipts characterize sampled phantoms and do not guarantee the same headroom on arbitrary seeds.

On 126747466583614 the fifth freeze again gave 1.0. Its Memory Thermal margin was 12.76%. I included this root as a seventh calibration sample. The observed extrema on that one axis prevent a single ceiling from keeping every historical margin in 15–24%. The rule prioritizes a 15% minimum when that happens. With the new limits, 209 of the 210 historical calibration margins are in 15–24%. One Memory Thermal margin was 25.96% (root 50254351167464). See r2/locks.log. All failures of the authoring margin checks are disclosed here to distinguish calibration from the separately drawn final validation. No control results from superseded suites count toward handoff.

The final task and control suite are recorded in r2/validation-manifest.json and r2/control-manifest.txt. The fresh root 251393375931155 was drawn after the final task snapshot. For validation only the private MASTER_SEED changes in the container. The oracle receives no identifier. The installed solution and all control workspaces are fresh for each run. The evidence in r2/ comprises one JSON result and one timing and reward log per label. See r2/trial.sh and r2/run_matrix.sh. Full numeric precision is used by the checks.

| Run | Reward | Checks passed | Sessions | Wall s | Worker MiB | Cgroup MiB |
|---|---:|---:|---:|---:|---:|---:|
| archived | 1.0 | 72/72 | 432 | 346.112 | 564.6 | 676.7 |
| dev1 | 1.0 | 59/59 | 304 | 77.226 | 583.8 | 676.1 |
| dev2 | 1.0 | 59/59 | 304 | 47.780 | 559.5 | 676.3 |
| fresh1 | 1.0 | 59/59 | 304 | 71.842 | 574.5 | 675.2 |
| fresh2 | 1.0 | 59/59 | 304 | 58.821 | 567.1 | 672.1 |
| r1_winner | 0.0 | 29/59 | 64 | 46.396 | 567.7 | 673.6 |
| strong_competent_baseline | 0.0 | 34/59 | 304 | 62.172 | 569.5 | 675.6 |
| decoupled_or_static | 0.0 | 29/59 | 64 | 24.013 | 553.2 | 656.0 |
| local_unwrap | 0.0 | 34/59 | 304 | 67.697 | 559.5 | 676.0 |
| standalone_bypass | 0.0 | 18/59 | 1 | 5.909 | 530.6 | 612.8 |
| nop | 0.0 | 18/59 | 0 | 4.773 | 516.3 | 597.2 |

Slowest oracle wall time was 77.226 seconds including Python startup, the grader, primary worker and replay. This gives 6.99× against 540 seconds and 7.77× against the 600 second task budget. The monitor observed no child processes. Both roots reproduced their entire stream of D, A and pressure bytes as well as all losses on a second run.

| Seed | SHA-256 of primary responses, identical in both runs | Maximum relative peak error |
|---|---|---:|
| 86233174 | ea2404742386a56ed27619c02e1b13fc9c117a62192eff0ece6a01add452a904 | 0.06148 |
| 251393375931155 | 1738ad20d119c33c0b978f58333665d2a9cb23fb14e1d652d0f8641ed229cf16 | 0.06402 |

## All 30 locks

Percent margin is 100 × (1 − value / ceiling). Across the four runs all 30 per-suite margins were in [16.182%, 22.955%]. Each row below shows the development and unseen validation losses and both margins.

| Condition | Loss | Ceiling | Dev | Fresh | Dev % | Fresh % |
|---|---|---:|---:|---:|---:|---:|
| Oblique | commission | 0.007782 | 0.0065196 | 0.0061627 | 16.22 | 20.81 |
| Oblique | tracking | 0.018226 | 0.0143704 | 0.0149006 | 21.15 | 18.25 |
| Oblique | peak | 0.009918 | 0.0079907 | 0.0082125 | 19.43 | 17.20 |
| Oblique | field | 0.010825 | 0.0084921 | 0.0088515 | 21.55 | 18.23 |
| Oblique | half_max | 0.011991 | 0.0095508 | 0.0097115 | 20.35 | 19.01 |
| Oblique | thermal | 0.005765 | 0.0047814 | 0.0046063 | 17.06 | 20.10 |
| Shadow | commission | 0.008778 | 0.0072549 | 0.0069531 | 17.35 | 20.79 |
| Shadow | tracking | 0.017520 | 0.0142993 | 0.0144214 | 18.38 | 17.69 |
| Shadow | peak | 0.008921 | 0.0070657 | 0.0073078 | 20.80 | 18.08 |
| Shadow | field | 0.010041 | 0.0081345 | 0.0082510 | 18.99 | 17.83 |
| Shadow | half_max | 0.010986 | 0.0089408 | 0.0088556 | 18.62 | 19.39 |
| Shadow | thermal | 0.005446 | 0.0042771 | 0.0045450 | 21.46 | 16.54 |
| Memory | commission | 0.007559 | 0.0061464 | 0.0061813 | 18.69 | 18.23 |
| Memory | tracking | 0.015396 | 0.0123986 | 0.0124710 | 19.47 | 19.00 |
| Memory | peak | 0.008079 | 0.0067716 | 0.0066041 | 16.18 | 18.26 |
| Memory | field | 0.009183 | 0.0073611 | 0.0074426 | 19.84 | 18.95 |
| Memory | half_max | 0.009957 | 0.0080394 | 0.0080822 | 19.26 | 18.83 |
| Memory | thermal | 0.005104 | 0.0039919 | 0.0041791 | 21.79 | 18.12 |
| Dropout | commission | 0.008058 | 0.0065103 | 0.0062083 | 19.21 | 22.95 |
| Dropout | tracking | 0.016275 | 0.0126291 | 0.0130653 | 22.40 | 19.72 |
| Dropout | peak | 0.009217 | 0.0071528 | 0.0073771 | 22.40 | 19.96 |
| Dropout | field | 0.009403 | 0.0072968 | 0.0076050 | 22.40 | 19.12 |
| Dropout | half_max | 0.009349 | 0.0072106 | 0.0075626 | 22.87 | 19.11 |
| Dropout | thermal | 0.005531 | 0.0043415 | 0.0043629 | 21.51 | 21.12 |
| Pooled | commission | 0.007916 | 0.0066078 | 0.0063764 | 16.53 | 19.45 |
| Pooled | tracking | 0.016601 | 0.0134244 | 0.0137146 | 19.14 | 17.39 |
| Pooled | peak | 0.008898 | 0.0072452 | 0.0073754 | 18.57 | 17.11 |
| Pooled | field | 0.009715 | 0.0078211 | 0.0080375 | 19.49 | 17.27 |
| Pooled | half_max | 0.010412 | 0.0084354 | 0.0085530 | 18.98 | 17.85 |
| Pooled | thermal | 0.005362 | 0.0043480 | 0.0044233 | 18.91 | 17.51 |

## Control failure evidence

The recovered winner passed 72/72 archived cases with all 42 original full-precision losses and the peak diagnostic reproduced. The same four file digests were used for Round 2. The four numerical controls passed workspace, geometry, carrier, synthesis, bounds, replay, clean exit and resource checks. For catastrophic tracking errors the verifier may terminate at 64 total sessions if **every** regime has already spent its entire tracking budget. The resulting lower bound divides each partial sum by 76, as if every unobserved session had zero error. The table distinguishes the observed prefix mean from this lower bound.

| Estimator | Regime | Sessions observed | Commission mean | Tracking mean | Tracking lower bound | Limit |
|---|---|---:|---:|---:|---:|---:|
| r1_winner | Oblique | 17 | 0.006476 | 0.299640 | 0.067025 | 0.018226 |
| r1_winner | Shadow | 19 | 0.007271 | 0.286912 | 0.071728 | 0.017520 |
| r1_winner | Memory | 8 | 0.006366 | 0.380584 | 0.040062 | 0.015396 |
| r1_winner | Dropout | 20 | 0.006394 | 0.307022 | 0.080795 | 0.016275 |
| strong_competent_baseline | Oblique | 76 | 0.006520 | 0.034774 | 0.034774 | 0.018226 |
| strong_competent_baseline | Shadow | 76 | 0.007255 | 0.032121 | 0.032121 | 0.017520 |
| strong_competent_baseline | Memory | 76 | 0.006146 | 0.027110 | 0.027110 | 0.015396 |
| strong_competent_baseline | Dropout | 76 | 0.006510 | 0.029940 | 0.029940 | 0.016275 |
| decoupled_or_static | Oblique | 17 | 0.006614 | 0.380245 | 0.085055 | 0.018226 |
| decoupled_or_static | Shadow | 19 | 0.007459 | 0.388619 | 0.097155 | 0.017520 |
| decoupled_or_static | Memory | 8 | 0.006365 | 0.450635 | 0.047435 | 0.015396 |
| decoupled_or_static | Dropout | 20 | 0.006584 | 0.386737 | 0.101773 | 0.016275 |
| local_unwrap | Oblique | 76 | 0.006520 | 0.023893 | 0.023893 | 0.018226 |
| local_unwrap | Shadow | 76 | 0.007255 | 0.024888 | 0.024888 | 0.017520 |
| local_unwrap | Memory | 76 | 0.006146 | 0.021970 | 0.021970 | 0.015396 |
| local_unwrap | Dropout | 76 | 0.006510 | 0.018814 | 0.018814 | 0.016275 |

| Full estimator | Commission | Tracking | Peak | Field | Half-max | Thermal |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 0.0066078 | 0.0134244 | 0.0072452 | 0.0078211 | 0.0084354 | 0.0043480 |
| strong_competent_baseline | 0.0066078 | 0.0309863 | 0.0154730 | 0.0173825 | 0.0188706 | 0.0084011 |
| local_unwrap | 0.0066078 | 0.0223912 | 0.0117437 | 0.0129045 | 0.0140497 | 0.0067150 |

The analytic shortcut failed the carrier check on the first phantom (max_complex_err=4.008e-01 > 3e-6). The untouched workspace raised NotImplementedError at frames. Neither contributes numerical accuracy scores.

## Handoff

The requested image tag was removed after validation. See r2/cleanup.log. The public digest list in PUBLIC-HANDOFF.md contains only the 15 agent-facing artifacts. r2/audit.py checks the source identity, marker prefixes, immutable digests, table values and the task-wide anonymity scan including the binary bank. r2/check_results.py checks the receipts and frozen task against the manifest. B and C reports on disk refer to Round 1. Round 2 is ready for independent Role B review.

