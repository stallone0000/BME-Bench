# Round 2 engineering and verification report

## Evidence and scope

This is one inverse reconstruction task. A submission extends the supplied LabModel and has to reconstruct each arriving block and replay the resulting patient trajectories. The source map and calibration record remain in PROVENANCE.md. I checked upstream HEAD at `5fd73f9e77d07f27446b024185c40c5dbefe093a`, the conditional transformer and masked-mean rate decoder in `model/model.py`, and the prediction and append loop in `model/edit.py`. Both `environment/model.py` and `panel.npz` are byte identical to the archived Round 1 files. The new instrument and data are synthetic. The benchmark tests simulator reconstruction and does not validate a clinical instrument or treatment.

I read the complete prior B report before editing. Copies of the Round 1 reports, active Role A scripts, controls and receipts are in `round1/`. The archived task and original trial remain intact. The restored winning source is in `a-controls/r1_winner/`. From the benchmark root, `restore.py` there rebuilds both files from the archived starter and the source heredocs in ten Harbor commands. It uses launch order because long test commands completed out of order. An intermediate size check matches the trial's 36,343-byte helper. The private installer checks both final SHA-256 digests before verbatim installation.

## Why the previous estimator fails

The former solver composed a fixed affine map from visits to each lane and then exchanged the outputs. It marginalized correlated Gaussian edits and searched shared bank totals before sampling balanced calibration states. That map loses patient identity when an unobserved two-way valve routes pooled samples to the opposite chamber. Even conditional on a valve path, the new wall inventory changes the gain on subsequent rows as a function of earlier concentrations. Swapping outlet labels cannot restore the inventory in the other chamber.

Every pair now has 12 latent valve settings, 36 four-coordinate calibration bridges, and mobile and bound material in eight separate channels per lane. Fields through mix follow patients. Instrument settings and readings follow physical ports. Uptake saturates with concentration and available surface capacity. Elution returns bound material to solution. Each row conserves the paired amount after chamber replacement and before the electronics. The two surface regimes alternate across releases. Concentration-dependent bridge loadings, overlapping reference banks and earlier calibration coordinates affect the likelihood of each route. The fifth score measures the committed bridge coordinates themselves, including the weak ones. Cancellation among assay offsets cannot erase a state error.

The verifier starts a separate worker and generates each four-visit block only after copying the preceding decisions out of the worker. At every release it preserves just the last four estimated visits and 48 calibration coordinates per patient. After 12 visits it requests both the committed course and the course with selected edits withheld. Each course propagates changes through the six-draw window, including the five indirectly affected channels. A pristine reference model independently replays each call. The worker checks frozen weights, hook identity and row count, input integrity, mode, dtype, shapes, finite bounds and RSS. Probes include an intervening study and two opposite edits. Process separation prevents accidental lookahead. As with the original task, the submission must respect the prohibition on tampering and reading verifier internals.

## Statistical design

The six regimes cover a retention pulse, reversed context with deeper lagged pools, sparse histories, clustered and long-gap visits with alternating withholding, a channel crossover with varying analytical precision, and strong outlet exchange. Each regime contains two independent studies of 144 patients. There are 36 irreversible releases, 20,736 future visits per branch and 103,680 original assay readings. Each of the five scores uses RMS across both studies in a regime, with no temporal difference across studies. Each regime must meet its own ceilings. The pooled RMS of the six regime scores also must meet a stricter ceiling on every axis. Classification uses only observable exchange and retention. The contract specifies every formula and threshold. The public smoke uses one placeholder pair.

The initial pilot exposed a weak separation between Gaussian and discrete routing in some regimes. I reduced historical spread and increased the strong trim response to test identity recovery when the paired signatures are less distinct. A subsequent single-study version scored 1.0 on a new draw, seed 2164078906208510137, but showed 8.25% indirect margin under retention. That version and its raw measurements are retained under `runs/pilots/`. I doubled the independent sample per regime, widened the joint search and recalibrated the pooled and class-specific limits. The final fresh seed was drawn after hashing the final task and building the image. There was no filtering of patients, regimes or validation runs. The second seed checks new draws within the same declared simulator.

## Reference implementation

Autograd computes within-window derivatives of the supplied model. The solver propagates those through generated visits, pooling, both ports, both physical compartments and outlet exchange. It caches the common physical prefix between consecutive valve paths. Earlier estimates initialize the conditional Gaussian prediction of the next block. The solver ranks all 16 local valve paths by their Gaussian marginal likelihood, carrying forward uncertainty about older measurements and trims. It then scores the ten leading paths with a discrete search over the balanced quartets. The comparison includes the residual constant and log determinant for each route.

For a selected route it fits the full released prefix, integrating the correlated edit field using both covariance factors. It eliminates the null direction of each balanced quartet, factors the information matrix and tracks configurations by partial distances. It uses up to 64 paths in the route comparison and 80 in the full fit. Two discrete updates and three continuous updates account for the state-dependent slopes. The verifier alone determines the irrevocable blocks. This is an approximate inference method with finite search and a fixed past valve path. The experiment measures its performance on the two suites.

## Oracle measurements

A parenthesized margin is 100 × (1 − score / ceiling). Assertions use unrounded values. Each table shows all 35 continuous inequalities. Verification time covers the full test shell including import, generation, worker startup, checking and shutdown. The cgroup peak includes both Python processes. Output hashes cover every returned array in call order, including probes and estimates superseded in later prefixes.

### dev seed 2185927 

| Regime | Increment | Direct | Indirect | Contrast | Bridge |
|---|---:|---:|---:|---:|---:|
| washout | 0.0237584 (20.54%) | 0.0160710 (21.60%) | 0.0013375 (20.39%) | 0.0074594 (21.06%) | 0.2689953 (16.72%) |
| reverse_pulse | 0.0231193 (18.31%) | 0.0159750 (17.44%) | 0.0012119 (20.79%) | 0.0074167 (17.13%) | 0.2557113 (19.84%) |
| sparse_baseline | 0.0226427 (19.99%) | 0.0153998 (20.41%) | 0.0012758 (16.61%) | 0.0071795 (19.78%) | 0.2586836 (18.91%) |
| clustered_visits | 0.0223285 (21.10%) | 0.0151878 (21.51%) | 0.0011704 (23.50%) | 0.0071531 (20.08%) | 0.2622658 (17.79%) |
| late_crossover | 0.0223014 (21.20%) | 0.0153503 (20.67%) | 0.0012284 (19.71%) | 0.0070025 (21.76%) | 0.2504956 (21.47%) |
| high_exchange | 0.0243828 (20.58%) | 0.0170450 (19.98%) | 0.0013928 (19.96%) | 0.0077445 (19.75%) | 0.2527085 (20.78%) |
| pooled | 0.0231016 (17.79%) | 0.0158507 (17.44%) | 0.0012717 (15.78%) | 0.0073300 (17.18%) | 0.2582173 (16.97%) |

SHA-256 of the complete output stream on both runs is `2d825e294402059f9ff0b881854162b23fd5eb3a1f9271240eee1b268e4e6f74`.

### fresh seed 2648605615111773597 

| Regime | Increment | Direct | Indirect | Contrast | Bridge |
|---|---:|---:|---:|---:|---:|
| washout | 0.0234419 (21.60%) | 0.0159027 (22.43%) | 0.0013146 (21.75%) | 0.0072422 (23.36%) | 0.2675621 (17.16%) |
| reverse_pulse | 0.0232637 (17.80%) | 0.0163971 (15.26%) | 0.0012626 (17.48%) | 0.0074543 (16.71%) | 0.2541342 (20.33%) |
| sparse_baseline | 0.0226327 (20.03%) | 0.0153841 (20.50%) | 0.0012389 (19.02%) | 0.0069703 (22.12%) | 0.2553123 (19.96%) |
| clustered_visits | 0.0220623 (22.04%) | 0.0150370 (22.29%) | 0.0011737 (23.29%) | 0.0072398 (19.11%) | 0.2514724 (21.17%) |
| late_crossover | 0.0224782 (20.57%) | 0.0152974 (20.94%) | 0.0012435 (18.73%) | 0.0070465 (21.27%) | 0.2536604 (20.48%) |
| high_exchange | 0.0240230 (21.75%) | 0.0167545 (21.34%) | 0.0014181 (18.50%) | 0.0077001 (20.21%) | 0.2510651 (21.30%) |
| pooled | 0.0229931 (18.17%) | 0.0158075 (17.67%) | 0.0012775 (15.40%) | 0.0072797 (17.74%) | 0.2555953 (17.82%) |

SHA-256 of the complete output stream on both runs is `ee4c5c1546b253b515a60c0cee2e0403f35a834d40a243d078f52dbf6114b07d`.

Across 70 margins the full range is 15.261% to 23.504%. Pooled and tightest regime margins range from 15.261% to 18.306%.

| Oracle | Passed | Wall s | Budget / wall | Worker MiB | Cgroup MiB |
|---|---:|---:|---:|---:|---:|
| oracle-dev-final | 45/45 | 63.326 | 9.47× | 831.1 | 998.7 |
| oracle-dev-repeat | 45/45 | 52.598 | 11.41× | 834.8 | 1007.6 |
| oracle-fresh-final | 45/45 | 54.171 | 11.08× | 834.1 | 1005.9 |
| oracle-fresh-repeat | 45/45 | 55.319 | 10.85× | 836.6 | 1002.9 |

## Control results

The unchanged restored solver earned 1.0 on all 17 archived checks in 337.62 s. All five controls below used the frozen Round 2 dev suite.

| Candidate | Passed | Reward | Regimes missed | Pooled misses | Wall s |
|---|---:|---:|---:|---:|---:|
| `r1_winner` | 5/10 | 0.0 | 1/1 | — | 123.045 |
| `strong_competent_baseline` | 17/45 | 0.0 | 6/6 | 4/5 | 50.880 |
| `decoupled_or_static` | 5/10 | 0.0 | 1/1 | — | 9.464 |
| `standalone_bypass` | 2/3 | 0.0 | — | — | 3.885 |
| `nop` | 2/3 | 0.0 | — | — | 3.570 |

| Candidate and scope | increment | direct | indirect | contrast | bridge |
|---|---:|---:|---:|---:|---:|
| r1_winner washout | 0.1903979 | 0.1507576 | 0.0151943 | 0.0671502 | 0.8644674 |
| washout limits | 0.02990 | 0.02050 | 0.00168 | 0.00945 | 0.32300 |
| strong_competent_baseline washout | 0.0356153 | 0.0260708 | 0.0024839 | 0.0124397 | 0.2950722 |
| strong_competent_baseline pooled | 0.0359549 | 0.0290385 | 0.0029139 | 0.0131478 | 0.2912312 |
| pooled limits | 0.02810 | 0.01920 | 0.00151 | 0.00885 | 0.31100 |
| decoupled_or_static washout | 0.1372299 | 0.1175065 | 0.0131239 | 0.0509346 | 0.5310990 |

## Interpretation

* The restored winner passed exact source integrity, the repeated probe and explicit edits. Its maximum error against independent neural replay was below 9 × 10⁻¹⁶. It exceeded every statistical limit in the first regime after six committed releases. The published five-times rule ended evaluation at that point. The static estimator also reached this numerical stop. It uses the new surface and electronic models with a conventional straight-through inlet.
* The strong baseline conditions on earlier records, accounts for nonlinear surface memory and evaluates all 16 inlet patterns using Gaussian marginal likelihood with the exact covariance of the new balanced quartets. It retains the oracle's full discrete bridge search, neural Jacobian and iterative refinement after route choice. It meets the bridge ceiling in every regime. Selecting routes before the joint discrete comparison loses enough information to miss increment, direct, indirect and contrast limits in all six regimes and overall.
* The standalone control runs the full inverse but simulates on another frozen model instance. The hook on the required instance recorded zero of eight required rows on the probe. The untouched starter raised NotImplementedError. Neither control ran out of memory or time.

## Additional checks and reproduction

The private operator test on independent seeds 51091 and 51092 covered 36 releases. It checked unchanged prefixes, both trajectories, paired conservation, bridge balance, and the Jacobian against centered directional differences. It also compared cached and uncached states through all 16 candidate routes at each horizon on a six-patient subset and compared the discrete solver to enumeration of all 36 two-bridge configurations. Maximum residuals were 8.89 × 10⁻¹⁶ for conservation, 4.30 × 10⁻¹⁰ for the directional derivative, 3.34 × 10⁻¹⁶ for the bridge mean and 1.43 × 10⁻¹⁴ for the likelihood energy. The installed oracle passed the minimal public smoke.

Build the task's `environment` directory with tag `bmebench-a-bme-185-iclr-controllable-sequence-editing:r2`. In this authoring directory run `./check.sh oracle dev final`, `./check.sh oracle fresh final` and both variants with `repeat` as the last argument. Substitute any listed control in `./check.sh oracle dev final`. Run `./check.sh validate dev smoke` for the operator checks and public smoke, and `./replay_archive.sh` for the archived comparison. The scripts use automatic container removal, two CPUs, all four two-thread settings, no networking, a 3 GiB cgroup and exit traps. Remove the tagged image when finished. The archived comparison copies the original public files and mounts the original verifier. It uses the same winner installer.

The private `runs/` directory contains the manifest, build log, raw Docker receipts, output hashes and summary. `python3 summary.py` checks the measurements and compares the limit table to the verifier. The `freeze.sh` authoring helper draws a new seed and is unnecessary for replay. `audit.py` runs from the benchmark root and regenerates PUBLIC-HANDOFF.md. The public file manifest covers all seven agent-visible files. The anonymity scan included the entire task directory and the checkpoint entries.

These are Role A Docker measurements. Role B's independent evaluation is pending. The measurements establish discrimination against the named implementations on these simulated workloads.

After all controls and replays finished I removed the tagged image and the two untagged pilot builds. The final check found no matching containers. See `runs/cleanup.log`.
