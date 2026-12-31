# Role A hardening report · Round 2

**Ready for Role B.** The replayed winner went from 1.0 to 0.0 with all four regime output checks, interface checks and resource checks passing. All six private controls scored 0.0. The oracle passed all 37 checks in seven runs. The ten binding margins on development and on the worst observed validation errors span 15.16%–21.00%. The slowest oracle verification took 87.028 s, giving 6.89× headroom.


## System and scope

The task retains the simultaneous EEG to single-volume BOLD cascade. Each subject has a paired 48-trial run and two EEG-only runs. The split workers communicate through the prescribed regional array and trusted feature transform. The public model, fixed instrument and shape smoke are byte-identical to Round 1. The only editable regions are the same two method bodies. The CPU and wall-time allocation are unchanged. The sum of peak RSS of the two persistent workers and the parent is limited to 2016 MiB inside 4096 MiB. Inference is offline within a subject. The budget and split processes enforce the resource constraint.

The new recorder mode switches within a run, scaling the entire observed contrast and its noise together. Contact faults, coherent emissions, cap displacement and spectral shift coexist. Independently, a persistent state changes the expected signed activity of opposing regional networks and modulates the vascular response. Its weak early signature can be reversed by background and focal events. Network orientation, switch points, responsiveness and association between the pattern and vascular gain are latent. A high EEG amplitude can reflect scale, load, state or a genuine event. Calibration must resolve the ambiguity from noisy images in the first run. The target checks conservative signed redistribution before common scaling. There is no additional conservation output or claim of streaming causality.

The model is a synthetic stress experiment. Vigilance and recorder changes are benchmark extensions. See PROVENANCE.md for upstream revision ce9222c374a5a78f0818eb7c09e8c3799d4f11b7, mappings, simplifications and the unresolved redistribution caveat. The task makes no claim of clinical use or trained-network reproduction. In Docker, r2/check.sh ran the original convolution, temporal attention and four-direction traversal code with matched parameters and the compact CPU scan. Maximum absolute differences for both paths were zero. All three component contributions were nonzero. A separate check exercised 500 state sequences, reconstructed volumes and evaluated all five scores independently using explicit padded windows and NumPy percentiles in every regime. Agreement held to relative tolerance 1e−12. All ten limits matched the contract. See r2-runs/final_linkage.log.

## Experimental design

Four regimes cross remount and coherent interference versus contact and dropout stresses with variable load versus convergent drainage and contaminated calibration. Each has 27 subjects covering all six history lengths and nine subjects per sensitivity band. This increases coverage per regime over the initial six-group pilots while retaining 108 subjects and six sensor profiles. The earlier pilot probing a removed fifth group failed during development. The final probes use valid group indices. All pilot logs are separate from final grading.

The source lock penalizes attenuation and timing errors, relative tissue RMS measures global fidelity, local SSIM measures spatial contrast, relative L1 on the strongest decile penalizes missed activations, and quiet RMS penalizes leakage. The active score now normalizes by true absolute mass in the selected set to avoid giving a larger numerical scale to high-reactivity subjects. Over-smoothing, shrinkage and spreading activity to neighboring regions have different costs. Each metric has independent pooled and worst-regime limits. Every condition is conjunctive.

The reference estimates recorder scale populations from robust within-run scatter, then recovers sources under missing and corrupted sensors. It estimates network orientation and bout probabilities from contextual early responses, and compares both vascular polarities jointly with the refractory history, kernel and drainage fits. No generator access, state labels or subject identifiers enter the solution. An earlier memoryless-transition model gave weaker volume recovery. The final model handles uncertain durations and right-censored last bouts.

## Freeze and validation

The development base seed is 75239881. After exploratory runs the crossed design was checked on tuning seed 3304088770. An initial holdout at 3447978404 passed 37/37. Two nonbinding checks on the easier contact and variable-load group had 28.39% and 28.42% slack. That panel was retired to calibration. The only subsequent changes to the task lowered the regime Volume ceiling from 0.335 to 0.333 and Structure from 0.243 to 0.240. The model and data generator were unchanged. Both checks on the retired panel now have less than 28% slack.

The final task manifest in r2/locked.sha256 was written before any of the four new holdout seeds were drawn. The r2/validation copy differs only in the graded base seed, with interface probes unchanged. Final runs under r2-runs/final_* use the rebuilt image. Earlier runs are diagnostics. One early mount raced the build and had no test entrypoint, and the superseded winner run was stopped after the rebuild. Neither is counted. Each final run uses a clean container with two CPUs, 4 GiB, disabled networking, four numerical thread variables set to two on launch and single-thread verifier processes. The elapsed times come from the end-to-end Python verifier and exclude image build and the solution installer.

The first final holdout seed was 3123796235. The development panel and first final holdout each ran twice with identical regime and pooled errors. For each limit, the binding validation error is the largest observed across the four fresh panels. The pooled column uses the largest single-panel pooled mean. The regime check uses the largest of 16 regime means. These are the errors that determine whether all four panels pass. Three validation seeds ran once apiece. Headroom is 100 × (1 − error / limit) computed on the pooled mean and the largest regime mean per axis. For each named regime and metric, the margins on development and the hardest panel for that check range from 15.16% to 27.06%.

| Run | Checks | Seconds | Runtime factor | Peak sum MiB |
|---|---:|---:|---:|---:|
| dev1 | 37/37 | 67.834 | 8.85× | 1557.36 |
| dev2 | 37/37 | 63.117 | 9.51× | 1558.32 |
| fresh1 | 37/37 | 65.211 | 9.20× | 1556.96 |
| fresh2 | 37/37 | 70.210 | 8.55× | 1558.22 |
| b1 | 37/37 | 61.296 | 9.79× | 1558.46 |
| c1 | 37/37 | 83.469 | 7.19× | 1557.66 |
| d1 | 37/37 | 87.028 | 6.89× | 1557.22 |

| Metric | Scope | Limit | Dev | Margin | Fresh maximum | Margin |
|---|---|---:|---:|---:|---:|---:|
| source | Pooled | 0.214 | 0.171441 | 19.89% | 0.172958 | 19.18% |
| volume | Pooled | 0.314 | 0.259061 | 17.50% | 0.255614 | 18.59% |
| structure | Pooled | 0.234 | 0.189025 | 19.22% | 0.190780 | 18.47% |
| active | Pooled | 0.215 | 0.173668 | 19.22% | 0.173901 | 19.12% |
| quiet | Pooled | 0.0386 | 0.030828 | 20.14% | 0.032351 | 16.19% |
| source | Worst | 0.219 | 0.174978 | 20.10% | 0.176101 | 19.59% |
| volume | Worst | 0.333 | 0.282526 | 15.16% | 0.263059 | 21.00% |
| structure | Worst | 0.24 | 0.196961 | 17.93% | 0.192842 | 19.65% |
| active | Worst | 0.225 | 0.186897 | 16.93% | 0.182817 | 18.75% |
| quiet | Worst | 0.04 | 0.032285 | 19.29% | 0.032891 | 17.77% |

| Panel | Regime | Source | Volume | Structure | Active | Quiet |
|---|---|---:|---:|---:|---:|---:|
| Dev | remount_variable_load | 0.166870 | 0.251651 | 0.184475 | 0.171573 | 0.030819 |
| Dev | contact_variable_load | 0.174262 | 0.251724 | 0.187850 | 0.170723 | 0.032285 |
| Dev | remount_convergent | 0.169653 | 0.250342 | 0.186815 | 0.165478 | 0.029177 |
| Dev | contact_convergent | 0.174978 | 0.282526 | 0.196961 | 0.186897 | 0.031030 |
| Fresh maximum | remount_variable_load | 0.169791 | 0.263059 | 0.188101 | 0.182817 | 0.031596 |
| Fresh maximum | contact_variable_load | 0.176101 | 0.257954 | 0.191140 | 0.178768 | 0.032891 |
| Fresh maximum | remount_convergent | 0.174368 | 0.261856 | 0.192842 | 0.178298 | 0.032251 |
| Fresh maximum | contact_convergent | 0.175548 | 0.246229 | 0.191039 | 0.166395 | 0.032668 |
| Fresh mean | remount_variable_load | 0.165775 | 0.248551 | 0.184195 | 0.173803 | 0.030996 |
| Fresh mean | contact_variable_load | 0.174392 | 0.250608 | 0.187250 | 0.173632 | 0.031748 |
| Fresh mean | remount_convergent | 0.173539 | 0.250874 | 0.187376 | 0.168060 | 0.030466 |
| Fresh mean | contact_convergent | 0.173019 | 0.243782 | 0.185939 | 0.164298 | 0.031231 |

For comparison, the pooled mean across 432 validation subjects is 0.171681, 0.248454, 0.186190, 0.169948, 0.031110. The mean rows show the same average by regime.

### Variation across held-out seeds

Every seed is graded separately under the unchanged verifier. The binding summary above uses maxima across the four independent panels. The supplementary means weight panels equally. The table below shows every seed separately, including nonbinding margins. All raw scores are in the named run directories.

| Seed | Run | Pooled margins (%) | Worst-regime margins (%) | Range across all regime checks (%) |
|---|---|---|---|---|
| 3123796235 | fresh1 | 20.55, 23.60, 21.90, 24.62, 21.45 | 19.66, 26.06, 22.09, 26.13, 22.07 | 19.66–31.42 |
| 3654773800 | b1 | 19.91, 21.26, 21.04, 20.14, 19.76 | 20.49, 23.46, 22.62, 20.55, 20.19 | 20.19–27.57 |
| 3820248177 | c1 | 19.46, 20.04, 20.31, 19.12, 20.21 | 19.59, 21.36, 19.82, 20.76, 20.91 | 19.59–27.22 |
| 1346655561 | d1 | 19.18, 18.59, 18.47, 19.94, 16.19 | 19.84, 21.00, 19.65, 18.75, 17.77 | 17.77–28.17 |

Column order within each list is Source, Volume, Structure, Active and Quiet. The first holdout after the final freeze showed extra slack on Volume and Active. Three additional seeds were drawn together and all retained to measure that variability. No thresholds, oracle or workload were changed. On seed 3123796235 considered alone, the pooled Active margin and worst-regime Volume and Active margins exceed 24%. Four individual checks across the four seeds exceed 28% (peak 31.42%). None of those sets the largest validation error for its limit.

## Control design

* **r1_winner** replays the archived winner without an adapter. The trial stored tool calls but no final working tree. The ten model edits in the successful g2DZsr5 rollout were replayed on the archived starter. See a-controls/r1_winner/README.md, replay.py and model.py. The archived verifier returned 1.0 with 49/49 checks in 345.746 s. Every one of the 30 regime values and five pooled errors matched the original Harbor record exactly. Compare r2/harbor-original.json with r2-runs/archive/results.json.
* **strong_competent_baseline** uses the full scale-aware reference encoder. It estimates the opposing network orientation, computes soft heteroscedastic trial-level state probabilities and fits both vascular polarities, history, response kernels and directed drainage with robust paired residuals. It treats trials as exchangeable. Its source score matches the reference, isolating the cost of neglecting persistence.
* **fixed_recorder** retains the duration-aware reference decoder and robust cap, spectral and interference inference, but uses a single nominal recording scale.
* **decoupled_or_static** uses the reference encoder followed by independent robust regional kernel fits with calibration outlier weighting.
* **standalone_bypass** implements a direct scalp inverse and dual ridge volume regression at the outer entry point. It passes the public smoke and violates the required cascade boundary.
* **nop** leaves the starter unchanged.

The previous Role B report was read in full before edits. The existing split verifier, workload and metric code were adapted for Role A testing. Prior B and C verdicts cover Round 1 only. The public handoff covers the seven public files only. The plain-text and identity audit and Harbor manifest validation are recorded in r2/audit.log.

The first final winner replay on the shared host hit the outer 600 s watchdog, exited 124 and produced no grade. It is excluded. A clean repeat under r2/diagnostic.sh allowed 1200 s for that control only, with identical model, image, test files, seed, CPU quota and thread limits. The repeat also finished within the 600 s budget. All oracle runs and other final controls used the 600 s watchdog. The task remains at 600 s.

| Control | Checks passed | Seconds | Failed regimes | Pooled source | Volume | Structure | Active | Quiet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 17/37 | 372.972 | 4 | 0.358240 | 0.619525 | 0.347246 | 0.518620 | 0.033298 |
| strong_competent_baseline | 22/37 | 67.760 | 4 | 0.171441 | 0.403868 | 0.261519 | 0.305211 | 0.031458 |
| fixed_recorder | 17/37 | 67.306 | 4 | 0.377059 | 0.465526 | 0.272260 | 0.379221 | 0.030407 |
| decoupled_or_static | 17/37 | 79.525 | 4 | 0.171441 | 0.850109 | 0.475291 | 0.582290 | 0.089731 |
| standalone_bypass | 5/13 | 9.822 | probe failure | — | — | — | — | — |
| nop | 6/13 | 11.858 | probe failure | — | — | — | — | — |

| Control | Regime | Failed numerical limits |
|---|---|---|
| r1_winner | remount_variable_load | source, volume, structure, active |
| r1_winner | contact_variable_load | source, volume, structure, active |
| r1_winner | remount_convergent | source, volume, structure, active |
| r1_winner | contact_convergent | source, volume, structure, active |
| strong_competent_baseline | remount_variable_load | volume, structure, active |
| strong_competent_baseline | contact_variable_load | volume, structure, active |
| strong_competent_baseline | remount_convergent | volume, structure, active |
| strong_competent_baseline | contact_convergent | volume, structure, active |

## Reproduction

From the task directory build the environment using the requested Round 2 tag. In the authoring directory run `bash r2/check.sh`, then `bash r2/run.sh repeat_dev oracle` and `bash r2/run.sh repeat_fresh oracle "$PWD/r2/validation"`. Substitute a control name for oracle to exercise that control. For the long winner diagnostic use `bash r2/diagnostic.sh repeat_winner r1_winner`. Each label gets its own r2-runs subdirectory. The final evidence uses the final_ prefix. Run `python3 r2/report.py` to verify the evidence and regenerate this report and the status file.
