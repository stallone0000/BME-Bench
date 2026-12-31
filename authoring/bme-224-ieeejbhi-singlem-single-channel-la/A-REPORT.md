# Role A verification, Round 2

The frozen task passed all 66 checks on each of four runs. Across both cohorts the 84 quality comparisons left 15.13% to 23.57% margin, calculated as 100 × (1 − value / ceiling). The smaller of the wall and candidate time ratios was 6.02×. All five negative controls scored 0.0.

## System and rationale

An offline 128 Hz single-electrode EEG must survive a telemetry path with two unmarked faults. The digital register offset precedes interleaved gain mismatch. A calibration reload can occur during a run. The gain error moves low-frequency EEG into the upper band, contaminating the very evidence used to infer offset edges. Twelve simulated recording conditions span six regimes with differing nuisance prevalence, duration and persistence. Conditioned spikes, movement, contact events and muscle activity are genuine target content. Scoring uses the latent pre-fault trace in a separate parent process.

Both staggered receiver grids may use either electrode polarity. The per-trace maximum over signs is taken independently for each offset. Simply negating features is invalid for this nonlinear extractor. Four possible analyses compete with waveform, fast-band, slow-band and worst 250 ms residuals for one 164-slot packet and a shared allowance of 448 forward views per row per call. All six pooled limits are strictly below the RMS of the matching six regime limits. The 42 inequalities are simultaneous. Quality is measured on 384 records per seed, including 64 per regime. Public smoke remains one tone.

The upstream model through line 322 differs only in an anonymized docstring. The private checkpoint verification in results/r2/smoke.log reproduced 219 entries and 3,271,729 floats. See PROVENANCE.md for the revision, checkpoint and paper mapping. The acquisition faults, sign choices, packet and SLOs are benchmark extensions. No patient data, diagnostic validation or streaming claim is implied.

## Mechanical replay and controls

The archived trial contained a rollout with source listings and edits but no final workspace digest. recover-r1.py uses the adapter listing from command 22, the logged receiver diff and subsequent source edits. The intermediate byte sizes and line count match the transcript. check-replay-r2.py matched all 42 reported quality values exactly on the archived verifier with 66/66 checks and reward 1.0. The same unmodified model.py and adapter.py in a-controls/r1_winner were copied into the Round 2 image. See results/r2/replay-check.log and the JSON records.

| Run | Reward | Checks | Failed regimes | W | H | L | T | R0 | R48 | Max views/row |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 66/66 | 0 | 0.50221 | 1.10884 | 0.09266 | 1.48964 | 0.08463 | 0.08346 | 392.0 |
| fresh | 1.0 | 66/66 | 0 | 0.50150 | 1.10894 | 0.08857 | 1.49377 | 0.08523 | 0.08403 | 392.0 |
| r1_winner | 0.0 | 24/66 | 6 | 33.53577 | 10.07292 | 31.86493 | 100.12651 | 273.70988 | 274.83167 | 287.47 |
| strong_competent_baseline | 0.0 | 52/66 | 5 | 0.62340 | 1.16914 | 0.08660 | 1.56419 | 0.11034 | 0.10931 | 448.0 |
| decoupled_or_static | 0.0 | 63/66 | 2 | 0.49097 | 1.10327 | 0.09863 | 1.48144 | 0.10185 | 0.10074 | 414.0 |
| standalone_bypass | 0.0 | 40/66 | 6 | 0.00444 | 0.93506 | 0.33636 | 1.34989 | 5.07759 | 5.00515 | 0.0 |
| nop | 0.0 | 6/7 | — | — | — | — | — | — | — | — |

* The recovered winner passes the CUDA, receiver, permutation, payload, decoded amplitude and resource checks. Its multiple-support search still assumes the observed high band reflects isolated register edges and only fits the original orientation.
* The strong baseline shares the reference fault inference. It protects 95 low modes, fills 69 by magnitude and optimizes both signs and grids using a restricted feature Jacobian, curvature initialization, 110 BFGS steps and all four physical costs. It uses the full view budget and fails five regimes, passing only sleep. Its pooled slow-band error is lower than the reference, at the cost of excess waveform and feature errors.
* The decoupled control shares fault inference and uses the previous reference sparse inverse downdates and 205 BFGS steps for both grids with fixed polarity. It passes all six pooled checks but misses R0 for rhythms and both R0 and R48 for fast activity. This directly demonstrates the value of the regime limits.
* The bypass shares fault inference and uses magnitude-optimal real-valued support followed by quantization. It implements the differentiable probe but bypasses receiver calls during packing.
* The starter stops at its unimplemented receiver. It is the only control missing quality results.

## Reference and reproducibility

The reference compares page states under robust mirror-band regression and rechecks ambiguous rows with alternate passbands and interval fits. It differentiates the supplied frozen model at both orientations, compensates for removed coefficients using the joint local metric and refines retained amplitudes on the nonlinear loss with a restricted curvature estimate. Each call uses 392 views per row. The final rounding and scaling guard checks the true float64 decode. In a separate CPU acquisition diagnostic, the final estimator recovered 19,968 pre-fault traces over 52 development draws within 0.000005 µV before compression. An earlier two-band version missed one run in seed 918. See frontcheck*.log. The separate final Docker probe recovered both scored inputs within 0.000004 µV and exercised full-scale signals, including saturation. It measured a maximum of 164 slots and 99.951109 µV decoded. See results/r2/probe.log.

| Run | Candidate seconds / 480 | Verifier wall seconds / 600 | RSS MiB | Reserved MiB | Packet SHA-256 |
|---|---:|---:|---:|---:|---|
| dev | 57.228 | 64 | 2322.3 | 1490.0 | ee3cc797d0a9a590ed51c81b49600d253fb6cfd0e7d3e079cfa34e7c8dfb103f |
| dev-repeat | 76.410 | 88 | 2307.2 | 1490.0 | ee3cc797d0a9a590ed51c81b49600d253fb6cfd0e7d3e079cfa34e7c8dfb103f |
| fresh | 66.144 | 70 | 2348.5 | 1490.0 | cce7777e9acd876b7926c0068b2dc9113aef37b7a7be8f75cfe72d2e97327b8c |
| fresh-repeat | 79.758 | 88 | 2326.7 | 1490.0 | cce7777e9acd876b7926c0068b2dc9113aef37b7a7be8f75cfe72d2e97327b8c |

The digest covers the two ordered quality packet arrays. The slowest candidate took 79.758 s against 480 s. The longest full verifier took 88 s against 600 s, including interpreter startup. Repeats matched every code digest and all scores. Development seed 2026123102 and validation seed 392847437151942892 use identical code except the generator seed. The receiver and packet interfaces are unchanged from the archived release. The independent scoring implementation builds on the previous blind verifier, with a new nuisance process, sign-wise scoring, limits and packet digests.

## Quality results

Cells give development value / validation value / limit, followed by the two headroom percentages.

| Scope | W | H | L | T | R0 | R48 |
|---|---:|---:|---:|---:|---:|---:|
| all | 0.50221 / 0.50150 / 0.61396 (18.20%, 18.32%) | 1.10884 / 1.10894 / 1.35948 (18.44%, 18.43%) | 0.09266 / 0.08857 / 0.11200 (17.27%, 20.92%) | 1.48964 / 1.49377 / 1.82374 (18.32%, 18.09%) | 0.08463 / 0.08523 / 0.10288 (17.74%, 17.16%) | 0.08346 / 0.08403 / 0.10191 (18.11%, 17.55%) |
| regime_0_rhythms | 0.49744 / 0.49287 / 0.60955 (18.39%, 19.14%) | 1.10752 / 1.10482 / 1.37807 (19.63%, 19.83%) | 0.08881 / 0.08552 / 0.11032 (19.49%, 22.48%) | 1.48107 / 1.47530 / 1.83902 (19.46%, 19.78%) | 0.08512 / 0.08462 / 0.10356 (17.81%, 18.29%) | 0.08332 / 0.08128 / 0.10396 (19.85%, 21.81%) |
| regime_1_sleep | 0.45415 / 0.45450 / 0.58617 (22.52%, 22.46%) | 1.08217 / 1.08286 / 1.36006 (20.43%, 20.38%) | 0.09131 / 0.08474 / 0.11088 (17.65%, 23.57%) | 1.48552 / 1.49168 / 1.87330 (20.70%, 20.37%) | 0.08207 / 0.07710 / 0.09877 (16.91%, 21.94%) | 0.08133 / 0.07657 / 0.09828 (17.24%, 22.09%) |
| regime_2_fast | 0.58827 / 0.58874 / 0.72369 (18.71%, 18.65%) | 1.15038 / 1.15159 / 1.43239 (19.69%, 19.60%) | 0.09686 / 0.09410 / 0.12106 (19.99%, 22.27%) | 1.54164 / 1.52662 / 1.91339 (19.43%, 20.21%) | 0.09464 / 0.09718 / 0.11864 (20.23%, 18.09%) | 0.09387 / 0.09568 / 0.11718 (19.89%, 18.34%) |
| regime_3_evoked | 0.45404 / 0.44526 / 0.56002 (18.92%, 20.49%) | 1.09032 / 1.08680 / 1.36029 (19.85%, 20.11%) | 0.08634 / 0.08429 / 0.10500 (17.77%, 19.73%) | 1.45370 / 1.44937 / 1.80766 (19.58%, 19.82%) | 0.07886 / 0.08038 / 0.09671 (18.46%, 16.89%) | 0.07784 / 0.08115 / 0.09562 (18.60%, 15.13%) |
| regime_4_switches_blinks | 0.48999 / 0.47732 / 0.60635 (19.19%, 21.28%) | 1.10347 / 1.09902 / 1.37734 (19.88%, 20.21%) | 0.10031 / 0.09168 / 0.11880 (15.56%, 22.83%) | 1.48874 / 1.48785 / 1.85026 (19.54%, 19.59%) | 0.08688 / 0.08637 / 0.10678 (18.64%, 19.11%) | 0.08393 / 0.08663 / 0.10463 (19.78%, 17.20%) |
| regime_5_muscle_contact | 0.51702 / 0.53553 / 0.65297 (20.82%, 17.99%) | 1.11791 / 1.12699 / 1.40026 (20.16%, 19.52%) | 0.09160 / 0.09058 / 0.11666 (21.48%, 22.36%) | 1.48577 / 1.53024 / 1.86209 (20.21%, 17.82%) | 0.07920 / 0.08435 / 0.10275 (22.91%, 17.91%) | 0.07947 / 0.08153 / 0.10177 (21.91%, 19.89%) |

## Calibration and scope

The fixed limits were chosen before drawing the fresh seed. Development calibration also used an auxiliary draw (87180862) to check sensitivity to acquisition and EEG differences. On that exploratory draw the final optimizer with the final limits would leave 26.3% and 25.7% on the evoked and state-switch slow-band checks. The specified 15–24% interval holds on every check on both the scored development cohort and the fresh cohort. This is an empirical result for those cohorts, with no guarantee for all possible draws. Reported timings use the final frozen runs. Preliminary tuning runs overlapped an archived GPU replay and are excluded from final timing.

## Audit trail

Run validate_r2.py to check the receipts, public and private table agreement, hashes, margin envelope, packet reproducibility, resource ratios and control failures. run-r2.sh takes implementation name, log label and optional replacement seed. Its per-run trap removes named containers. All final runs used the requested ARM64 tag, two CPUs, four thread limits of two, a 4 GiB cgroup, disabled network and GPU access. The audit in audit.py scans all shipped files and produces PUBLIC-HANDOFF.md. Calibration files are preliminary runs with provisional limits. Only the named final runs above count toward acceptance.
