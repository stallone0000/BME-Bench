# Round 1 Role A engineering report

## Scope and provenance

This is a single T10_TDST acquisition and disposition task on the ARM64 physics-robotics image. It enters at the real four-view, 40-prototype cine similarity boundary. The original six-layer, eight-head PyTorch study encoder and trained classifier remain frozen. Missing rows, positional slots, CLS pooling, the four action numbers and the upstream environment base are retained. No private patient records, raw cine extractor, training or GPU are needed. `PROVENANCE.md` maps the implementation to the source. Retain the original copyright notice privately and resolve the repository's conflicting license records before any external distribution.

The scanner laws are synthetic. The operating thresholds and feature phantoms have no clinical validation. These are direct Docker evaluations on DGX Spark. No new hosted solver score or independent Role B result is claimed. Earlier B and C reports apply to Round 0.

## Replaying the exact winner

`recover.py` extracts the two original source here-documents from the successful trial's agent session and applies both subsequent patch calls, matching each original hunk exactly once. The trial is identified by `HARBOR-SOL62M-R0.json`. The recovered files in `a-controls/r0_winner/` have these SHA-256 digests.

```
447fd8a01ef51ab0682025792a11265a5bba265f4026ea903a01e530c77ec5eb  exam.py
3d61d8fcb64b87245ba48701bc0c0683e58b9a93677968b3117cef07ee81cb15  study.py
```

The identical installer and modules passed 26/26 cases on the archived Round 0 verifier with means 0.809865, 0.808841, 0.810000 and 0.810000. They ran through every Round 1 call and passed the reader and replay checks. They scored **0.0** on Round 1. There were 5,935,678 out-of-tolerance audit entries and positive mass on forbidden actions in all twelve profiles. The largest dispatch difference between indistinguishable histories reached 1.0 on every profile. The failure comes from the old state and information model. Call signatures, joint and policy dimensions, and reader semantics remain compatible.

## Structural changes

* A constant latent motion susceptibility influences contact throughout an exam. The same slip realization drives both the prototype evidence and the next acoustic window. A probe reservoir couples planes while local reservoirs cool independently. End-of-attempt energy, failed scans and switching time affect subsequent acquisition legality and visibility. All possible outcomes must satisfy both barriers.
* A serial feature processor creates a queue behind the scanning clock. The operator can dispatch on immediate quality and completed reports. Ending acquisition is irreversible. Release versus referral can use the drained queue. Equal visible histories must agree on dispatch even on off-policy rows. There are 164,552 development rows with pending reports, 5,494 acquisition edges blocked by load alone, 19,799 by time alone and 2,843 by both.
* Release is guarded at every susceptibility in a continuum in each of three populations. In development 2,888 usable rows would pass endpoint tests yet violate an interior bound. The audit instead integrates over the same patient-specific latent variable for the whole trajectory.
* Ordinal error and significant misses are now conditional on release, with different policy-dependent denominators. Referral and overtime-weighted turnaround include all patients. Each score takes the worst population. All four columns have both a 1.000 pooled cap and a 1.018 worst-profile cap within each regime.

## Calibration record

The initial design allowed a fixed alternating order to pass. An early test draw also had one profile with 13.1% headroom. Wide scouts and focused clips now differ in alignment requirements, load and processing time. A follow-up rolling two-step optimizer still passed before respiratory recovery was introduced. The final compressed-window pair makes preserving an aligned short-axis sequence until the later stable interval valuable. A two-step optimizer tends to spend its fast short-axis scout immediately. The other five pairs stress serial backlog, slow cooling, intermediate motion, misleading slip artifacts and mixed zero/nonzero processor times.

The service scales are rounded averages over calibration draws 1681729, 227, 312 and 10777, targeting a normalized bottleneck of 0.815. `calibration/trials/sweep/` covers the scanner families and `calibration/recovery/trials/rec/` supersedes profiles 6 and 7. Earlier experiments in `calibration/pilot/` and `calibration/scouts/` are retained for audit. After freezing these choices, validation seed 1246319163 was drawn independently. The verifier copies differ by that seed alone. Validation regenerates patient and contact laws, feature noise and code ordering, timing and energy perturbations for the same twelve phantom designs. The validation draw had no role in choosing scales.

## Two independent calculations

The oracle propagates Bernstein coefficients for the joint density. A degree-one initial density and quadratic mode probability yield degree at most nine after four attempts. Coefficient means give evidence integrals. Subdivision bounds the signed release margins conservatively. Weighted plans share dispatch decisions within visible histories, then choose final disposition with complete evidence. The master problem uses numerator minus trial ratio times denominator for each population and endpoint. Mixtures condition on agreement with past actions. Neither the oracle nor its installer reads profiles, files under tests or stored answers.

The grader uses ten-point Gauss-Legendre integration, separate conditional matrix products, and a Chebyshev interpolant of the signed safety margin with endpoints and interior stationary points. It constructs information sets from chronological records, propagates policy reach independently and checks all actions. `fault.py` checks conservation at every edge and at termination, both implementations' safety masks, times, observation partitions, service ratios, a between-node risk violation and undefined release denominators. `parity.py` loads the original checkpoint and executes upstream masking and inference across all 15,000 studies from the two suites. The worker process separation and input hashes support integrity checks. They do not provide OS-level isolation against malicious submissions.

## Docker results

All containers used the requested image tag, two CPUs, two threads for each numerical backend, no network, and a 3 GiB cgroup. The verifier's 540 s worker and 600 s overall limits are separate. Times are seconds and RSS is the worker peak in MiB.

| Run | Reward | Cases | Worker | Full grader | Peak RSS | Timeout factor |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 26/26 | 11.8112 | 19.0257 | 781.26 | 31.54× |
| dev2 | 1.0 | 26/26 | 10.5391 | 16.7156 | 781.41 | 35.89× |
| fresh1 | 1.0 | 26/26 | 10.9381 | 17.0024 | 782.42 | 35.29× |
| fresh2 | 1.0 | 26/26 | 10.6469 | 15.6553 | 780.93 | 38.33× |

The independent safety and observation partitions agreed on every row of both suites. Maximum joint difference was 1.12e-16 or less. Averaging uniformly over profiles and populations, 73.71% of development exams and 72.72% of validation exams used at least three clips. The fourth view was used on 11.30% and 10.89% respectively.

Both repetitions of each suite produced identical SHA-256 digests over the complete output arrays including the bias probe. See `results/*/results.json`. The shared reader matched upstream logits exactly. Smallest top-two gaps were 0.00076556 on development and 0.00201923 on validation.

Headroom is 100 times one minus score divided by the corresponding cap. The table uses worst-population scores for each column separately. Every pooled and individual score has between 18.18% and 21.65% headroom. Safety, audit and mask checks are independent pass/fail requirements.

| Suite | Axis | Mean | Headroom vs 1.000 | Worst profile | Headroom vs 1.018 |
|---|---|---:|---:|---:|---:|
| dev1 | Ordinal | 0.818115168 | 18.19% | 0.827071339 | 18.76% |
| dev1 | Miss | 0.818115184 | 18.19% | 0.827071352 | 18.76% |
| dev1 | Referral | 0.818115200 | 18.19% | 0.827071374 | 18.76% |
| dev1 | Time | 0.818115200 | 18.19% | 0.827071374 | 18.76% |
| fresh1 | Ordinal | 0.812825996 | 18.72% | 0.831136428 | 18.36% |
| fresh1 | Miss | 0.812826007 | 18.72% | 0.831136434 | 18.36% |
| fresh1 | Referral | 0.812826017 | 18.72% | 0.831136439 | 18.36% |
| fresh1 | Time | 0.812826017 | 18.72% | 0.831136439 | 18.36% |

## Negative controls on the final development suite

The four pooled columns are ordinal error, significant miss, referral and turnaround. A dash means at least one profile was inadmissible for numerical scoring. The verifier does not average incomplete submissions.

| Private control | Reward | Passed cases | Failed regimes | Failed profiles | Four pooled ratios | Grader seconds |
|---|---:|---:|---:|---:|---|---:|
| `r0_winner` | 0.0 | 8/26 | 6/6 | 12/12 | — | 10.39 |
| `strong_competent_baseline` | 0.0 | 12/26 | 6/6 | 12/12 | 1.13931, 1.24626, 0.66853, 0.85775 | 16.2485 |
| `decoupled_or_static` | 0.0 | 18/26 | 2/6 | 4/12 | 1.02520, 0.92817, 1.02520, 0.86091 | 12.6456 |
| `standalone_bypass` | 0.0 | 11/26 | 5/6 | 8/12 | — | 14.5809 |
| `nop` | 0.0 | 3/26 | 6/6 | 12/12 | — | 8.7493 |
| `two_step` | 0.0 | 12/26 | 6/6 | 11/12 | 1.12271, 1.12806, 1.27227, 0.48117 | 16.7553 |
| `rolling_two` | 0.0 | 21/26 | 1/6 | 2/12 | 0.90430, 0.85297, 0.90430, 0.80793 | 15.3933 |
| `instant_reports` | 0.0 | 9/26 | 6/6 | 12/12 | — | 16.0758 |
| `endpoints` | 0.0 | 16/26 | 4/6 | 5/12 | — | 16.6989 |

* The strong baseline keeps the full evidence model, continuous guard, causal dispatcher and randomized four-attempt fractional optimization. It pools normalized numerators and coverage denominators across populations for each metric. It passes every integrity, safety and resource check but violates a diagnostic cap in every profile.
* The static protocol preselects the fastest first slot by mean duration plus processing lag, finishes that plane and repeats on the other plane. Stopping and disposition keep the full robust optimizer. A preliminary alternating order had no release coverage in two profiles. The reported stronger static control has valid release denominators everywhere.
* The standalone readout replaces the inherited network with groupwise mean prototype scores and uses the full acquisition solver. The no-op leaves the starter as installed.
* The truncated solver optimizes plans with at most two clips. The rolling solver recomputes two-attempt lookahead at every decision, can acquire all four and uses full rollout costs in the master. Its pooled ratios pass, yet profile 6 reaches 1.26364 and profile 7 reaches 1.31504. Those exceed the individual 1.018 limit.
* The instant-report ablation lets dispatch see pending codes. The endpoint ablation enforces release bounds at only the two extremes of motion susceptibility. Both retain the full marginal joint law.

## Reproduction and handoff

Run `python3 proof.py` from this directory to check the retained reward files, restored winner hashes, both suites' scores, repeat digests, time and memory gates, and all control outcomes. `final.sh` rebuilds the image and repeats the tests and probes with automatic cleanup. `anonymous.py` checks task bytes and emits public file hashes. `PUBLIC-HANDOFF.md` contains just the public specification pointers and public manifest. The task image receives only the interface smoke, frozen package and contract.
