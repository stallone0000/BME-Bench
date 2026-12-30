# Round 1 engineering and verification report

## Scope

This single CPU inference task extends the paired single-cell diffusion kernel in T05_CSB on the compbio-gpu ARM64 image. I read the existing B report before editing. It describes the archived Round 0 grader. Round 1 retains the upstream Gaussian corruption, 64-channel dual cross-attention, residual projections, RNA library normalization and binary accessibility decoder. See PROVENANCE.md for source revisions and line references.

Each cell gets one irreversible commitment of 192 pairs among 576 possibilities. A pair spent on one assay also consumes support on the other. The model then evolves in three lanes, joint, RNA observed and chromatin observed. At every step the free state carries a bounded displacement into the next noise level. The fixed side resets to the observed corruption there. Thus errors in either direction can propagate across both modalities in joint replay, while clamping changes that propagation. A late conditional contrast compares target responses across these interventions. Both directions still undergo independent local derivative checks. The two late levels also drive the assay heads. Each cell requires 15 sparse state pairs and a separate dense path.

The generator uses paired gamma-Poisson counts, Bernoulli peaks and shared latent programs. Regimes vary mixture, library depth, accessibility, dispersion, assay discordance, schedule and signed coupling. All cells in a cohort share diagnostic heads and projection weights. The observation reset follows the source conditional sampling loop. The feedback law, reduced latent widths, synthetic cohorts, fixed weights and error ceilings are benchmark choices. This is a profiling surrogate without a trained reverse sampler or patient outcomes. Planning is offline over the observed path. The execution state depends on the preceding sparse trajectory.

## Implementation

The verifier instantiates a separate frozen block, replays each candidate graph and advances only from its own reconstructed states. It checks the service outputs on each step, including the local Jacobians and clamped rows. Missing outputs cannot earn credit. A finite-difference probe checks the derivative convention. Additional checks cover sign changes, boundary inputs, shape variation, immutability, reproducibility and support and decoder conservation. The two worker processes share a 2048 MiB RSS budget with the parent. This conservative sum counts shared pages more than once. The grader assumes a cooperative in-process implementation respecting the stated boundaries.

The oracle uses the prior search kernel for its initial support. Dense conditional paths provide first and centered second moment residuals. Two weighted starts use shared-edge pruning, exchanges and normalization corrections. For each graph an adjoint through all five updates propagates key and query derivatives and the carry derivative, with zero carry through a clamped input. A bounded joint refit trades sensitivity error against trajectory, late state and contrast errors. Assay heads are held out. The private r1/check compares the native loss and 60 directional derivatives to frozen tensor replay across all regimes. Maximum absolute loss difference was 2.28e-12 or less. The maximum gradient discrepancy divided by max(1, absolute numerical derivative) was below 3.8e-8.

## Evidence

The original trial is identified in HARBOR-SOL62M-R0.json. r1/recover.py replays the seven final source editing calls. The restored cell.py, diffusion.py and planner.cpp are in a-controls/r0_winner. The reproduced submission scores 1.0 on the archived grader, with all twelve cohort records identical to the Harbor results. The new verifier keeps both call signatures, state formulas and graph representation. The recovered code runs unchanged.

The stronger control fits the dense trajectories of all three lanes using the restored multistart search, nonlinear moment correction and local graph exchanges. This measures how well fitting all dense inputs works when sparse errors accumulate. The static control selects disjoint maximum reciprocal-attention matchings and uses the exact sparse kernel. The standalone control computes a graph and all four tensors through its own API, leaving the requested service unavailable. The nop control runs the original starter.

| Submission | Reward | Checks | Cohorts exceeding any worst ceiling | Solve + verify seconds |
|---|---:|---:|---:|---:|
| dev | 1.0 | 26/26 | 0 | 69.53 |
| fresh | 1.0 | 26/26 | 0 | 76.45 |
| fresh_repeat | 1.0 | 26/26 | 0 | 70.89 |
| r0_winner | 0.0 | 14/26 | 11 | 88.44 |
| strong_competent_baseline | 0.0 | 18/26 | 6 | 116.46 |
| decoupled_or_static | 0.0 | 14/26 | 12 | 9.08 |
| standalone_bypass | 0.0 | 6/26 | Incomplete | 6.00 |
| nop | 0.0 | 6/26 | Incomplete | 4.12 |

Each solver was installed in a fresh ARM64 container with two CPUs and no network. Wall times sum both timed shell commands and include compilation, imports and smoke where used. The static control needed a detach before converting an attention tensor to NumPy in the smoke call. Its recorded score is the full rerun after that fix. No installation failure is counted as a rejection.

| Control | RNA | ATAC | RNA sensitivity | ATAC sensitivity | Contrast | Assay |
|---|---:|---:|---:|---:|---:|---:|
| dev | 0.0086641 | 0.0087576 | 0.0336558 | 0.0334894 | 0.0149617 | 0.0021516 |
| r0_winner | 0.0529762 | 0.0508113 | 0.1221275 | 0.1183798 | 0.1257908 | 0.0165843 |
| strong_competent_baseline | 0.0146574 | 0.0145141 | 0.0280502 | 0.0279512 | 0.0345069 | 0.0042364 |
| decoupled_or_static | 0.9911634 | 0.9765060 | 0.9345126 | 0.9548827 | 0.7877774 | 0.2230625 |

The preceding values are pooled. The dense-path baseline buys lower sensitivity error at the cost of trajectory, contrast and decoded fidelity. The following counts compare each individual cohort mean to the worst-cohort ceiling for each axis, without using the pooled bound as a per-cohort test.

* r0_winner fails 12 of 12 fidelity limits. Affected cohorts include c00_balanced_multiome, c01_shallow_dropout_rna, c02_deep_open_chromatin, c03_rare_subpopulation, c04_asymmetric_rna_dominant, c05_asymmetric_atac_dominant, c06_antagonistic_coupling, c07_weak_signal_early_noise, c08_strong_signal_late_denoise, c09_full_horizon_clock, c10_discordant_assays.
* strong_competent_baseline fails 8 of 12 fidelity limits. Affected cohorts include c00_balanced_multiome, c01_shallow_dropout_rna, c02_deep_open_chromatin, c03_rare_subpopulation, c07_weak_signal_early_noise, c10_discordant_assays.
* decoupled_or_static fails 12 of 12 fidelity limits. Affected cohorts include c00_balanced_multiome, c01_shallow_dropout_rna, c02_deep_open_chromatin, c03_rare_subpopulation, c04_asymmetric_rna_dominant, c05_asymmetric_atac_dominant, c06_antagonistic_coupling, c07_weak_signal_early_noise, c08_strong_signal_late_denoise, c09_full_horizon_clock, c10_discordant_assays, c11_weak_coupling_heavy_tail.

## Calibration and generalization

The first pilot used the original ceilings for the five previous measures and provisional contrast limits. Those pilot rewards are superseded. Development seeds 571001–571012 and calibration seeds 829101–829112 informed the final limits. Some initial worst-case margins on the calibration set were below 15%. The final thresholds and task files were frozen in r1/frozen.sha256 before drawing the independent validation prefix in r1/fresh-seed. The only change in r1/fresh is replacement of the twelve seeds with 99178301–99178312. This regenerates counts, latent states, noise, projection vectors and held-out heads. The regimes and nominal gains stay fixed. The development cohort records match the pilot exactly. The independent validation run and its repeat also match exactly. These are empirical guarantees for the tested draws.

Room is 100 × (1 − error / ceiling). All comparisons use full precision. The table shows rounded values.

| Measure | Lock | Ceiling | Dev | Room | Fresh | Room |
|---|---|---:|---:|---:|---:|---:|
| rna_response | pooled | 0.0108 | 0.00866412 | 19.78% | 0.00860378 | 20.34% |
| rna_response | worst | 0.0179 | 0.01400972 | 21.73% | 0.01427691 | 20.24% |
| atac_response | pooled | 0.0109 | 0.00875758 | 19.66% | 0.00871015 | 20.09% |
| atac_response | worst | 0.0182 | 0.01439263 | 20.92% | 0.01473369 | 19.05% |
| rna_sensitivity | pooled | 0.0418 | 0.03365577 | 19.48% | 0.03337805 | 20.15% |
| rna_sensitivity | worst | 0.0688 | 0.05331928 | 22.50% | 0.05615090 | 18.39% |
| atac_sensitivity | pooled | 0.0416 | 0.03348938 | 19.50% | 0.03356932 | 19.30% |
| atac_sensitivity | worst | 0.0686 | 0.05285434 | 22.95% | 0.05516044 | 19.59% |
| contrast | pooled | 0.0186 | 0.01496171 | 19.56% | 0.01499403 | 19.39% |
| contrast | worst | 0.0325 | 0.02550790 | 21.51% | 0.02597517 | 20.08% |
| assay_error | pooled | 0.00267 | 0.00215157 | 19.42% | 0.00210999 | 20.97% |
| assay_error | worst | 0.00456 | 0.00352408 | 22.72% | 0.00358752 | 21.33% |

The discordant assay regime is the worst on all six measures in development and validation. A low-error cohort cannot offset a violation there. Each results.json also lists all twelve individual cohort means.

* dev used 1626.7 MiB estimated peak RSS (20.57% room). The verifier reported 64.30 seconds. Including setup leaves 8.63× runtime headroom.
* fresh used 1626.2 MiB estimated peak RSS (20.60% room). The verifier reported 71.15 seconds. Including setup leaves 7.85× runtime headroom.
* fresh_repeat used 1627.8 MiB estimated peak RSS (20.52% room). The verifier reported 65.96 seconds. Including setup leaves 8.46× runtime headroom.

## Reproduction and handoff

Run commands from the benchmark root. Raw logs and Harbor-format rewards are in r1/results. The fresh copy is regenerable with the seed script. The original Round 0 handoff is retained in r1/r0. B-REPORT.md and C-REPORT.md describe the earlier task. Role B should use the new public contract as the independent specification.

```bash
set -eu
id=bme-238-naturecommun-multi-modal-diffusion
a=authoring/$id/r1
docker build -t bmebench-a-$id:r1 tasks/$id/environment
trap 'docker rmi -f bmebench-a-$id:r1 || true' EXIT
$a/check
$a/run oracle replay_dev
$a/run oracle replay_fresh "$PWD/$a/fresh"
for c in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do $a/run "$c" replay_"$c"; done
python3 -B "$a/audit.py"
```

The audit checks saved release evidence against frozen hashes, derives both sets of limits from cohort summaries and verifies the archived reproduction. The commands above write extra runs under replay_* to preserve the release evidence. The visible files have no hidden cohorts or provenance identifiers. The upstream license is in tests/LICENSE.
