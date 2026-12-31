# Round 0 engineering report

## Scope and integration

The T11_BHI task reconstructs adjudicated longitudinal problem lists from incomplete external records. The temporal model in the paper needs a history that distinguishes first documentation from later repetitions. A false early code changes the entire sequence of supervision and the history used to query future complication scores. A delayed code has the opposite effect. The same six weighted joint histories must meet all five objectives. The recurrence operator and visit model are applied to those histories inside the verifier. This is a controlled measurement of input integrity and score fidelity. It cannot validate clinical utility or the performance of a foundation model on real patients.

The source mapping and training trace are in PROVENANCE.md. The two required methods live in the adapted dataset and GPT classes. The fixed runner calls both in a subprocess. The scorer separately imports the original build-time copies from /opt/clinical. It recomputes first-event distributions and positive supervision with the upstream count operator. It evaluates every distinct history per patient with the visit mask, day rotations, Transformer, tied readout and summed-logit pooling. No logits, labels or metrics supplied by a participant are trusted. The operator probe in operators.py confirmed the recurrence floor, unit negative weights and equivalence of isolated and batched horizon queries. A chart change moved a pooled score by 0.04897 and changing the query horizon moved one by 0.03526 in that probe. See operator.log.

This CPU deployment uses a 6,816-parameter decoder fit on a separate deterministic synthetic stream. No hospital data or external weights are used. The GPU hint in the seed was unnecessary at this scale. The configured 4,096 MB Harbor limit coexists with a stricter 3 GiB cgroup during manual validation. Harbor's Task parser accepted the configuration. Validation used direct offline ARM64 Docker runs, two CPUs and the four thread limits in check.sh. No real frontier-agent trial was conducted.

## Inference and stress design

The hidden suite contains 61,440 patients, 552,960 follow-ups and 12 site regimes. Sites vary in transient stress mix and duration, admission phase, coding carry-forward, assay precision, panel outages, calibration drift and channel loss. Each patient's analyzer changes lot over calendar time. Damaged standards, cross-channel interference, correlated acute mimics and unreliable chart codes obscure the persistent flags. All random variation is seeded. The problem-list and instrument models are stylized biomedical phantoms.

The reference calibrates each output from matched standards by robust regression. It jointly smooths eight chronic combinations and four shared acute states using elapsed time, the previous observed claim and a contamination likelihood. Six staggered probability grids preserve different parts of each onset distribution. A constrained, regularized moment fit adjusts the weights jointly for cumulative and first-event fidelity, clipping and renormalizing if necessary. No stochastic training occurs at evaluation time.

Initial tests exposed narrow margins on a second calibration cohort. The final design distributes the laboratory lots across eight analyzers per interval and improves the scenario weights. Seed 90324167 was used for calibration. The final fresh seed 741328099 was reserved until after this change. It replaces the patient histories, transfer matrices, assay data, coding, stress paths and nuisance draws under the same twelve deployment profiles.

## Dual locks

Headroom is 100 × (limit − error) / limit. Worst is the largest site error on that axis, so it can refer to different sites. The margin test is applied to pooled errors and binding worst-site errors. Per-site results are in the matching log files.

| Lock | Axis | Limit | Development | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Late | 0.054 | 0.0441798171 | 18.19% | 0.0448616105 | 16.92% |
| Pooled | Early | 0.0101 | 0.00808298886 | 19.97% | 0.00836116105 | 17.22% |
| Pooled | Dating | 0.194 | 0.157519575 | 18.80% | 0.158798506 | 18.15% |
| Pooled | Repeat | 0.015 | 0.0121789256 | 18.81% | 0.0122622009 | 18.25% |
| Pooled | Score | 2.31e-05 | 1.84717194e-05 | 20.04% | 1.91885996e-05 | 16.93% |
| Worst | Late | 0.07 | 0.0588748307 | 15.89% | 0.0549809198 | 21.46% |
| Worst | Early | 0.0128 | 0.0103024201 | 19.51% | 0.010707955 | 16.34% |
| Worst | Dating | 0.231 | 0.185397914 | 19.74% | 0.187647909 | 18.77% |
| Worst | Repeat | 0.0181 | 0.0145756781 | 19.47% | 0.0147113219 | 18.72% |
| Worst | Score | 2.95e-05 | 2.34074476e-05 | 20.65% | 2.38826935e-05 | 19.04% |

Every reference run passed all 12 sites and all schema and chronology invariants. The two repeats in each suite had identical full-precision site metrics. The discrete requirements are exact gates with no numerical slack other than the stated mass tolerance.

| Run | Seconds inside evaluation | Peak GiB for container | Timeout multiple | Reward |
|---|---:|---:|---:|---:|
| dev1 | 10.87 | 0.769 | 55.2× | 1.0 |
| dev2 | 11.97 | 0.769 | 50.1× | 1.0 |
| fresh1 | 12.35 | 0.768 | 48.6× | 1.0 |
| fresh2 | 11.58 | 0.768 | 51.8× | 1.0 |

## Mechanical controls

The unmodified starter and a separate first-claim program both stop at the required unimplemented method. The static control wires that same estimate into both methods. The strong control uses all calibration pairs, robust channel fits, patient-specific hazard, gap-dependent four-profile persistence, carried billing history, missingness, outlier likelihood and the same six-history weight optimization. Its three eight-state smoothers each use the corresponding assay and the stress readout, marginalizing other chronic contributions to interference by prior moments. This loses the ability to resolve a shared stress from the concurrent evidence across all three conditions. The joint median control uses the full joint smoother but commits to a single absolute-error optimal date per condition. No control uses outcomes.

| Control | Late | Early | Dating | Repeat | Score | Pooled axes failed | Sites failing ≥2 axes | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | — | — | — | — | — | interface | — | 0.0 |
| standalone_bypass | — | — | — | — | — | interface | — | 0.0 |
| decoupled_or_static | 0.115194126 | 0.416080807 | 1.25448134 | 0.1046045 | 0.000614060906 | 5 | 12 | 0.0 |
| strong_competent_baseline | 0.128996535 | 0.0295178409 | 0.286650226 | 0.023373811 | 6.71929709e-05 | 5 | 12 | 0.0 |
| joint_median | 0.0610426791 | 0.0104017352 | 0.229047309 | 0.0174819588 | 2.42226074e-05 | 5 | 4 | 0.0 |

Strong control site failures in site order, as number of axes above the local ceiling, were [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]. The per-run logs retain unrounded values.

The agent-facing freeze is recorded in PUBLIC-HANDOFF.md. The original MIT collective copyright is retained. No named author, paper citation or private infrastructure identifier appears in the task.
