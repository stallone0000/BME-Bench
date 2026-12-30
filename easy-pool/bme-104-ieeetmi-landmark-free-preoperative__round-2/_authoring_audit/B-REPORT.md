# Round 4 independent registration verification

## Scope and independence

I checked the ten public hashes against PUBLIC-HANDOFF.md and found no publication, repository, host or personal identifiers in the public task. Docker reported arm64 and an empty configured user on the authorized imaging base. The public smoke test passed. The explicit CPU requirement and zero GPU reservation govern this task. The public adapter calls the fixed PyTorch implementations of depth lifting, descriptor confidence, weighted Procrustes, Euler rotation and the gated deformation pyramid. This is a synthetic partial-view registration test with no clinical validation.

I moved the existing tests aside unread. Before opening the solution I wrote the generator, renderer, worker and scoring code, selected the first qualifying draw per anatomy using only acquisition guarantees and recorded hashes in `b-controls/r4/freeze.sha256`. The final verifier matches that freeze. No oracle scores were used to choose the draws or change the ceilings.

## Hidden workload and scoring

SeedSequence inputs are 739018, patient number and accepted draw number as listed in cohort.py. Each consecutive pair of patients forms one regime. Each patient has three exposed and three covered acquisitions. In order, the regimes stress alternating range endpoints, maximum camera slew, descriptor decoys, range dropout, saturated sensor bias, large roll changes, slow mechanical relaxation, load reversals, clipping and combined disturbances. Every sequence includes interleaved exposures, independent spikes, partial occlusion, nonlinear bed compliance, memory and a patient-specific phase response. The generator checks the load probes, phase alias separation, first-hit sample counts, metric reference rank and dilation distance, reference geometry and exact-command acquisition bounds. It uses the stricter pooled acquisition bounds for each patient.

A private parent checks fixed source bytes and stages only regular Python sources. An unprivileged worker receives one observation at a time with the next withheld until a complete 1,630-double reply. Each method is instrumented to check the frame and stage order. The parent reconstructs all predictions from numeric replies using its own adapter and command history. It checks the near plane, render, edges, normals, centroid tetrahedra and all four transition coefficients. Two-sided perspective rendering retains the earliest face on ties. Lift uses clean material hits. Increment uses the previous centered object-space error. The worker deadline is 480 seconds. The parent samples cgroup anonymous, kernel and shared bytes every 40 ms and again after replay against 3 GiB. The worker instrumentation cannot guarantee detection of deliberate Python runtime tampering. The parent owns the references, numeric replay and decision.

Each frame inherits its patient, regime and pooled gates. A pooled miss therefore fails all 120 cases. A crash leaves incomplete cases failed. The separate SLA counts below measure six pooled, 60 regime and 120 patient comparisons. The private summary script independently recomputes all group means from the frame records.

## Native Harbor 0.28.0

| Agent | Trial suffix | Reward | Exceptions | Verifier seconds | Worker seconds | Peak sampled bytes |
|---|---|---:|---:|---:|---:|---:|
| Oracle | m8hA8zY | 1.0 | 0 | 36.034685 | 19.180828 | 1001402368 |
| Nop | hfFyAVf | 0.0 | 0 | 17.190920 | 3.790108 | 890953728 |

The 600 s timeout is 16.65 times the native oracle verifier duration. Nop stopped at the stub in Matching.forward. The host CLI logged a cost-map fallback after completing the trials. Neither the verifier nor the estimator needs network access.

## Discrimination

A second clean Docker oracle run produced identical frame errors and decisions. All mandatory wrong controls scored zero. The archived Round 3 winner was copied unchanged from b-controls/round3/strong. Its fit.py hash also matches Role A's archived single-probe control. The new strong solver starts from that working implementation, retains joint exposure fitting, robust descriptor and depth refinement, nonlinear bed identification and relaxation, and uses all three exposed phases. It estimates the load response by orthogonal Procrustes on principal phase differences. This standard approximation can select the wrong full turns. The visible fit remains accurate, while the inferred hidden motion fails.

For a reproducible example, use patients 2 and 3 in the slew regime. The strong solver achieved lift 0.071880931 mm under 0.0835 mm, but material 0.218408361 mm exceeded 0.112 mm and bed 0.166716755 mm exceeded 0.0865 mm. The oracle measured 0.066237141, 0.087623588 and 0.067466253 mm respectively. The strong solver missed both material and bed in all ten regimes, and strain and increment in eight. The Round 3 winner missed all four in all ten regimes.

| Run | Reward | Cases passed / failed | SLAs passed / failed | Mechanism |
|---|---:|---:|---:|---|
| Oracle | 1.0 | 120 / 0 | 186 / 0 | Independent replay |
| Nop | 0.0 | 0 / 120 | Unreached | Starter stubs |
| Standalone bypass | 0.0 | 0 / 120 | Unreached | Compiled standalone SVD replaces fixed engine |
| Static | 0.0 | 0 / 120 | 0 / 186 | Robust similarity fit and zero commands |
| Strong | 0.0 | 0 / 120 | 81 / 105 | Three-probe orthogonal regression |
| Round 3 | 0.0 | 0 / 120 | 64 / 122 | Single-probe propagation |
| Carrier | 0.0 | 0 / 120 | 65 / 121 | Archived complex ridge forecast |
| Mutation | 0.0 | 0 / 120 | Unreached | Changes a CT vertex |
| Nonfinite | 0.0 | 0 / 120 | Unreached | NaN weight |
| Support | 0.0 | 0 / 120 | Unreached | Eleven distinct nominations |

## Continuous margins

Regime and patient rows show the worst mean separately for each method. Strain is in percent and other metrics are in mm. Headroom equals 100 times one minus the oracle error divided by its ceiling. The minimum across 186 comparisons is 19.798840% on pooled lift.

| Scope | Metric | Ceiling | Oracle | Headroom | Strong | Round 3 |
|---|---|---:|---:|---:|---:|---:|
| Pooled | initial | 0.63 | 0.350828471 | 44.31% | 0.351111352 | 0.351465796 |
| Pooled | material | 0.11 | 0.087731415 | 20.24% | 0.225854711 | 0.288188347 |
| Pooled | bed | 0.085 | 0.067543157 | 20.54% | 0.174395940 | 0.222590006 |
| Pooled | lift | 0.0825 | 0.066165957 | 19.80% | 0.072378816 | 0.075518903 |
| Pooled | strain | 0.325 | 0.215366845 | 33.73% | 0.363233764 | 0.444847012 |
| Pooled | increment | 0.113 | 0.086606566 | 23.36% | 0.139600775 | 0.178755566 |
| Regime | initial | 0.68 | 0.377723939 | 44.45% | 0.377825613 | 0.377903222 |
| Regime | material | 0.112 | 0.087860980 | 21.55% | 0.303757363 | 0.346491628 |
| Regime | bed | 0.0865 | 0.067807987 | 21.61% | 0.232415187 | 0.263886926 |
| Regime | lift | 0.0835 | 0.066757694 | 20.05% | 0.080557241 | 0.080619062 |
| Regime | strain | 0.333 | 0.220663691 | 33.73% | 0.441030629 | 0.524887289 |
| Regime | increment | 0.122 | 0.091948971 | 24.63% | 0.177263358 | 0.200530288 |
| Patient | initial | 0.71 | 0.414982989 | 41.55% | 0.415036673 | 0.415558388 |
| Patient | material | 0.114 | 0.088103804 | 22.72% | 0.317772685 | 0.347945976 |
| Patient | bed | 0.088 | 0.068044637 | 22.68% | 0.243887138 | 0.264091276 |
| Patient | lift | 0.085 | 0.067463833 | 20.63% | 0.082394832 | 0.082489160 |
| Patient | strain | 0.34 | 0.221255059 | 34.92% | 0.474099210 | 0.540009028 |
| Patient | increment | 0.132 | 0.094235183 | 28.61% | 0.201341884 | 0.201522349 |

## Reproduction

Run from the benchmark root. The native script replaces the two named Harbor job directories. The manual trials copy the frozen tests into disposable containers. The status field counts the four requested wrong controls. The archived winner, carrier and three invalid submissions are additional tests.

```bash
id=bme-104-ieeetmi-landmark-free-preoperative
b=authoring/$id/b-controls/r4
sha256sum -c "$b/freeze.sha256"
bash "$b/native.sh" oracle nop
docker build -t "bmebench-b-$id:verify" "tasks/$id/environment"
bash "$b/trial.sh" bypass static strong round3 carrier mutate nan support
bash "$b/repeat.sh"
docker rmi -f "bmebench-b-$id:verify" || true
python3 -B "$b/summarize.py"
```
