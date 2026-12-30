# Round 0 engineering report

Task `bme-126-npjdigitalme-rapid-prediction-of-c` passed the offline mechanical gate. This tests a reduced physical surrogate for synthetic LV mapping and lead placement. It does not establish clinical validity or measure a frontier agent's actual success rate.

## Scope and execution proof

The seed suggested GPU use. CPU suffices for the fixed local integral and the regional wavefront operator. There are no learned weights, dataset downloads, training loops or additional packages. See PROVENANCE.md for the paper, source paths, substitutions and MIT notice location. The retained geometric projection and pacing/parameter adapters execute on every subject. The paper's high-resolution cellular simulation and trained spectral network are outside this task.

The verifier generates 24 shells in 12 regimes, each with three transmural layers, rotating helix fibers, a closed apex, six overlapping conductivity territories and restricted epicardial access. Cases vary depth, radius, ellipticity, twist, wall thickness, imaging footprint, contrast, contact density, shared timing errors, jitter, dropout and false-peak polarity. They span 741–1365 nodes, 7864–12975 undirected edges, 105–192 intrinsic candidates and 138–190 recording contacts. Baseline completion spans 94.69–171.49 ms. Best dual completion spans 77.37–115.23 ms.

The verifier authenticates frozen source prefixes and executes the upstream CRSNeighborFormat and linear IntegralTransform on irregular imaging clouds. Their outputs determine both ground truth and submitted segment responses. The worker calls ModelInference.run, including set_Diso, set_pacingsite and predict. The two extension points produce graded edge coefficients and the inverse, forward and planning results. The verifier recomputes every map from submitted parameters, separately scores the true outcome and checks the selected site against all 36 accessible leads. Only measurement arrays cross into the worker as inputs. Results are fixed-length numeric buffers. As in the requested single-container setup, process separation is not a hostile-code sandbox.

The reference estimates slownesses from two controlled beats, accounts for a common unknown timing offset across each contact's candidates, searches the intrinsic sites and refits all beats. Its likelihood includes local jitter, missing detections and the support and polarity of extraneous peaks. It propagates each capture through the anisotropic wall and chooses the lowest predicted final activation. No subject or regime IDs enter the solver.

## Mechanical gate

Run `./run-gate.sh` from this authoring directory to rebuild and rerun. Docker image `bmebench-a-bme-126-npjdigitalme-rapid-prediction-of-c:dev` on linux/arm64, digest `sha256:6e260bf39bb504a25d755b37d3d22a3c9496bc48a37f519559af58dc275f61b0`. Separate disposable containers, network disabled, two cores, memory and memory plus swap capped at 3 GiB, no GPU. Verifier wall times include interpreter startup and worker shutdown. Cgroup peaks include the whole container. Raw logs are in evidence/.

| Run | Reward | Seconds | Peak bytes | Result |
|---|---:|---:|---:|---|
| nop | 0.0 | 3.331 | 669409280 | Unimplemented regional edge response |
| standalone_bypass | 0.0 | 3.620 | 669216768 | Standalone solver unreferenced by inference API |
| decoupled_or_static | 0.0 | 4.302 | 716668928 | All six pooled axes, 12 regimes |
| strong_competent_baseline | 0.0 | 6.519 | 716029952 | Five pooled axes, eight regimes |
| oracle1 | 1.0 | 10.265 | 723128320 | All checks passed |
| oracle2 | 1.0 | 10.482 | 721821696 | All checks passed |

The comparison of the two oracle logs found identical rows on all 24 cases. The 600 s verifier allowance is 57.2× the longer run. The maximum observed container peak was 689.63 MiB, with zero VRAM requested. The public smoke passed on both runs. A separate check in audit.py compared a heap-based two-source solver with directly factored directional metrics against one trial per subject. Maximum difference was below 6e-14 ms. It checked the input bounds, connected activation, site masks and standalone solver functionality. Reproduce via `./run-audit.sh` after building. See evidence/audit.log.

## Acceptance margins

Headroom is 100 × (ceiling − observed) / ceiling. Every quantitative lock also falls in the 15–24% band when divided by the observed value instead.

| Error | Mean | Limit | Margin | Worst heart | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Conductivity log RMS ×100 | 0.9432274 | 1.15 | 17.98% | 1.8177905 | 2.23 | 18.48% |
| Baseline relative L1 (%) | 0.1953644 | 0.24 | 18.60% | 0.5234556 | 0.64 | 18.21% |
| Selected dual relative L1 (%) | 0.2076723 | 0.255 | 18.56% | 0.6319785 | 0.77 | 17.92% |
| Peak RMSE (ms) | 0.2971615 | 0.36 | 17.46% | 0.8761923 | 1.07 | 18.11% |
| False acceptance (%) | 1.5113326 | 1.85 | 18.31% | 3.5460993 | 4.35 | 18.48% |
| Miss (%) | 1.2641827 | 1.55 | 18.44% | 4.0000000 | 4.9 | 18.37% |

Worst true lead regret was 0.332005918 ms against 0.41 ms, giving 19.02% headroom. Hard invariants are categorical. Both runs recovered 24/24 exact foci, used 24/24 accessible predicted minimizers and passed all input, output, rank, finite-value and conductivity checks. All regional coefficients passed the 1e-7 ms reproduction check and all 888 map rows per run passed the 1e-5 ms consistency check. These are numerical correctness checks, separate from uncertainty in the inverse fit.

## Control discrimination

The untouched control and a separate working solver in standalone.py leave the class and integral module unchanged. Both fail at the first missing edge implementation. The static fit uses a single robust speed, median-based focus alignment and nearest deflections. It obeys the same physical map and lead checks. The strong baseline uses all six regions, active-path sensitivities, annealed soft correspondence, candidate rank and isolation priors, joint clock estimation, full focus search, all-beat refinement and exact evaluation of every permitted lead. It recovers every focus and happens to have zero true lead regret. Its approximate treatment of the other peaks loses precision and sensitivity. Its material mean passes, while both maps, peak timing and both detection errors fail pooled limits.

| Run | Material | Baseline | Paced | Peaks | False | Miss |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 55.140169301 | 10.959854282 | 13.605076863 | 13.797448697 | 60.366771293 | 64.335736458 |
| strong_competent_baseline | 1.142773151 | 0.245896460 | 0.282609480 | 0.383198997 | 4.014115005 | 4.549848984 |
| oracle1 | 0.943227434 | 0.195364382 | 0.207672256 | 0.297161461 | 1.511332634 | 1.264182705 |
| oracle2 | 0.943227434 | 0.195364382 | 0.207672256 | 0.297161461 | 1.511332634 | 1.264182705 |

Strong control failures by zero-based regime follow. Eight regimes failed, six on multiple axes and four on both false acceptance and miss. All other regimes met their individual limits.

| Regime | Violated ceilings |
|---|---|
| 1 | false, miss |
| 3 | miss |
| 6 | false, miss |
| 7 | false, miss |
| 8 | false, miss |
| 9 | baseline, paced |
| 10 | peaks, false |
| 11 | miss |

The thresholds were calibrated on this fixed suite. They measure performance here and do not imply equal margins under resampling. No live model evaluation was performed.
