# Independent review of the revised fMRI archive task

**Needs Role A repair.** The competent polarity-aware solver earned 1.0 on the independent suite, passing all 72 individual limits and all six pooled limits. The earlier winner failed every numerical limit. The difference is a discrete search that scores each sign change in the context of the whole run, allowing neighboring temporal states to influence the decision.

The smallest oracle margin was 27.913% on weak-motion power, above the 15% minimum and outside the preferred 15–24% range. Across all 78 comparisons, the largest strong-to-oracle error ratio was 1.0722301691055507, also on weak-motion power (index 9, seed 929044). Preserving 15% oracle margin requires a ceiling at least 1/0.85 ≈ 1.17647 times the oracle error. Tightening any combination of these ceilings while preserving that margin cannot reject this control.

For the next revision, retain b-controls/strong as a required control. Test whether joint changes to adjacent pairs across multiple consecutive weakly observed windows improve on single-pair descent. Calibrate on independent draws with realistic combined acquisition losses and verify that a solver addressing those joint changes consistently separates on at least two regimes before fixing limits. Avoid relying on an orientation-blind fit or a one-pass framewise sign choice as the strongest comparator.


## Native execution and discrimination

Harbor 0.28.0 used Docker on ARM64, with zero exceptions on both native trials. The verification times were 67.319325 s for oracle and 2.582043 s for nop. The 600 s timeout gives 8.913 times the oracle duration. The internal assessment guard is 570 s.

Each run has twelve equally weighted regimes and one pooled decision. A case passes only if all six limits pass, in addition to interface and physical constraints. A failed entry point or source check fails all remaining cases. A dash means the grader never reached numerical scoring.

| Run | Reward | Cases passed | Cases failed | Individual limits passed /72 | Pooled limits passed /6 | Sampled peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| native oracle | 1.0 | 13 | 0 | 72 | 6 | 764805120 |
| native nop | 0.0 | 0 | 13 | – | – | 607391744 |
| nop | 0.0 | 0 | 13 | – | – | 613199872 |
| standalone | 0.0 | 0 | 13 | – | – | 606699520 |
| static | 0.0 | 0 | 13 | 0 | 0 | 719482880 |
| round-0 | 0.0 | 0 | 13 | 0 | 0 | 760336384 |
| strong | 1.0 | 13 | 0 | 72 | 6 | 761454592 |
| nonfinite | 0.0 | 0 | 13 | – | – | 708407296 |
| tamper | 0.0 | 0 | 13 | – | – | 302239744 |

The standalone module imports successfully and computes pilot correlations outside the required APIs. The static implementation uses rank-one signs of mean gradients and constant power 0.5. Round-0 is the byte-identical winning solver from b-prior/b-controls/strong. It conditions Gaussian traces on packet means and pilots, constructs centered QR contrasts, and fits normalized factors and bounded powers with two L-BFGS-B stages (200 and 350 iterations). Its likelihood assumes canonical polarity. The new strong control adds a search over all 128 relative sign patterns for each frame parity, followed by up to two sweeps of greedy pair flips using whole-run residuals. Both scales, the scanner and the full chronological encoder enter its objective. Two additional probes return NaNs and alter rotary.py.

## Numerical audit

Margins are 100 × (1 − error / ceiling). Local rows below select the largest oracle error relative to the applicable limit for that axis. Strong and round-0 values use the same regime. All comparisons use full precision.

| Regime | Axis | Oracle | Strong | Round-0 | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | short | 0.01709332791053085 | 0.01711241263379503 | 0.618976533392086 | 0.0304 | 43.772% |
| slow | short | 0.021961064371431804 | 0.02193080235629857 | 0.5467974981742328 | 0.035 | 37.254% |
| pooled | archive | 0.005469258314669483 | 0.005469300327407789 | 0.42238071655099807 | 0.00935 | 41.505% |
| long-gap | archive | 0.006752145857651636 | 0.006777260570970469 | 0.44003603614728026 | 0.01184 | 42.972% |
| pooled | change | 0.02075331689721133 | 0.02077652570383958 | 0.45094129422361917 | 0.0354 | 41.375% |
| slow | change | 0.027127053538807174 | 0.027092040046501068 | 0.4261856081938456 | 0.0414 | 34.476% |
| pooled | system | 0.007523265882694952 | 0.007533949149416728 | 0.3784304403581985 | 0.0129 | 41.680% |
| long-gap | system | 0.007992063980439772 | 0.0081069830824093 | 0.40874685355322765 | 0.013120000000000001 | 39.085% |
| pooled | missing | 0.008677332716189656 | 0.008673772943991282 | 0.9759734434399253 | 0.01465 | 40.769% |
| noise | missing | 0.010002373285656105 | 0.010016831897586648 | 1.0865292973824103 | 0.0193 | 48.174% |
| pooled | motion | 0.006285789084280144 | 0.006422628382570199 | 0.5101325489321957 | 0.0108 | 41.798% |
| weak-motion | motion | 0.010740937088724234 | 0.011516756790994866 | 0.534682742143244 | 0.0149 | 27.913% |

## Reproduction and individual decisions

Run from the benchmark root. Check b-frozen.sha256 from the task tests directory. Run bash authoring/bme-129-recomb-hierarchical-spatio-tempora/b-native.sh for the two native jobs. For manual controls, build the task environment with tag bmebench-b-bme-129-recomb-hierarchical-spatio-tempora:verify and run bash authoring/bme-129-recomb-hierarchical-spatio-tempora/b-controls/run.sh nop standalone static round-0 strong nonfinite tamper. Remove the tag after testing. The controls use two CPUs, 3 GiB, no network and disposable containers. Raw scores are in b-runs and the native jobs under synth/b-verify-jobs. Reproduce any row by using its zero-based index in series.generate with a fresh frozen Encoder in eval mode. The seed is 927541 + 167 times the index.

| Index | Regime | Oracle failures | Strong failures | Round-0 failures |
|---:|---|---|---|---|
| 0 | reference | pass | pass | short, archive, change, system, missing, motion |
| 1 | long-gap | pass | pass | short, archive, change, system, missing, motion |
| 2 | rapid | pass | pass | short, archive, change, system, missing, motion |
| 3 | slow | pass | pass | short, archive, change, system, missing, motion |
| 4 | heavy-leak | pass | pass | short, archive, change, system, missing, motion |
| 5 | sparse | pass | pass | short, archive, change, system, missing, motion |
| 6 | dropout | pass | pass | short, archive, change, system, missing, motion |
| 7 | noise | pass | pass | short, archive, change, system, missing, motion |
| 8 | background | pass | pass | short, archive, change, system, missing, motion |
| 9 | weak-motion | pass | pass | short, archive, change, system, missing, motion |
| 10 | short-coherence | pass | pass | short, archive, change, system, missing, motion |
| 11 | long-run | pass | pass | short, archive, change, system, missing, motion |
| – | pooled | pass | pass | short, archive, change, system, missing, motion |

## Verification boundary

All nine public hashes matched. No paper, repository or host identifiers were found in the agent-visible material. Docker uses the authorized neuro-signal ARM64 base and inherits root. The public contract specifies both pooled RMS and inclusive individual limits. The three local multipliers use exactly 6W/(5L). No invalid records or unstated clinical restrictions are imposed.

I moved the existing tests aside unopened and froze the independent verifier before inspecting the solution. The twelve simulations cover nominal acquisition, irregular sampling, fast oscillation, slow drift, high leakage, sparse observations, a two-frame retention drop, high activation noise, high background variance, weak motion response, short temporal coherence and a long scan with periodic row losses. They include all allowed widths and packet lengths, smooth signed cross-system coupling, paired polarity changes and noisy pilots. Direct sample correlations supply both clean targets. The verifier independently pools packet scatter and checks rank, PSD, symmetry, diagonals, magnitudes, power bounds, tensor properties and preserved inputs.

Acquisition and canonical re-encoding run a private copy of the frozen scanner and both encoder stages. The preserved source prefixes and fixed files are checked byte for byte. The contract permits other inversion methods, so no candidate-side forward call is required. The operator replay against upstream commit f228c5b1ed92466d2a6ddc8c78f9a354dba9364c gave maximum scan error 1.342e-7, rotary round-trip errors below 9e-16 and directional derivative discrepancy 1.346e-10. See b-runs/upstream.log.

A separate Python process imports submitted modules and forks a fresh child per record. Only fixed-size numerical outputs cross back for scoring. The main container relies on the contractual prohibition on grader access. Polling cgroup memory every 0.1 s can miss brief spikes, and the thread check inspects PyTorch at return. The tests use no GPU or network.
## Cross-check on the supplied grader

The separate replay in b-controls/reference.sh used the archived supplied tests in b-prior/tests with unchanged submissions. This grader counts source and memory, twelve regimes and six pooled decisions. Oracle passed 20/20 and strong passed 13/20. The raw files are in b-runs/reference-oracle and b-runs/reference-strong.

| Pooled axis | Oracle | Strong | Ceiling |
|---|---:|---:|---:|
| Short | 0.023988924204026475 | 0.03748558795844258 | 0.0304 |
| Archive | 0.007143577920908081 | 0.018562141630225563 | 0.00935 |
| Change | 0.02807809646698444 | 0.04256482689243278 | 0.0354 |
| System | 0.010104188807643421 | 0.01857387901107876 | 0.0129 |
| Missing | 0.011597027175015323 | 0.04462156799578777 | 0.01465 |
| Motion | 0.00873538769573904 | 0.03135764816786974 | 0.0108 |

The supplied grader rejected strong with reward 0.0. Only run05 failed individually. Its periodic row erasures, 0.0272 noise and irregular acquisition provide a useful stress case for further calibration. The six pooled failures depend on this one draw. The last column gives a diagnostic RMS over the other eleven runs, with no change to either official score. The independent generator uses lower gap probabilities (1–8% versus 14% here) and distributes several stressors across different records. The evidence establishes sensitivity to workload selection.

| Run05 axis | Oracle | Strong | Ceiling | Strong RMS excluding run05 |
|---|---:|---:|---:|---:|
| Short | 0.01484607388651833 | 0.09659238401567118 | 0.028000000000000004 | 0.026167194946849583 |
| Archive | 0.006724719244777342 | 0.05972575790848164 | 0.01184 | 0.007182498078119407 |
| Change | 0.018611102911484614 | 0.10800983521375164 | 0.033120000000000004 | 0.030264064135075267 |
| System | 0.006346087643016786 | 0.053745133553761294 | 0.013120000000000001 | 0.010665698619690165 |
| Missing | 0.011412888860608992 | 0.14968683311528225 | 0.0193 | 0.01162623974523373 |
| Motion | 0.01006771110995863 | 0.10472918038746791 | 0.0149 | 0.008693905696249435 |
