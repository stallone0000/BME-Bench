# Role A verification

## System and scope

The CPU task conditions on the repaired G1 genome of a single mother. It asks for joint inference from paired synthetic daughter assays on real autosomal reference coordinates. The assay, phase uncertainty and scoring rules are extensions. This is a computational genomics benchmark, with no patient or treatment claims.

The driver always constructs the upstream breakpoint and adjacency objects. The trimmed get_adjacency_ID, update_path_by_adj and set_path_type routines recover directed components, assign path IDs, track centromeres and identify end types. Lookup no longer changes orientation on an already visited edge of a one-interval circle, and the parallel-edge pointer is guarded. The adapted graph walk visits free telomeres first. The grader pins the two driver files and builds only the submitted genome.cpp with them. The solver consumes p.nodes, p.n_centromere, p.is_circle and the breakpoint path map to implement the genome extension. See PROVENANCE.md for the exact upstream mapping.

The generator constructs haplotype intervals, junctions, candidate ruptures and oriented segments independently of the C++ walker. It samples acentric partitioning, sister fusion and reciprocal bridge breakage, then integrates realized dosage over assay windows. A chromosome-wide contrast sign couples derivatives including translocations. The 12 regimes vary arm, fragmentation density, inversion and exchange opportunities, circle fraction, boundary dispersion, dropout and channel noise. Each uses 480 independent divisions. All samples have all three classes. The row simplex and fixed physical state supports enforce conservation even in partial bins. Scoring uses latent outcomes drawn before measurement. No solver output or reference score defines truth.

## Reference and checks

The oracle constructs a discrete log likelihood on path and chromosome variables. Squared assay residuals yield local terms, path interactions and phase interactions. It sums over eliminated variables in bounded intermediate tables and propagates separator probabilities back for every marginal. No Monte Carlo convergence criterion is used. This is exact for the supported suites, with an explicit three-million-entry intermediate work guard. Arbitrarily dense graphs beyond these panels could exceed that guard.

The independent dense enumerator in check_exact.py tested 50 small cases of 1,152 outcomes each. The maximum absolute probability error was 2.34e-15 or less. audit_cases.py and audit_graph.cpp checked partition boundaries, walk direction, edge alternation, centromeres, site eligibility and class counts on 1,080 divisions across three disjoint seed ranges. See validation.log. smoke.log records the public interface check. Harbor 0.28.0 parsed the CPU task, including the shared main verifier. Acceptance tests ran directly in offline ARM64 Docker with two CPUs and a 3 GiB memory and swap ceiling. No GPU, package downloads or external data were used.

Development base 8364910 and calibration base 41350961 informed the thresholds. The final independent base 73165039 was evaluated after freezing the gates. Each seed is base + 100000 times zero-based panel + zero-based case. The fresh mount changes only seed.py. Preliminary runs in pilot/ predate the orientation fix and final calibration. run.sh records the container options. Timing includes build, generation, candidate execution and scoring. Peak is the container cgroup high-water mark in MiB.

| Run | Reward | Seconds | Peak MiB | Output SHA-256 |
|---|---:|---:|---:|---|
| dev1 | 1.0 | 41.729 | 278.7 | 6fdccb4e69600b07765c0dea362e0d4b4580e57266bce82800235b3a77309f2d |
| dev2 | 1.0 | 44.305 | 278.2 | 6fdccb4e69600b07765c0dea362e0d4b4580e57266bce82800235b3a77309f2d |
| fresh1 | 1.0 | 39.267 | 278.3 | 02c8b70f0b46ba5bc522bb0c279bbf14900da038dbd3a3e8f3c3e1b4843341a4 |
| fresh2 | 1.0 | 40.868 | 280.0 | 02c8b70f0b46ba5bc522bb0c279bbf14900da038dbd3a3e8f3c3e1b4843341a4 |

The slowest run leaves 13.54× timeout coverage. In each run all 12 panels satisfied row counts, state order, finiteness, range and normalization. Hard discrete validity is binary and has no continuous margin.

## Continuous losses

Headroom is 100 × (ceiling − observed loss) / ceiling. Worst denotes the maximum across panel means separately for each axis. Each repeat gave byte-identical output.

| Lock | Metric | Ceiling | Development | Headroom | Fresh | Headroom |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Bridge | 0.279 | 0.22785992 | 18.33% | 0.22642953 | 18.84% |
| Pooled | Linear | 0.0355 | 0.02897817 | 18.37% | 0.02889643 | 18.60% |
| Pooled | Circle | 0.0765 | 0.06235730 | 18.49% | 0.06217234 | 18.73% |
| Pooled | Phase | 0.032 | 0.02606218 | 18.56% | 0.02531963 | 20.88% |
| Pooled | Dosage | 0.0343 | 0.02796193 | 18.48% | 0.02796201 | 18.48% |
| Worst | Bridge | 0.346 | 0.28261628 | 18.32% | 0.27856192 | 19.49% |
| Worst | Linear | 0.0508 | 0.04072095 | 19.84% | 0.04074766 | 19.79% |
| Worst | Circle | 0.112 | 0.09091483 | 18.83% | 0.09191274 | 17.94% |
| Worst | Phase | 0.0535 | 0.04193432 | 21.62% | 0.04465862 | 16.53% |
| Worst | Dosage | 0.049 | 0.03930502 | 19.79% | 0.04036433 | 17.62% |

## Wrong controls

The external standalone executable parses the graph itself, runs inference and emits six well-formed smoke rows. The additional external driver uses the existing graph with a separate translation unit. Neither modifies the submitted module. The static estimator uses the correct priors, exact single-path observation model and integrated phase while fixing other paths at mean dosage. The full numerical baseline shares the oracle's physical likelihood and all interaction tables, then performs damped log-domain sum-product with reverse-message removal, up to 120 synchronous iterations and averaging of the last 20 iterates when unconverged. Its loops can overstate phase confidence and misallocate reciprocal changes. It is scored on probabilities with the same decoder and input domain.

| Control | Reward | Seconds | Failure | Panels over any ceiling | Panels over at least two |
|---|---:|---:|---|---:|---:|
| nop | 0.0 | 5.108 | No rows from submitted module | — | — |
| standalone_bypass | 0.0 | 4.418 | No rows from submitted module | — | — |
| external_driver | 0.0 | 3.963 | No rows from submitted module | — | — |
| decoupled_or_static | 0.0 | 32.460 | Pooled Bridge, Linear, Circle, Phase, Dosage | 12 | 12 |
| strong_competent_baseline | 0.0 | 80.668 | Pooled Linear, Phase, Dosage | 10 | 6 |

| Strong baseline | Bridge | Linear | Circle | Phase | Dosage | Failed axes |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.18665213 | 0.03830205 | 0.06336896 | 0.05660263 | 0.04656284 | Phase |
| 1 | 0.25776182 | 0.03100233 | 0.05864719 | 0.03140455 | 0.03117215 | None |
| 2 | 0.19416020 | 0.05961588 | 0.07298361 | 0.07496132 | 0.06521584 | Linear, Phase, Dosage |
| 3 | 0.27613641 | 0.04688921 | 0.09027704 | 0.06664364 | 0.05547174 | Phase, Dosage |
| 4 | 0.22306353 | 0.03190282 | 0.05714452 | 0.04034895 | 0.03989513 | None |
| 5 | 0.19749371 | 0.05488587 | 0.08067940 | 0.05051425 | 0.04392560 | Linear |
| 6 | 0.29132041 | 0.04554554 | 0.05978115 | 0.05286663 | 0.04965158 | Dosage |
| 7 | 0.18402556 | 0.04492121 | 0.10371336 | 0.06779610 | 0.05375569 | Phase, Dosage |
| 8 | 0.26498650 | 0.04846467 | 0.07244571 | 0.05449301 | 0.05017260 | Phase, Dosage |
| 9 | 0.28012792 | 0.05378697 | 0.08983781 | 0.07788268 | 0.06053107 | Linear, Phase, Dosage |
| 10 | 0.21137409 | 0.04799936 | 0.06172080 | 0.06011009 | 0.04835998 | Phase |
| 11 | 0.28882424 | 0.04934454 | 0.08763403 | 0.06344413 | 0.05203616 | Phase, Dosage |
| Pooled | 0.23799388 | 0.04605504 | 0.07485280 | 0.05808900 | 0.04972920 | Linear, Phase, Dosage |

The strong failure count in A-STATUS.json counts only regimes failing at least two individual panel ceilings. Baselines measure discrimination. No blind frontier trial has been conducted by Role A.
