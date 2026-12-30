# Round 0 engineering report

## Scope and implementation

This CPU task begins after bulk variant discovery, phasing, mappability filtering and depth normalization. It models a diploid chromosome at 50 kb resolution. Each of 12 regimes contains three independent 144-cell, 1,280-bin panels. That gives 6,635,520 cell-bins per suite. All genomic tracks are synthetic. The test measures assay-scale inference and does not establish clinical performance or reproduce the published patient experiments.

The paper and local repository pass the fit gate. PROVENANCE.md records the pinned revision, preprint and publication distinction, and section-to-file mapping. The in-memory adapter reuses the upstream prep_input_table operations on observed depth and phased pileups. The reference consumes its RDR, folded fraction, major/minor, total and expected arrays. The original pairsum search builds the dosage basis. The infer_ploidy likelihood normalization is batched across those pairs and suppression states. A streamlined version of merge_adjacent_bins publishes the physical partition. Both editable modules have protected prefixes. Only those modules and the verified pipeline are loaded into a separate worker, with the raw signals as input and fixed-format integer runs as output. Truth stays in the parent. The driver uses both submitted stages. The standalone control implements a functioning caller in a sibling directory, passes smoke there and receives zero from the unchanged upstream entry points.

The synthetic homologs support losses, copy-neutral LOH, asymmetric gains, uniparental gains and balanced doubling. Clonal tracts are planted in variable subsets of lineage members, followed by isolated private events. Suppression can cross event boundaries. Unequal homolog dosage changes depth and the conditional allelic fraction together. The simulator samples depth and site counts with common exposure fluctuations, then overdispersed allelic counts. Hidden panels vary coverage, locus drift, missingness, phase noise, amplification dispersion, dropout persistence and event length. In index order, dominant difficulties include persistent suppression, sparse coverage, poor allelic precision, high depth variance, long dropout, short events, missing sites with phase noise, high coverage with allelic noise, very low coverage, strong locus bias, site deserts and compound dropout. Regimes use distinct settings and independent random streams.

The reference estimates cell and locus offsets, combines a shot-noise-adjusted log-depth density with an orientation-marginalized beta-binomial count likelihood, and jointly tracks dosage, event duration and persistent homolog suppression. A second pass conditions the cell-specific transitions and evidence on other lineage members. Constrained posterior decoding enforces the resolution and neutral separation rules. This extends the paper's joint evidence and allele-specific caller to resolve dropout inside fixed bins. No stochastic training, external alignments, GPU or network calls.

## Blind contract and scoring audit

The public contract fixes axis order, dosage order, missing data, local phase, coordinate origins, terminal behavior, supported event geometry, maximal runs, interval matching, equality at 3/5, edge conventions, normalization, zero denominators, all limits and isolation rules. Only one small smoke input is shipped. Whole-panel inference has no causal clock. A private independent set-based audit in audit.py reproduced all five count pairs in 302 comparisons including exact-cutoff, boundary, wrong-state and empty-prediction cases. Both invalid geometry examples were rejected.

The grader tests five pooled errors and 60 per-regime limits. Its event matcher uses the unique predicted interval containing the middle true bin, then checks the exact integer overlap inequality. An overlap above half must contain that bin and cannot match two disjoint events. Each regime contributes raw counts to the pooled denominators. The five worst rates below are the maxima across regimes, taken separately for each metric.

## Execution

Built the specified ARM64 dev tag from the authorized CPU-capable base. check.sh runs fresh disposable Docker containers with two CPUs, 3 GiB RAM, no swap extension and networking off. It mounts each solution and a private test copy read-only. Development starts at seed 397105. Independent validation starts at 87394155, replacing only the suite seed in that copy. Both add the panel index and 100000 per replicate. All chromosome content, technical noise, positions and carrier identities are redrawn. The two final runs per suite use the same frozen implementation. Runtime is measured in the verifier, memory from cgroup memory.peak. No timing-dependent score. Evidence is in the matching *-1.log and *-2.log files. Tests ran by direct Docker invocation. No external model trial or end-to-end Harbor job was run.

## Reproducibility and headroom

| Suite | Repeat | Reward | Seconds | MiB peak | SHA-256 of segment stream |
|---|---|---|---|---|---|
| dev | 1 | 1.0 | 29.09 | 451.8 | `db019a4d8e973aa740e22a5c8e92bbd1b827ba9ea453483b542633dc14a4704b` |
| dev | 2 | 1.0 | 31.20 | 452.3 | `db019a4d8e973aa740e22a5c8e92bbd1b827ba9ea453483b542633dc14a4704b` |
| fresh | 1 | 1.0 | 29.55 | 452.1 | `7dd04d2ef55ffa04593aee44c28aebac6a019401df1458068772a83cbd3f6cfc` |
| fresh | 2 | 1.0 | 32.61 | 451.0 | `7dd04d2ef55ffa04593aee44c28aebac6a019401df1458068772a83cbd3f6cfc` |

The 600 s window is 18.4× the longest measured verification. The smoke passed separately. The integrity, dtype, geometry and partition gates passed in both suites. Structural constraints have zero permitted violations. All 65 numerical checks passed each time. Headroom is 100 × (limit − error) / limit.

| Lock | Metric | Cap | Dev | Margin | Fresh | Margin |
|---|---|---|---|---|---|---|
| pooled | Private miss | 0.278 | 0.22581218 | 18.77% | 0.22646436 | 18.54% |
| pooled | Shared miss | 0.103 | 0.08337613 | 19.05% | 0.08454920 | 17.91% |
| pooled | False discovery | 0.136 | 0.11078867 | 18.54% | 0.11104510 | 18.35% |
| pooled | Altered-bin error | 0.135 | 0.10975702 | 18.70% | 0.10880946 | 19.40% |
| pooled | Breakpoint error | 0.265 | 0.21548367 | 18.69% | 0.21581577 | 18.56% |
| worst | Private miss | 0.335 | 0.27281773 | 18.56% | 0.27796053 | 17.03% |
| worst | Shared miss | 0.145 | 0.11277419 | 22.22% | 0.11456177 | 20.99% |
| worst | False discovery | 0.181 | 0.14897333 | 17.69% | 0.14442576 | 20.21% |
| worst | Altered-bin error | 0.169 | 0.13742279 | 18.68% | 0.13489509 | 20.18% |
| worst | Breakpoint error | 0.304 | 0.24809598 | 18.39% | 0.24726029 | 18.66% |

## Mechanical controls

The static control uses the same calibrated likelihood as the oracle, marginalizes suppression with a fixed prior and projects independent calls to legal run geometry. The strong control also uses the complete, correctly calibrated front end. It adds log odds with bounded outlier influence, state-dependent penalties, exact constrained Viterbi decoding, smoothed leave-one-out lineage support and a second pass with state and edge bonuses. The initial model and four penalty variants were measured on development panels. The selected setting (0.8 deletion penalty, 0.1 extra entry cost, 1.35 peer bonus) balances shared misses and false discoveries. The main difference is its treatment of dropout as a per-bin mixture and event survival via a constant cost beyond minimum duration. It has no access to hidden truth at execution.

| Control | Suite | Reward | Private | Shared | False discovery | Altered bins | Breakpoints | Pooled failures | Regimes with ≥2 breaches |
|---|---|---|---|---|---|---|---|---|---|
| nop | dev | 0.0 | — | — | — | — | — | Missing integration | — |
| standalone_bypass | dev | 0.0 | — | — | — | — | — | Missing integration | — |
| decoupled_or_static | dev | 0.0 | 0.72235225 | 0.69995843 | 0.67706078 | 0.60457856 | 0.61274054 | 5 | 12 |
| strong_competent_baseline | dev | 0.0 | 0.26835368 | 0.14119651 | 0.18052342 | 0.13543163 | 0.28995556 | 4 | 4 |
| strong_competent_baseline | fresh | 0.0 | 0.26996777 | 0.14375640 | 0.18245012 | 0.13559409 | 0.29365263 | 4 | 4 |

All controls failed. The strong control cleared private sensitivity on both suites. It breached false discovery and breakpoint limits together in regimes 7, 9, 10 and 11 on both suites. Regimes 9–11 also missed the shared sensitivity target. The table below uses development rates and zero-based regime numbers.

| Regime | Private | Shared | False discovery | Altered bins | Breakpoints |
|---|---|---|---|---|---|
| 0 | 0.2150660 | 0.0992321 | 0.1475603 | 0.1025827 | 0.2500670 |
| 1 | 0.2125848 | 0.1290714 | 0.1598717 | 0.1133201 | 0.2765732 |
| 2 | 0.2858436 | **0.1522099** | 0.1656404 | 0.1499676 | 0.2662746 |
| 3 | 0.2855325 | **0.1490800** | 0.1398551 | 0.1481424 | 0.2724604 |
| 4 | 0.2212660 | 0.0872905 | **0.2275924** | 0.1036153 | 0.2977393 |
| 5 | 0.3080959 | **0.1858925** | 0.1759125 | 0.1660467 | 0.2865697 |
| 6 | 0.2496696 | 0.1236644 | 0.1454057 | 0.1259795 | 0.2845545 |
| 7 | 0.2950738 | 0.1268174 | **0.2209092** | 0.1466412 | **0.3201567** |
| 8 | 0.2079747 | 0.0817684 | 0.1329465 | 0.1047336 | 0.2647680 |
| 9 | 0.3010400 | **0.1594278** | **0.1931808** | 0.1511266 | **0.3052813** |
| 10 | 0.2925526 | **0.1905546** | **0.1941218** | 0.1595054 | **0.3173329** |
| 11 | 0.3093577 | **0.1659014** | **0.2541779** | 0.1541499 | **0.3347706** |
