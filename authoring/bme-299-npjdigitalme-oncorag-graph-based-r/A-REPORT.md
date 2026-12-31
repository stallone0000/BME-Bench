# Role A verification

## Scope and execution path

This benchmark extends the clinical graph context retriever at the boundary before language generation. It exercises typed two-hop expansion and graph diffusion on annotated synthetic pathology sentences with noisy accession links. Biological attribution is an added inverse problem. There is no direct claim of clinical validity or replication of the language model, laboratory process or original cohort performance. See PROVENANCE.md for the exact scope, licensing and citation.

Each suite covers 6,144 synthetic oncology charts with 245,760 report links and 491,520 possible evidence releases. A chart contains five registered related tumor blocks, eight shuffled paired molecular report batches and 14 ancillary loci. Low-pass read counts incorporate shared ancestry, regional variants, purity uncertainty, subclonal fractions, dropout and batch-dependent substitution noise. The bilingual mentions include explicit negatives, uncertain variants, unreported results, relatives and hypothetical claims. Hidden batch permutations and generated source IDs supply exact truth independently of the reference. No learned checkpoints or real patient data are used.

The source audit in source-check.log confirms identical syntax trees for three upstream structural retrieval functions and both numerical graph kernels. The license matches byte for byte. The trusted graph adapter creates date, note, entity, co-occurrence and sentence edges. The structural retriever supplies candidates. The upstream cosine graph and residual propagation produce accession affinity. A separate worker invokes the submitted extension in the vendored class. The driver retains the truth and validates actual source IDs, report ownership, eligibility and link probabilities before computing any scores. A disconnected module cannot replace the invoked method. The additional affinity ablation below tests the quantitative dependence on graph information.

The reference estimates shared versus private marker likelihoods under competing allele states. It combines robust date alignment and diffused accession evidence with a leave-one-batch-out iteration on latent tissue states. Exact marginals over within-batch permutations enforce simultaneous ownership. A final assignment with selective evidence release trades missing support against incorrect citations. Results depend on measured data, with no regime names, seeds, stored labels or case IDs in the solution.

## Dual lock

Each loss uses its own summed numerator and denominator. The adjusted worst loss is the maximum of the 12 individual rates after the published allowance for reduced molecular identifiability. The three affected regimes are low_fraction, archival and near_clones. Their reduced information comes from dilution, background damage or shared ancestry. Pooled errors remain unadjusted. Headroom is 100 × (limit − loss) / limit. The table reports both runs of each suite since they matched at every logged precision.

| Gate | Loss | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | Link Brier | 0.162 | 0.12961653 | 19.99% | 0.13244297 | 18.25% |
| pooled | Finding miss | 0.156 | 0.12521965 | 19.73% | 0.12627722 | 19.05% |
| pooled | Negative miss | 0.155 | 0.12379097 | 20.13% | 0.12797615 | 17.43% |
| pooled | False attribution | 0.072 | 0.05753415 | 20.09% | 0.05884120 | 18.28% |
| pooled | Unsupported release | 0.049 | 0.03931075 | 19.77% | 0.04024102 | 17.88% |
| worst | Link Brier | 0.182 | 0.14015664 | 22.99% | 0.15288609 | 16.00% |
| worst | Finding miss | 0.171 | 0.13673293 | 20.04% | 0.13394161 | 21.67% |
| worst | Negative miss | 0.175 | 0.14085301 | 19.51% | 0.13766204 | 21.34% |
| worst | False attribution | 0.088 | 0.06804176 | 22.68% | 0.07427397 | 15.60% |
| worst | Unsupported release | 0.069 | 0.05330436 | 22.75% | 0.05804249 | 15.88% |

Discrete gates have zero violation tolerance. Both reference runs on each suite passed dimensions, finite range, row and column normalization, integer evidence, correct analyte, context exclusions, single-report attribution and no reused reports. No numeric headroom applies to Boolean rules. A separate audit established zero loss for perfect attribution across 12 other charts, complete eligible retrieval and rejection of 132 malformed or unsafe results.

## Docker controls

All submissions pass the interface smoke. The disconnected control places the full reference in a separate module, runs its own smoke and leaves the invoked class untouched. The static control uses date, context and purity-adjusted molecular distances with independent batch assignment. The strong control uses variance-stabilized profiles, coverage weighting, robust lag correction, exact permutation marginals, eight leave-batch-out soft centroid updates, global assignment and evidence abstention. A separate pilot compared distance weights 0.52, 0.86 and 1.14. The strongest Brier setting, 0.86, was retained. The extra ablation uses the reference without the accession graph channel.

| Submission | Reward | Brier | Finding miss | Negative miss | False attribution | Unsupported | Regimes failing ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 0.8 | 1.0 | 1.0 | 0.0 | 0.0 | 12 |
| standalone_bypass | 0.0 | 0.8 | 1.0 | 1.0 | 0.0 | 0.0 | 12 |
| decoupled_or_static | 0.0 | 0.44096043 | 0.36140606 | 0.36059783 | 0.23903259 | 0.14944493 | 12 |
| strong_competent_baseline | 0.0 | 0.17569652 | 0.16531247 | 0.16398839 | 0.08169361 | 0.05495616 | 5 |
| no_affinity | 0.0 | 0.30587169 | 0.32768875 | 0.32936697 | 0.11934511 | 0.06790636 | 11 |

### Strong baseline by regime, raw losses

| Regime | Brier | Finding miss | Negative miss | False attribution | Unsupported | Failed limits |
|---|---:|---:|---:|---:|---:|---|
| core_biopsy | 0.1765388 | 0.1733786 | 0.1778905 | 0.0761617 | 0.0532334 | Finding miss, Negative miss |
| low_fraction | 0.1948887 | 0.1877876 | 0.1974855 | 0.0835977 | 0.0541176 | None |
| archival | 0.136768 | 0.1244015 | 0.1221334 | 0.0650134 | 0.0435772 | None |
| near_clones | 0.1625391 | 0.1545702 | 0.1592547 | 0.0755278 | 0.0528376 | None |
| panel_dropout | 0.1767721 | 0.1660065 | 0.1586411 | 0.0849409 | 0.0568891 | None |
| pooled_dates | 0.1463475 | 0.1266898 | 0.1305602 | 0.07064 | 0.0535595 | None |
| header_loss | 0.1886684 | 0.1756817 | 0.1665012 | 0.0922354 | 0.0667574 | Link Brier, Finding miss, False attribution |
| label_collision | 0.1933891 | 0.1678777 | 0.1630599 | 0.0975021 | 0.0729899 | Link Brier, False attribution, Unsupported release |
| small_aliquots | 0.1852271 | 0.1886775 | 0.1880687 | 0.0786074 | 0.0474867 | Link Brier, Finding miss, Negative miss |
| mixed_purity | 0.1841904 | 0.1792567 | 0.1750902 | 0.0824898 | 0.0594532 | Link Brier, Finding miss, Negative miss |
| incomplete | 0.1801696 | 0.1760116 | 0.1655891 | 0.086634 | 0.049508 | Finding miss |
| referral_delay | 0.1828592 | 0.1649883 | 0.1629038 | 0.0869658 | 0.0595827 | Link Brier |

## Reproduction

The private run script uses a clean network-disabled ARM64 CPU container, two CPUs, all four thread caps at two, no swap beyond the 3 GiB memory limit and automatic cleanup. Dev uses seed 92714813 through tests/test.sh. Independent uses seed 46573158 through the same verify.run function with only its seed overridden. Each starts a separate container and applies the same solve.sh. The 600 s Harbor timeout is independent of scoring. Calibration used separate pilot streams, including 619485033. The final change raised the adjusted unsupported-release ceiling from 0.065 to 0.069 to stabilize its margin. The final reference was run twice per suite with fixed thresholds, including a new seed after calibration. The final logs below record the verifier time and cgroup peak across the full container including startup and smoke.

| Log stem | Reward | Seconds | Peak MiB | Timeout multiple |
|---|---:|---:|---:|---:|
| repeat1 | 1.0 | 54.564 | 77.0 | 11.0× |
| repeat2 | 1.0 | 51.365 | 78.8 | 11.7× |
| blind1 | 1.0 | 54.97 | 75.9 | 10.9× |
| blind2 | 1.0 | 53.83 | 76.0 | 11.1× |
| final-nop | 0.0 | 39.685 | 53.3 | 15.1× |
| final-standalone_bypass | 0.0 | 36.567 | 58.6 | 16.4× |
| final-decoupled_or_static | 0.0 | 45.64 | 77.9 | 13.1× |
| final-strong_competent_baseline | 0.0 | 54.033 | 77.2 | 11.1× |
| no_affinity | 0.0 | 44.828 | 76.8 | 13.4× |
