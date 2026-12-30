# Round 1 matched review under delayed ascertainment

## Biomedical scope

The upstream boundary remains the four patient bags in the supplied PyTorch mixed-attention network. The 11 baseline clinical variables, 128 CT descriptors, 768 slide features and four genomic indicators follow the ordering and masking conventions of the upstream sensitivity pipeline. See PROVENANCE.md for the paper and code crosswalk. The reader design, data cuts, generated outcomes, synthetic weights, scores and limits are benchmark choices. They do not estimate clinical effects or validate treatment use.

Each release contains two historical snapshots. Some CT, pathology and sequencing results arrive late. The earlier cut also administratively censors outcomes. As risk sets mature, even a patient with unchanged follow-up can have a different survival score. Two arms matched on final records alone can give readers unequal exposure to pending tests and material revisions.

Each of 72 studies has four irreversible releases of 256 matched pairs. The same frozen model within each study preserves the meaning of its latent coordinates. New patients enter every release. Only the independently recomputed signed imbalance passes to the next allocation. The original method signatures still work. A model attribute supplies context. The public smoke only checks shapes and types on a tiny single release.

## Private verification

Six regimes rotate four profiles each, varying centers, follow-up, access, acquisition, case mix and leverage. Both cuts have the same row order and matching. Within each final mask, lots of two share test turnaround. Every one of the 27 availability histories thus has even multiplicity. Directing edges between history labels along closed trails proves feasibility without breaking any pair. An invalid assignment ends that study. Other studies still run.

The independent reference uses explicit risk matrices, six test orders, least squares and raw signed differences. Hooks cover 14 submodules per cut. Probes cover component perturbations, landmark ties, no deaths, recorded zeros, hazard shifts and rank deficiency. The verifier hashes frozen source, checks tensor and state preservation and repeats an allocation with carry. It generates each wave only upon reaching that wave. It shares a Python process with the candidate. The contract prohibits reading hidden files or caller state. This setup does not isolate malicious process introspection.

For each clinical block the worse of final and revision squared imbalances contributes to the pooled score. Every prefix matters. The per-regime gate uses the upper half of coupled release costs. Good performance elsewhere cannot cancel that gate. The runner caps all four thread variables at two and the verifier uses one PyTorch intra-op thread to reduce dispatch overhead.

## Oracle and discrimination

The oracle computes grouped risk-set moments and marginal test contributions. It projects 96 paired differences off history incidence and applies the specified information floors. It uses 0.85(C + L)² + 0.15L² = (L + 0.85C)² + 0.1275C² to update flip costs with a Gram matrix. Annealing temporarily relaxes counts, followed by repairs on directed paths between excess and deficit vertices. The final search checks conserving changes of up to four pairs, verifying counts after hashing. Only feasible assignments compete on the peak-sensitive two-channel objective. The oracle has no generator or grading seed access.

The strong control shares the audit, scaling, carry, Gram costs, ranking and final exchange search. From each of 32 Eulerian starts it samples 6,000 directed walks, descends on cycle gains and polishes short exchanges. The static control optimizes both channels independently by batch. The functional bypass uses actual state dictionary weights and the same allocator while skipping module hooks. Nop retains the starter.

## Evidence and reproducibility

The independent archived solver trace was replayed from the original starter. The first partial reconstructions retained an experimental change that the solver had restored from backup. Those runs were stopped and excluded. The corrected replay in verify_recovery.py checks the command text against the logged shell commands, honors the restore and reproduces the three source files in a-controls/r0_winner byte for byte. The final sizes agree with item 74 of the trial log. Only the original compilation is needed. The final test invokes the original two methods without a compatibility adapter.

The first uniform RMS pilot admitted the 32-start control. We retained that control, improved the optimizer's cooling and restart policy and used mean squared discrepancy, the same units as the earlier single-cut task. We expanded to 12 studies per regime to reduce sampling variance. With uniform safety limits a secondary calibration suite (137587990) passed but individual margins ranged from 12.63% to 26.16%. The final published limits distinguish the acquisition and restricted-access regimes. These caps address different case mixes and effective numbers of active histories. The oracle has no regime label or numerical thresholds. Calibration files, including partial runs, are separate from the evidence below.

The frozen task hashes are in r1-logs/frozen.sha256. The development master seed is 37162819. The separate validation seed 286551888 was drawn after freezing the task. Only the generator's master seed changes, as verified by report.py. The edge probes are fixed. For each seed both cold runs matched on all scores and on a SHA-256 digest over every graded candidate audit and assignment. The four positive runs each evaluated 288 releases, 147,456 patients and 14,155,776 audit values. The maximum absolute audit error across these runs was 3.11e-15.

| Docker run | Reward | Checks passed | Test wall s | Peak RSS GiB | Failed safety regimes |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev1 | 1.0 | 70/70 | 88.616 | 0.5945 | 0 |
| dev2 | 1.0 | 70/70 | 54.900 | 0.5942 | 0 |
| fresh1 | 1.0 | 70/70 | 89.560 | 0.5949 | 0 |
| fresh2 | 1.0 | 70/70 | 75.467 | 0.5952 | 0 |
| r0_winner | 0.0 | 35/42 | 102.843 | 0.5902 | infeasible |
| strong_competent_baseline | 0.0 | 42/70 | 83.297 | 0.5935 | 6 |
| decoupled_or_static | 0.0 | 42/70 | 94.792 | 0.5931 | 6 |
| standalone_bypass | 0.0 | 56/70 | 89.806 | 0.5907 | 0 |
| nop | 0.0 | 13/42 | 9.423 | 0.5894 | infeasible |

The winner passed every graded model hook and audit, with maximum error 1.12e-15. It preserved the eight final masks on all 72 first releases and failed joint history conservation on all 72. Those studies could not advance. Continuous scores are unavailable for this control and for nop. The strong baseline and static control passed the graded audits and exact conservation. The strong baseline failed 6 safety regimes. The functional bypass passed both continuous gates and failed execution hooks on all 576 graded calls.

## Pooled results

| Method | Endpoint calibration | Survival | Cross-modal error | Optional tests |
| --- | ---: | ---: | ---: | ---: |
| dev1 | 0.055031 | 0.056950 | 0.058566 | 0.062028 |
| fresh1 | 0.055991 | 0.054845 | 0.060688 | 0.060024 |
| strong_competent_baseline | 0.070870 | 0.074864 | 0.077414 | 0.076084 |
| decoupled_or_static | 0.118334 | 0.114494 | 0.121961 | 0.128074 |
| standalone_bypass | 0.055031 | 0.056950 | 0.058566 | 0.062028 |

The static control changes only the use of prior carry. Every comparison uses the same development patients and frozen weights except the held-out validation run. The bypass recomputes the exact audit with functional operations. This isolates the effect of enforcing actual use of the supplied network.

## Continuous headroom

Each entry below is 100 × (1 − score / ceiling) in percent. The table includes every regime separately. The raw scores, limits, failures, digests and timings can be checked in the individual r1-logs files. Both suites together span 16.040% to 22.239%. Wall time includes Python startup and the whole test script. The slowest positive run leaves 6.25× against 560 s and 6.70× against 600 s.

| Suite and scope | Endpoint calibration | Survival | Cross-modal error | Optional tests |
| --- | ---: | ---: | ---: | ---: |
| Development pooled | 19.66 | 19.22 | 20.86 | 18.38 |
| Development R1 | 16.56 | 17.36 | 17.87 | 16.21 |
| Development R2 | 20.19 | 21.14 | 20.38 | 19.30 |
| Development R3 | 19.69 | 20.37 | 18.32 | 18.53 |
| Development R4 | 21.98 | 20.64 | 20.86 | 18.82 |
| Development R5 | 21.91 | 21.29 | 22.01 | 20.46 |
| Development R6 | 17.55 | 18.88 | 19.61 | 18.47 |
| Validation pooled | 18.26 | 22.21 | 17.99 | 21.02 |
| Validation R1 | 20.63 | 21.30 | 20.94 | 22.20 |
| Validation R2 | 20.84 | 22.24 | 21.13 | 20.85 |
| Validation R3 | 20.66 | 21.13 | 19.24 | 19.18 |
| Validation R4 | 19.88 | 20.22 | 18.12 | 19.23 |
| Validation R5 | 21.38 | 22.11 | 20.55 | 20.67 |
| Validation R6 | 16.04 | 18.62 | 19.14 | 19.02 |

## Recheck

From this directory run python3 verify_recovery.py and python3 handoff.py. Build the environment with the exact tag in run.sh. Run ./run.sh dev1 dev2 fresh1 fresh2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop. The harness uses disposable network-disabled containers with two CPUs, the four required two-thread environment caps and a 3 GiB memory cap. Run python3 check_round.py to verify the saved evidence. It independently parses the public table, checks all 28 decisions for every feasible run and reconciles the pooled scores against the regime summaries. Remove the task image after testing. This is direct ARM64 Docker verification. Independent Role B verification remains pending.
