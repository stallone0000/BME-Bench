# Round 2 Role A verification

**Ready for B.** Both development and unseen validation passed twice in independent containers. All five negative controls earned 0.0. The slowest full verification was 80.839 s, giving 7.17× headroom against the stricter internal budget. The maximum reference worker peak was 253064 KiB. All 60 development and validation margins fall between 15.092% and 21.852%.

The Round 1 review and the complete Role B report were read before editing. The archived task, prior reports and prior controls remain available. The active package is a single synthetic pedigree analysis. The solver still extends the two installed Python modules in place and returns origin, interval and event probabilities through the original driver.

## What changed

**Physical inheritance.** Separate the flanking crossover map from short non-crossover tracts at core sites. A conversion may start once in a candidate window, commits one child and one parental side for at least two rows and cannot restart after it ends. A simultaneous backbone switch cancels a donor boundary. Noisy flanking comparisons observe pairwise changes in sharing independent of assembly labels. Core SNPs, repeat assignments and transmitted offspring markers see the donor. The phase assays still allow shared endpoints on one side and interleaving across sides.

**Repeat and offspring evidence.** A low-fraction parental candidate may be absent or associated with one of two listed copies. The choice is common to the siblings. Carrier transmissions compete with independent events. The G4 transmission path connects the donor tag, side tag and repeat length. A changed copy can change again, including reversals to its original length. The caller reports the G3 class. Shared orientation, assay offset, dropout, spanning-read selection, low-depth exclusion and motif-specific rates remain in force.

**Scoring.** Each of four cohorts contains 216 chromosomes, split into two equal stresses. The pooled scope and each cohort must pass all six limits. The first two losses evaluate ordered donor pairs and net changes. Four more evaluate signed probabilities, thresholded calls, child-specific per-haplotype rates and the family count for the nominated class. Recurrence error cannot cancel between rows. The grader uses simulated truth only. It checks exact output constraints, including consistency of change and origin probabilities, for every chromosome.

**Grounding.** See PROVENANCE.md for the published text, hashes, source revision and distinction between published mechanisms and engineering choices. The study describes both opposing-homolog tracts and recurrent repeat mutations. The reference uses the original subset and complement encoding, transition distances, marker conversion and both diploid length residual orderings. No identifiers, source links, private data or calibration examples were added to the public environment. The smoke check exercises one three-row family.

## Reference and independent checks

The reference retains the shared parental candidate state while integrating repeat evidence. It couples both sibling subsets, phase endpoint memories, current reversals, two offspring transmissions and six tract states. Its largest joint state has 393,216 entries. One dense float64 transition would consume 1,152 GiB. The solution factors the transitions, collapses inactive tract windows and recomputes blocks of messages for five siblings. At tract boundaries it accounts for the joint probability of a change in backbone and donor status. Event inference projects smoothed mass back onto parental assignments, biases and clone states. The resource bottleneck is a 512 MiB single-worker cap on the CPU-only ARM64 image with a 580 s internal budget and 600 s outer timeout.

In r2/check.py a separate four-row two-child calculation sums whole phase histories and whole conversion patterns. It uses a scalar sorted-assay likelihood, explicit candidate and transmission cases, and a dense joint backbone and offspring transition. It includes overlapping links, a shared endpoint and conversion termination. Maximum errors for origin, change and event were below 2.2 × 10⁻¹⁴. Perfect-label and invalid-probability scorer checks also passed. The parent hashes the driver and both operator prefixes, keeps labels apart from the unprivileged worker and independently rechecks the output constraints. Execution guards cannot establish how much an arbitrary solver relies on a given intermediate value.

## Controls and provenance of the winner

The recorded trial ends in BH6qJ5N. The private reconstruction in r2/recover.py reads its saved command and both subsequent patch calls, including the in-command correction to the orthogonal likelihood. Both logged pre-comment byte counts agree. The final recovered source digests are in r2/recovery.log and r2/controls.sha256. Running that code on the archived Round 1 environment and verifier reproduced the 745 passing checks. The unmodified modules then completed all 864 Round 2 chromosomes through the protected driver. They failed every loss gate.

The stronger control uses the full new repeat likelihood, shared clone, offspring transmission, trace, flanking contrasts, phase links and joint sibling smoother. It computes exact prior donor occupancy at each row from the onset and duration law, then treats occupancy as independent between rows. This reduces the active conversion states from six to three and loses the duration and no-restart information. The separate static control smooths per-side markers and assigns repeats locally. The standalone implementation computes predictions with its own driver and passes smoke before the driver integrity check rejects it. The untouched starter stops at the first missing measurement implementation. Startup failures are fail-closed accounting, not scored predictions.

The strong control passed all 20 repeat-related gates and all 864 per-chromosome constraints. It failed inheritance and change in every cohort and in the pooled set, ten numerical failures. This isolates the effect of losing tract history even when the mutation model is intact. On the pooled set its change RMSE was 0.16035 against a ceiling of 0.1128. The reference achieved 0.09198 on development. The recovered winner's error on this axis was 0.19355 and it also missed all 20 repeat gates.

## Calibration and independent validation

The first two unweighted pilots passed their ceilings but some margins were outside the requested 15–24% interval. They remain in r2/calibration and r2/second. An earlier staging attempt without a calibrated limits file was stopped before any result. The final scoring weights the nominated child's intervals eightfold at either endpoint to emphasize tract localization while retaining all child-sides. The recurrence axis uses the root of the weighted mean squared family error expressed in proportions. These definitions are explicit in the public contract.

The first 168-chromosome weighted holdout passed all gates, but four of its donor margins exceeded 24%. See r2/weighted. To increase independent sampling within the 32 MiB prediction budget, the final design expands each cohort from 168 to 216 chromosomes. The private calibration uses one estimate per independent pilot seed, averaging the weighted runs extendedDev, extendedPilot, weigh2 and weigh3. The first two include 216 chromosomes per cohort. The latter two have 168. The script divides this average loss by 0.805, constrains development headroom to 15.5–23.5% and rounds to four significant digits. The solver and observation law stayed fixed. Controls play no role in fitting the ceilings.

The four pilot seeds in that order are 2685419, 684138717, 486648889 and 1379847323. The expanded suites use 233,202 child rows for development and 232,045 for validation. Prediction files occupy 31,715,472 and 31,558,120 bytes, respectively. The two sets contain 6,911 and 6,896 nominated windows.

The task and score hashes were frozen before generating validation seed 124721259. Development uses seed 2685419. Fresh replay changes only the seed in a temporary copy of the generator inside Docker. The public files, scorer and thresholds are identical. The two repeats for each seed have identical per-panel totals, metrics and case decisions. This is empirical verification on two fixed suites. Other samples can yield different margins.

The private checker recomputed the 30 values per run from per-panel totals using the published denominators. It also checked the exact ceilings, the source digests, worker limits, reward and cohort failures. Separate reduced-suite controls exercised operator replacement and a resident memory breach. Both produced zero. Full input and small-case checks are in r2/check.log.

## Docker receipts

| Docker run | Passed | Failed | Wall s | Worker KiB | Reward |
|---|---:|---:|---:|---:|---:|
| archive | 745 | 0 | 26.275 | 330120 | 1.0 |
| dev1 | 894 | 0 | 80.839 | 253060 | 1.0 |
| dev2 | 894 | 0 | 70.197 | 253064 | 1.0 |
| fresh1 | 894 | 0 | 78.390 | 240552 | 1.0 |
| fresh2 | 894 | 0 | 68.989 | 240552 | 1.0 |
| r1_winner | 864 | 30 | 32.693 | 328084 | 0.0 |
| strong_competent_baseline | 884 | 10 | 59.204 | 205612 | 0.0 |
| decoupled_or_static | 864 | 30 | 8.920 | 46936 | 0.0 |
| standalone_bypass | 0 | 894 | 0.152 | — | 0.0 |
| nop | 0 | 894 | 2.091 | 27668 | 0.0 |

The runs used the native ARM64 compbio base, no network, two CPUs and 4 GiB. Only the verifier wall time is shown. Separate image build, solution installation and smoke are excluded. The archive row uses the archived build and scorer. Logs show startup errors for the two structural controls. The other three completed all 864 panels. All Docker runs used automatic removal. The task tag was removed after verification.

## Hidden cohort and pooled losses

Each margin is 100 × (ceiling − measured loss) / ceiling. Display rounding has no role in reward. The strong and R1 columns show development results.

| Scope | Loss | Ceiling | Dev | Fresh | Dev room | Fresh room | Strong | R1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tracts | inheritance | 0.1585 | 0.12800169 | 0.12419129 | 19.24% | 21.65% | 0.22811402 | 0.30858560 |
| Tracts | change | 0.1014 | 0.08302141 | 0.08173133 | 18.12% | 19.40% | 0.15605324 | 0.17526096 |
| Tracts | event | 0.1043 | 0.08444644 | 0.08468400 | 19.04% | 18.81% | 0.08730975 | 0.17079576 |
| Tracts | call | 0.07298 | 0.05926824 | 0.05939748 | 18.79% | 18.61% | 0.06177455 | 0.12441194 |
| Tracts | rate | 0.02376 | 0.01956315 | 0.01907091 | 17.66% | 19.74% | 0.01998092 | 0.03835297 |
| Tracts | recurrence | 0.114 | 0.09148203 | 0.09391938 | 19.75% | 17.61% | 0.09376668 | 0.18033778 |
| Phase | inheritance | 0.1793 | 0.14560878 | 0.14528059 | 18.79% | 18.97% | 0.22753823 | 0.38181458 |
| Phase | change | 0.1074 | 0.08932678 | 0.09119098 | 16.83% | 15.09% | 0.15223178 | 0.18855185 |
| Phase | event | 0.09999 | 0.08070017 | 0.08234671 | 19.29% | 17.65% | 0.08270080 | 0.16666621 |
| Phase | call | 0.07075 | 0.05680924 | 0.05928002 | 19.70% | 16.21% | 0.05803072 | 0.12109229 |
| Phase | rate | 0.02356 | 0.01937786 | 0.01957013 | 17.75% | 16.93% | 0.01955272 | 0.03745199 |
| Phase | recurrence | 0.1129 | 0.08966916 | 0.08927117 | 20.58% | 20.93% | 0.09104400 | 0.17922094 |
| Recurrence | inheritance | 0.188 | 0.14940019 | 0.15463408 | 20.53% | 17.75% | 0.24625121 | 0.36665834 |
| Recurrence | change | 0.1227 | 0.09835326 | 0.09882932 | 19.84% | 19.45% | 0.16817949 | 0.20821376 |
| Recurrence | event | 0.1144 | 0.09267043 | 0.09089430 | 18.99% | 20.55% | 0.09543931 | 0.21436362 |
| Recurrence | call | 0.0817 | 0.06590281 | 0.06492895 | 19.34% | 20.53% | 0.06849936 | 0.15760623 |
| Recurrence | rate | 0.02495 | 0.02025201 | 0.01949789 | 18.83% | 21.85% | 0.02048207 | 0.04682033 |
| Recurrence | recurrence | 0.125 | 0.10183421 | 0.09849501 | 18.53% | 21.20% | 0.10378851 | 0.21349312 |
| Validation | inheritance | 0.1877 | 0.15657243 | 0.15597923 | 16.58% | 16.90% | 0.24484180 | 0.35459349 |
| Validation | change | 0.1195 | 0.09732639 | 0.09848523 | 18.56% | 17.59% | 0.16484419 | 0.20246227 |
| Validation | event | 0.1267 | 0.10183788 | 0.10265738 | 19.62% | 18.98% | 0.10400982 | 0.19889742 |
| Validation | call | 0.08898 | 0.07200765 | 0.07204442 | 19.07% | 19.03% | 0.07335883 | 0.14291357 |
| Validation | rate | 0.02624 | 0.02151993 | 0.02134756 | 17.99% | 18.64% | 0.02172085 | 0.04342817 |
| Validation | recurrence | 0.1288 | 0.10385663 | 0.10509861 | 19.37% | 18.40% | 0.10501630 | 0.19695250 |
| Pooled | inheritance | 0.1783 | 0.14481612 | 0.14507345 | 18.78% | 18.64% | 0.23662532 | 0.35273582 |
| Pooled | change | 0.1128 | 0.09197778 | 0.09256162 | 18.46% | 17.94% | 0.16034731 | 0.19355066 |
| Pooled | event | 0.1114 | 0.08989426 | 0.09015123 | 19.30% | 19.07% | 0.09234690 | 0.18766756 |
| Pooled | call | 0.0786 | 0.06348296 | 0.06391843 | 19.23% | 18.68% | 0.06540434 | 0.13650051 |
| Pooled | rate | 0.02465 | 0.02019320 | 0.01988880 | 18.08% | 19.32% | 0.02044810 | 0.04168689 |
| Pooled | recurrence | 0.1204 | 0.09689799 | 0.09688313 | 19.52% | 19.53% | 0.09858253 | 0.19300720 |

## Reproduction

From the repository root, run the following commands. The Docker replay regenerates logs and removes the task tag on exit. The second command checks stored receipts without Docker. The archived and active files are separate. Role B can start from the nine public digests in PUBLIC-HANDOFF.md. This round was verified directly in Docker. The earlier Harbor report belongs to the archived task.

```bash
r=authoring/bme-130-nature-human-de-novo-mutation-rate/r2
bash "$r/reproduce.sh"
python3 "$r/verify.py"
```
