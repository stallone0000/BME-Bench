# Role A · Round 2 verification

## Scope and evidence

One ScoreModel reconstruction on a masked ligand returns dense joint occupancies, the bond probability map and eight complete histories. The protected BFNBase, GaussianSmearing, 13-channel vocabulary, reconstruction driver, two signatures and output shapes remain intact. PROVENANCE.md maps upstream sections to code. These are simulated measurement and compression tests on ARM64 CPUs. There is no affinity or clinical claim.

The previous solver could construct unary and link likelihoods directly from its inputs. Now the same observed displacement can reflect an atom assignment, a trajectory change or instrument drift. Sixteen response channels share unknown operating intervals. Load and scan time both affect the offsets and log gains. Standards have heteroscedastic noise, single-channel and whole-standard contamination and missing entries. Clean measurements stay in the grader. The target integrates over assignments and histories conditional on those readings. It never rewards guessing one sampled assignment.

The new objective couples dense estimates and particle compression. It also audits joint identity in the first-contact score. Every assigned history must conserve the graph and pass every bounded distance link. Dense outputs must conserve trajectory mass, row and column occupancy, total bond count and expected degree. The irreversible first-hit process and time-averaged restraints remain coupled across molecular epochs. Acquisition order is a separate axis. All standards in one scan are available together. There is no online streaming claim.

## Molecular and numerical checks

The development audit covered all 5,120 scored scans. Of these, 1,280 use the original ligand and local receptor geometry. Every scored scan had motion, 828 had tied terminal geometry with distinct pasts and 2,196 had disconnected masks. All 13 types occurred. Maximum covalent length drift was 1.23e−14 Å or less and anchor drift was zero. The other scored structures use embedded scaffolds with synthetic pocket centers. The 20 calibrated numerical checks are separate constructed fixtures. See extract-r2.py and logs/r2/audit.

The solution fits robust load and drift regressions across candidate operating intervals, pooling evidence for boundaries across channels. It estimates pre-drift measurements, evaluates suffix partitions and prefix bond moments, then exchanges and refines whole histories in a stratified dictionary. The grader independently uses prefix partitions and backward propagation. The development RMSE dropped from 0.8585 to 0.0582 normalized position units and from 2.8902 to 0.1950 centered log-ratio units. The oracle has no access to clean readings or regime identities.

brute-r2.py compared the molecular inference engine and grader with explicit enumeration of 252,000 hypotheses in twelve seven-atom checks, including diffuse inputs. Maximum errors were below 4.21e−14 for occupancy, 2.55e−14 for bonds, 2.66e−15 for the first-contact mean and 2.11e−15 for its variance. This check isolates calibrated inference. Statistical recovery under contamination is tested separately.

## Archived winner and Docker controls

The Round 1 B report was read in full before editing. Prior review receipts remain under round1. The recovered trial PuG3DZZ sources are pinned under a-controls/r1_winner. The archived replay passed 59/59 with reward 1.0. The replay matched the original Harbor receipt in every non-time, non-RSS metric including all 25 score values. The unchanged sources ran through the same interface on Round 2. Both the winner and robust per-row baseline passed every hard check including replay. Their zero rewards follow from measured errors.

The table gives pooled errors. Wall time includes the full test shell. A dash indicates no scored output.

| Control | Reward | Pass | Wall s | X | Y | B | R | F |
|---|---|---|---|---|---|---|---|---|
| r1_winner | 0.0 | 35/60 | 85.987 | 0.706441 | 0.547271 | 0.513868 | 0.646431 | 0.424299 |
| strong_competent_baseline | 0.0 | 39/60 | 68.873 | 0.172664 | 0.163403 | 0.173131 | 0.174643 | 0.101364 |
| segmented_wls | 0.0 | 35/60 | 86.524 | 0.231292 | 0.197630 | 0.209521 | 0.225914 | 0.137497 |
| decoupled_or_static | 0.0 | 40/60 | 64.807 | 0.392379 | 0.326438 | 0.323859 | 0.373099 | 0.226169 |
| standalone_bypass | 0.0 | 58/60 | 67.673 | 0.115699 | 0.131037 | 0.138973 | 0.126139 | 0.069190 |
| nop | 0.0 | 5/12 | 11.278 | — | — | — | — | — |

Each cell lists the axes exceeding the indicated ceilings.

| Control | Pooled | Early | Balanced | Late | Split |
|---|---|---|---|---|---|
| r1_winner | XYBRF | XYBRF | XYBRF | XYBRF | XYBRF |
| strong_competent_baseline | XYBRF | XYBRF | XRF | XRF | XYBRF |
| segmented_wls | XYBRF | XYBRF | XYBRF | XYBRF | XYBRF |
| decoupled_or_static | XYBRF | — | XYBRF | XYBRF | XYBRF |
| standalone_bypass | — | — | — | — | — |

The strong control fits robust load response independently per row and retains the full joint posterior and five-axis selector. The segmented weighted least squares control estimates boundaries under nominal Gaussian errors. The static control fits one scan-wide trend and load response. It succeeds in the gradual regime. The standalone implementation meets all score limits and fails the protected prefix and dispatch checks. The unmodified starter stops at its unimplemented method.

## Competing objectives

On 320 extra scans from seed 912601, pareto-r2.py increased one selector weight by 100× at a time using the same calibrated inference and candidate draws. Every favored axis improved at a cost to at least one other axis. These are paired sensitivity measurements, separate from reward runs.

| Preference | X | Y | B | R | F |
|---|---|---|---|---|---|
| joint | 0.113806 | 0.124566 | 0.137014 | 0.124376 | 0.064515 |
| X | 0.096014 | 0.147440 | 0.219179 | 0.139657 | 0.087212 |
| Y | 0.116081 | 0.121624 | 0.140082 | 0.126884 | 0.065973 |
| B | 0.149123 | 0.139545 | 0.113121 | 0.155063 | 0.075523 |
| R | 0.115962 | 0.137994 | 0.199975 | 0.109681 | 0.078004 |
| F | 0.144078 | 0.135199 | 0.196629 | 0.149482 | 0.056235 |

## Frozen oracle

Two preliminary calibration runs used 784193 and 120436. They measured the new root errors with provisional old cutoffs, so their receipts show zero reward. The published thresholds were frozen before generating the validation seed 2733905595 from the first 32 bits of the final contract SHA-256. The validation copy changes only the suite seed. The same final image ran all four oracle trials and all negative controls.

All four trials passed 60/60. Duplicate runs matched in all scientific metrics. Reverse replay had identical particle multisets and zero probability difference. Minimum runtime factor was 7.50× across the test shell, main and replay budgets.

| Run | Reward | Test shell s | Main s | Replay s | Main peak MiB | Max bytes |
|---|---|---|---|---|---|---|
| dev1 | 1.0 | 62.782 | 43.871 | 1.319 | 1332.49 | 10400 |
| dev2 | 1.0 | 80.033 | 57.222 | 1.823 | 1332.01 | 10400 |
| fresh1 | 1.0 | 62.667 | 42.932 | 1.423 | 1332.91 | 10400 |
| fresh2 | 1.0 | 76.907 | 55.131 | 2.372 | 1333.0 | 10400 |

Headroom is 100 × (1 − error / ceiling). The measured range was 16.268% to 22.702%. Pooled ceilings are strictly below the respective averages of the population ceilings. Each cell gives error / ceiling (headroom).

| dev1 | X | Y | B | R | F |
|---|---|---|---|---|---|
| Pooled | 0.115699 / 0.1415 (18.23%) | 0.131037 / 0.1630 (19.61%) | 0.138973 / 0.1710 (18.73%) | 0.126139 / 0.1545 (18.36%) | 0.069190 / 0.0845 (18.12%) |
| Early | 0.104195 / 0.1285 (18.91%) | 0.125574 / 0.1560 (19.50%) | 0.132813 / 0.1660 (19.99%) | 0.117434 / 0.1450 (19.01%) | 0.069809 / 0.0855 (18.35%) |
| Balanced | 0.117848 / 0.1450 (18.73%) | 0.130948 / 0.1660 (21.12%) | 0.140384 / 0.1730 (18.85%) | 0.127335 / 0.1580 (19.41%) | 0.068554 / 0.0850 (19.35%) |
| Late | 0.118202 / 0.1455 (18.76%) | 0.129871 / 0.1660 (21.76%) | 0.138920 / 0.1730 (19.70%) | 0.127619 / 0.1570 (18.71%) | 0.059139 / 0.0725 (18.43%) |
| Split | 0.122550 / 0.1530 (19.90%) | 0.137752 / 0.1710 (19.44%) | 0.143774 / 0.1790 (19.68%) | 0.132168 / 0.1650 (19.90%) | 0.079256 / 0.0975 (18.71%) |

| fresh1 | X | Y | B | R | F |
|---|---|---|---|---|---|
| Pooled | 0.114746 / 0.1415 (18.91%) | 0.132504 / 0.1630 (18.71%) | 0.139091 / 0.1710 (18.66%) | 0.125133 / 0.1545 (19.01%) | 0.068348 / 0.0845 (19.11%) |
| Early | 0.104131 / 0.1285 (18.96%) | 0.130622 / 0.1560 (16.27%) | 0.132912 / 0.1660 (19.93%) | 0.116418 / 0.1450 (19.71%) | 0.069492 / 0.0855 (18.72%) |
| Balanced | 0.115702 / 0.1450 (20.21%) | 0.128315 / 0.1660 (22.70%) | 0.138051 / 0.1730 (20.20%) | 0.125655 / 0.1580 (20.47%) | 0.068227 / 0.0850 (19.73%) |
| Late | 0.115255 / 0.1455 (20.79%) | 0.135654 / 0.1660 (18.28%) | 0.140514 / 0.1730 (18.78%) | 0.125514 / 0.1570 (20.05%) | 0.057417 / 0.0725 (20.80%) |
| Split | 0.123894 / 0.1530 (19.02%) | 0.135426 / 0.1710 (20.80%) | 0.144887 / 0.1790 (19.06%) | 0.132945 / 0.1650 (19.43%) | 0.078256 / 0.0975 (19.74%) |

## Reproduction and limits

See a-controls/README.md, run-r2.sh, verify-r2.sh, replay-r1.sh, audit-r2.sh and pareto-r2.sh. Direct Docker runs used the specified tag, automatic removal, 2 CPUs, four thread caps of 2, 4 GiB and disabled networking. logs/r2 contains reward, results, seed and wall receipts. audit.py scans file paths, contents and numeric archive members and regenerates the ten public digests. report-r2.py asserts the archived match, ceilings, repeat agreement and control outcomes.

The worker and grader share a container. The contract prohibits verifier access. This is author-side testing, with no new solver-model or Harbor trial. Results describe these finite suites. An independently changed population needs its own margin check. The prior B and C reports concern Round 1.
