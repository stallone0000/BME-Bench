# Role A engineering report · Round 1

## Decision

The reference passed all 54 checks on four 36-subject suites. These comprised development, two recalibration suites and one previously unseen validation cohort. A second Docker run for each of development and fresh validation reproduced the complete subject scores exactly. All 6 negative controls failed. Continuous headroom spans 15.96% to 22.54%. The slowest oracle verification had 7.70× wall-clock margin under the 600 s limit. The archived B and C reports belong to Round 0. I read the B report before editing. The new checks reuse and extend the prior test harness. This is Role A self-verification, pending independent Role B review.

## Biomedical system and scope

The three in-place methods still feed the unchanged four-level image conditioning branch. The upstream checkout at 53bc5dbad9313717320452b6b6d0e43656e4f903 supplies BrainMoEMulti, the subject projection, residual mixers, expert-choice routing, time and latent-query attention, and the Gaussian visual-space kernel. PROVENANCE.md records the source lines and adaptations. All four frozen Python modules have their archived starter hashes. This offline engineering phantom uses synthetic parameters and data. It measures recovery and propagation into a fixed model. It does not establish clinical performance or replicate pretrained reconstruction scores.

* Each voxel has two signed sensitivities. A 72-event localizer constrains these while its own response depends nonlinearly on all earlier drives. In three independently ordered 48-event runs each identity has one field and three different histories. An error before an epoch switch can suppress subsequent events even across censored observations. The three vascular response classes integrate the adapted amplitudes.
* An independent acquisition clock selects one of two navigator trajectories in each segment. Each readout conserves the summed signal across paired planes. Near half mixing, the tissue difference becomes weakly observed. The mixed signal includes old response tails. Drift, correlated physiology, thermal noise and unmarked 24-voxel faults enter after mixing. Tissue BOLD is evaluated before mixing, even at damaged slabs. Navigator labels are latent nuisance variables.
* The six error axes cover tuning, field, spatial differences, adaptation, tissue BOLD and frozen conditioning. Gains that compensate for poor calibration can lower observed residuals and still distort state and tissue signal. Shrinking fields toward their prior can remove edges and change expert selection. Each subject also requires exact tracker offsets. Both pooled and maximum regime limits apply. Resource gates include the actual two-core Docker budget, the 3072 MiB summed peak RSS check and per-call deadlines. There is no online information restriction.
* The scorer holds truth in the parent, uses independent frozen code, checks syntax and probe state, hashes inputs, tests recovery under map reversal, and replays the first subject after the others. The parent parses bounded JSON metadata and typed array bytes from the worker. The shared root container assumes cooperative code. No claim of process-level security isolation is made.

## Evidence of replay

The original winning job ended in 1798612418, trial rVrnb9X. I reconstructed the edits from its recorded trajectory in a-controls/r0_winner. The archived verifier returned 1.0 and all 24 subject records and regime means match the saved Harbor results exactly. The same three installed source files, including fmri_recovery.py with SHA-256 cf7fcc112cc97873a5d286ed1d41b780be7e15295ce2f10ea0bec4eafd69b94e, were graded on Round 1. They passed the interface, frozen graph and determinism checks and returned all 36 sets of scores. The old linear GLS treats each event as independent of its history and assumes the tissue index is also the scanner index. Neither assumption holds under the revised observation equations.

## Reference

The oracle whitens retained rows with their actual time gaps and eliminates nuisance directions. It initializes slab faults from pooled prediction residuals and adds their individual readout amplitudes to the fit. A second calibration pass tests the localizer residuals after subtracting the estimated adapted and mixed tissue signal. This reduces confusion between segment transitions and transient scanner faults. Vascular kernels for the paired projections act before spatial precision weighting. Navigator initialization uses sum and difference powers. Later fits compare candidate mixing changes jointly across segments. The tracked run supplies an anchor for full-epoch registration. Matrix-free Gauss–Newton steps propagate perturbations forward through the saturation memory and backward through its transpose. Block-preconditioned conjugate gradients update tuning and later the shared fields with a full field covariance penalty.

The mechanism check in results/r1/final/mechanisms.log recorded 15 ExpertRouter, four DiffuseTimeRouterAttn, 16 DiffuseSpaceRouterCrossAttn and four DiffuseRouter calls. Permuting fields and removing latent queries changed conditioning by over 86% each. Independent Cartesian versus polar pRF, tissue response and state errors stayed below 4e-15. Directional derivatives agreed within 1.6e-10 relative error and absolute pair-sum residuals stayed under 2e-15. Changing a pre-switch event changed the fourth later adapted response by 0.01990 percentage points on the test drive.

## Calibration and validation

Early pilots exposed errors in registration from separately deconvolved event estimates. The nonlinear anchor fixed these. In the higher-noise pilot a two-pass estimate with frozen gains approached the target. The final acquisition uses lower thermal noise and stronger suppression to distinguish systematic bias from random measurement error. Three subjects per regime reduce the variability of the routed probe metric. Pilot logs contain exploratory settings only.

The development subject seeds are 7392051, 7392058 and 362814 plus 31 times the zero-based regime index. An initial validation with base 95082032 passed every check. Worst-regime W, X and dX margins were only 10.77%, 14.83% and 14.74%. I retained the original logs under results/r1/prelock and reclassified that cohort as recalibration (holdout). I adjusted only the three worst-regime caps from 0.050, 0.255, 0.430 to 0.0527, 0.259, 0.435. At that stage the reference, other nine caps, acquisition physics and 36 development subjects stayed fixed. The next validation with base 57143927 passed but had only 8.3% margin on worst W. Its logs are in results/r1/interim. That became the second recalibration cohort (stress). Independent residual checks on the difficult localizers showed missed slab faults and false detections. I added residual fault re-estimation to the oracle and strong control, then tightened the W limits to 0.039 and 0.0467. The two earlier validation cohorts are included below for transparency. The final unseen suite uses base 17041082 after these changes. These adjustments leave both pooled and regime limits for W tighter than their original pilot values of 0.0408 and 0.050. Each base shifts every subject seed and the component check by the difference from 7392051. It uses the same verifier function with new inputs. There are no seed-specific limits or accuracy exceptions. The two calibration suites have been rerun with the frozen final settings. A score is the mean of within-subject relative Euclidean errors. The worst score is the largest of twelve three-subject means. Remaining headroom is 100 times one minus score divided by limit. All comparisons use unrounded values.

| Lock | Metric | Limit | Dev | Margin | Holdout | Margin | Stress | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled | W | 0.039 | 0.0313644 | 19.58% | 0.0318858 | 18.24% | 0.0313495 | 19.62% | 0.0314277 | 19.42% |
| Pooled | X | 0.224 | 0.1810652 | 19.17% | 0.1821072 | 18.70% | 0.1796648 | 19.79% | 0.1825286 | 18.51% |
| Pooled | dX | 0.39 | 0.3154155 | 19.12% | 0.3179428 | 18.48% | 0.3142013 | 19.44% | 0.3166929 | 18.80% |
| Pooled | state | 0.077 | 0.0615530 | 20.06% | 0.0619512 | 19.54% | 0.0616544 | 19.93% | 0.0606418 | 21.24% |
| Pooled | BOLD | 0.0745 | 0.0594065 | 20.26% | 0.0596217 | 19.97% | 0.0597069 | 19.86% | 0.0594954 | 20.14% |
| Pooled | C | 0.159 | 0.1274781 | 19.83% | 0.1269093 | 20.18% | 0.1288367 | 18.97% | 0.1290398 | 18.84% |
| Worst | W | 0.0467 | 0.0372866 | 20.16% | 0.0383707 | 17.84% | 0.0368602 | 21.07% | 0.0372806 | 20.17% |
| Worst | X | 0.259 | 0.2087834 | 19.39% | 0.2165373 | 16.39% | 0.2046107 | 21.00% | 0.2094749 | 19.12% |
| Worst | dX | 0.435 | 0.3501024 | 19.52% | 0.3655944 | 15.96% | 0.3377645 | 22.35% | 0.3548929 | 18.42% |
| Worst | state | 0.087 | 0.0700659 | 19.46% | 0.0675398 | 22.37% | 0.0673864 | 22.54% | 0.0693611 | 20.27% |
| Worst | BOLD | 0.0915 | 0.0746387 | 18.43% | 0.0740276 | 19.10% | 0.0710669 | 22.33% | 0.0722660 | 21.02% |
| Worst | C | 0.185 | 0.1455756 | 21.31% | 0.1495982 | 19.14% | 0.1436004 | 22.38% | 0.1449793 | 21.63% |

## Docker receipts

Wall time includes interpreter startup and the full verifier, excluding installation and the public smoke check. Peak MiB is the sum of parent and worker high-water RSS. The replay has 24 subjects. Incomplete controls receive no quantitative credit.

| Run | Reward | Checks passed | Exact O subjects | Wall s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| replay | 1.0 | 40/40 | 24 | 264.40 | 1394.9 |
| dev | 1.0 | 54/54 | 36 | 71.29 | 1290.8 |
| holdout | 1.0 | 54/54 | 36 | 74.75 | 1290.5 |
| stress | 1.0 | 54/54 | 36 | 75.89 | 1289.6 |
| fresh | 1.0 | 54/54 | 36 | 76.36 | 1289.8 |
| dev_repeat | 1.0 | 54/54 | 36 | 77.92 | 1290.5 |
| fresh_repeat | 1.0 | 54/54 | 36 | 71.87 | 1288.7 |
| r0_winner | 0.0 | 22/54 | 16 | 236.76 | 1399.8 |
| strong_competent_baseline | 0.0 | 47/54 | 36 | 60.18 | 1287.6 |
| decoupled_or_static | 0.0 | 13/54 | 16 | 22.42 | 1275.4 |
| standalone_bypass | 0.0 | 52/54 | 36 | 70.44 | 1258.3 |
| nop | 0.0 | 3/54 | 0 | 8.18 | 1123.7 |
| static_leak | 0.0 | 42/54 | 36 | 77.48 | 1290.6 |

| Run | W | X | dX | State | BOLD | C |
|---|---:|---:|---:|---:|---:|---:|
| dev | 0.03136 | 0.18107 | 0.31542 | 0.06155 | 0.05941 | 0.12748 |
| holdout | 0.03189 | 0.18211 | 0.31794 | 0.06195 | 0.05962 | 0.12691 |
| stress | 0.03135 | 0.17966 | 0.31420 | 0.06165 | 0.05971 | 0.12884 |
| fresh | 0.03143 | 0.18253 | 0.31669 | 0.06064 | 0.05950 | 0.12904 |
| r0_winner | 0.44679 | 0.67972 | 0.88272 | 0.67782 | 0.55743 | 0.62114 |
| strong_competent_baseline | 0.03136 | 0.23422 | 0.38960 | 0.08899 | 0.08951 | 0.15807 |
| decoupled_or_static | 0.61998 | 1.69203 | 2.33473 | 0.58033 | 0.71765 | 2.06211 |
| standalone_bypass | 0.03136 | 0.18107 | 0.31542 | 0.06155 | 0.05941 | 0.12748 |
| static_leak | 0.10431 | 0.37130 | 0.57135 | 0.16436 | 0.19183 | 0.30475 |

The strong control recovered 36 of 36 complete offset tables. The archived submission recovered 16. A regime failure below counts only violations of continuous ceilings, excluding registration and interface failures.

The strong control shares nonlinear calibration, slab isolation, colored noise handling, the nonlinear gaze anchor and navigator updates. It estimates the repeated fields with population gain, computes the resulting individual histories and solves again holding those gains fixed. Its two field solves have 90 and 125 iteration budgets. The static leakage control uses the midpoint of the two navigator hypotheses throughout. The decoupled control deconvolves events separately before spatial recovery. The standalone bypass computes the full oracle and calls the real probe from a replacement forward path. It reproduces the oracle subject scores exactly but breaks the method and component contract. Nop leaves the starter intact.

* r0_winner exceeds continuous regime limits in 12/12 regimes. R01 (W/X/dX/state/BOLD/C), R02 (W/X/dX/state/BOLD/C), R03 (W/X/dX/state/BOLD/C), R04 (W/X/dX/state/BOLD/C), R05 (W/X/dX/state/BOLD/C), R06 (W/X/dX/state/BOLD/C), R07 (W/X/dX/state/BOLD/C), R08 (W/X/dX/state/BOLD/C), R09 (W/X/dX/state/BOLD/C), R10 (W/X/dX/state/BOLD/C), R11 (W/X/dX/state/BOLD/C), R12 (W/X/dX/state/BOLD/C).
* strong_competent_baseline exceeds continuous regime limits in 6/12 regimes. R03 (state/BOLD), R05 (state/BOLD), R06 (state/BOLD), R10 (X/state/BOLD/C), R11 (X/state/BOLD), R12 (state/BOLD/C).
* decoupled_or_static exceeds continuous regime limits in 12/12 regimes. R01 (W/X/dX/state/BOLD/C), R02 (W/X/dX/state/BOLD/C), R03 (W/X/dX/state/BOLD/C), R04 (W/X/dX/state/BOLD/C), R05 (W/X/dX/state/BOLD/C), R06 (W/X/dX/state/BOLD/C), R07 (W/X/dX/state/BOLD/C), R08 (W/X/dX/state/BOLD/C), R09 (W/X/dX/state/BOLD/C), R10 (W/X/dX/state/BOLD/C), R11 (W/X/dX/state/BOLD/C), R12 (W/X/dX/state/BOLD/C).
* static_leak exceeds continuous regime limits in 12/12 regimes. R01 (W/X/dX/state/BOLD/C), R02 (W/X/dX/state/BOLD/C), R03 (W/X/dX/state/BOLD/C), R04 (W/X/dX/state/BOLD/C), R05 (W/X/dX/state/BOLD/C), R06 (W/X/dX/state/BOLD/C), R07 (W/X/dX/state/BOLD/C), R08 (W/X/dX/state/BOLD/C), R09 (W/X/dX/state/BOLD/C), R10 (W/X/dX/state/BOLD/C), R11 (W/X/dX/state/BOLD/C), R12 (W/X/dX/state/BOLD/C).

## Reproduction

From the benchmark root run authoring/bme-188-neurips-more-brain-routed-mixture/verify build replay dev holdout stress fresh dev_repeat fresh_repeat mechanisms r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop static_leak. The script records the CPU and thread caps and uses disposable offline containers with 3 GiB memory and swap limits. It writes results/r1/final/*.log and matching JSON files. Run audit.py and make_report.py to check the public manifest, the archived replay and the paired gates. Remove the image bmebench-a-bme-188-neurips-more-brain-routed-mixture:r1 after verification. The final evidence manifest in results/r1/final covers task files, controls and the measured reports. Only this directory is authoritative for the final gates. The parent results/r1 directory holds earlier exploration and calibration evidence.
