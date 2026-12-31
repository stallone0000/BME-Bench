# Round 1 engineering and verification report

`bme-297-miccai-pulmonary-embolism-risk-str` · T11_BHI · neuro-signal · CPU on linux/arm64

## Handoff summary

Five of five controls scored 0.0. The preserved winner passed all integration checks and failed all 30 continuous comparisons. The upgraded baseline failed spill in every regime and pooled. Both development runs and all four fresh runs scored 1.0, with at least 7.38× headroom against the worker timeout.

All 30 development margins and all 30 validation cohort margins are within 15–24%. The individual-seed target has exceptions. Of 120 individual fresh comparisons, 5 fell outside that interval, ranging from 13.92% to 28.46%. The last includes a single margin over 28%. All pooled margins and every comparison on seeds 8726101 and 8726103 met the band. See the per-run table below. Role B should retain the distinction between cohort and individual-seed results.

## What changed

The successful Round 0 solver used block correlations in two channels, then a shared compact profile with separate pass PSFs, background fitting and an alternative transient-defect model. Two assumptions failed here. A repeatable dark interval can be a scanner shadow seen by many unrelated vessels. Also, subtracting the best single deposit can leave a second deposit separated by a genuinely open segment. A broad single fit across the gap increases patent spill. Ignoring the weaker component increases missed volume and can change a downstream grade.

The acquisition now includes a signed scanner projection per station. Respiratory displacement moves the anatomical signal before a shared, pass-dependent family of dark and bright bands enters HU. Their centers, shapes, strengths, local gains, anatomy-relative placement, flow dilution, regional contrast drift and territory burden are latent. Delayed radii have weaker landmarks and independent readout noise after resampling. This prevents the exact duplicated endpoint signature that could disclose a shift. Motion affects the relationship between the paired profiles, their PSFs, band locations and missing observations. Only one displacement per motion block and one physically bounded reference field are accepted. The four regimes combine paired shadows, weak bolus with flow loss, fragmented disease with asymmetric PSFs, and uncertain motion with dropout. The first regime contains 1,792 randomly relabeled trees and each other regime contains 896. Each regime has weight 1/4. No case ID or regime label enters either extension point.

All downstream readouts use the same field. The volume loss now weights whole-tree and summed absolute vessel errors equally. The index loss weights the original territorial and anatomical composite against local grade error. Both changes penalize cross-branch cancellation. D, U, S and B retain station motion, missed occupancy, patent spill and boundary fidelity. An estimator that widens a predicted cast may improve U while losing S and B. Moving a peak toward an obstruction threshold may improve the integrated volume while degrading Q or local grades. The table binds each of six losses in each regime and also in aggregate. Each pooled limit is strictly below the mean of its four individual limits.

## Grounding and scope

See `PROVENANCE.md` for the local paper, repository revision, licensing and section map. The line graph transform, global fusion forward body, root discovery, first-obstruction traversal, terminal helpers and anatomical grading remain upstream code. `check_source.py` matched all seven bodies by AST against commit `5fc459882db377f4f62f8df8503c7146e2040fc9` (see `r1/source.log`). This task extends the vascular biomarker branch with synthetic acquisition physics. It makes no claim to reproduce a private cohort, validate scanner physics clinically or estimate patient outcomes.

`pipeline.py` runs the graph and virtual-node projection, makes the measurement views read-only, invokes both modules and transports the scanner coordinate through the submitted alignment. The verifier checks fixed code and non-stub edits, pre/post runtime bindings, repeated calls, permutation, boundary behavior, immutability, rigidity, feasible integrated volume and worker RSS. A separate leaf-path and grade implementation checks both fields on every scored tree. The verifier and candidate share a worker, so these are integration checks with an explicit prohibition on inspecting tests or modifying fixed code. The public five-edge smoke only exercises wiring. The public hash list and anonymity audit are in `PUBLIC-HANDOFF.md`.

## Reference and controls

The reference estimates two scanner profiles with robust spline residual updates and local gain and offset shrinkage. It combines correlated wall residuals with matched-resolution HU support across each block, then takes a posterior median shift. At the submitted crop it re-estimates scanner contamination and baseline, suppresses streaks and asymmetric flow losses, and fits up to two compact components in succession. Candidate averaging and robust amplitude refits use both physical PSFs. There are no seeds, labels, group indices or per-case lookup tables in the reference.

* `r0_winner` reinstalls all three files from the winning trial. No workspace artifact was exported. `r1/replay.sh` contains the file edits extracted from trajectory steps 11–96. The trial restored the pre-experiment copy at step 110, undoing its step 105 threshold experiment. Replaying on the archived verifier gave 97/97 and exactly the same 78 unrounded losses as the recorded Harbor trial. `r1/prove.py` compares those values and the installed hashes in both runs.
* `strong_competent_baseline` extends that solver with robust scanner-space location estimates, uncertainty inflation, and a second residual cast fit with both PSFs and explicit separation. It uses the same correction at registration and recovery.
* `decoupled_or_static` fits block offsets from normalized wall geometry alone and applies robust two-pass drift and mixing correction with iterative projected deconvolution.
* `standalone_bypass` writes a self-contained alternate entry point using the existing independent two-stage control. Both required module edits remain absent. `nop` leaves the starter intact.

## Calibration and validation

Calibration used 3492716 and the development stream 914731. The first additional stream 72604157 passed 49/49 but exposed 12.25% on G01 D, 14.29% on G02 S and 14.70% on pooled D. This became calibration data. Those ceilings changed from 0.138, 0.000750 and 0.180 to 0.143, 0.000770 and 0.184. Coarse template responses now use a direct contraction to avoid launching a multithreaded BLAS operation for a short inner dimension. The release seed, case count, latent distributions and scoring definitions stayed fixed.

A second check on 40926783 also passed all 49 checks. Its G02 D, G02 S and G04 S margins were 13.54%, 12.50% and 14.46%. It also became calibration data. For the next freeze the corresponding limits became 0.187, 0.000797 and 0.001035. Pooled spill changed from 0.000840 to 0.000850. The group 2 and 3 volume ceilings tightened to 0.178 and 0.240. The complete development sample and the new private validation sample are disjoint. A first enlarged validation on 331948752 with 2,240 trees per regime passed 49/49 in 90.731 s. It had two outliers among the 30 margins, G01 S at 10.58% and G03 S at 28.60%. Pooled margins were 16.55–19.10%. Full results remain in `r1/logs/fresh`. Keeping the same thresholds and implementation, I increased the next independent check to 3,584 trees per regime on a new stream for a more precise spill estimate. Only the private validation copy changes the seed and sample count. It applies the same aggregation, limits, invariants, memory and time budgets. These margins describe empirical cohorts. The calibration runs show why they should not be assumed to hold on arbitrary small draws.

The initial calibration wrapper was edited during two early jobs. Their Docker verifiers finished, then bash reported a parse error when reading the changed wrapper. All final evidence uses clean runs of the frozen wrapper. Early results are retained separately.

On that enlarged check (625471934, 14,336 trees), all 49 checks passed in 149.764 s. The only out-of-band margin was G03 S at 25.95%. I tightened its ceiling to 0.00103 and moved G01 S to 0.000585 to accommodate its observed dispersion. These earlier streams are now calibration evidence only. After this change I froze all limits, reran the five controls, and used an independent validation stream (802965431) with 2,688 trees per regime, triple the development count. This keeps a larger validation sample within the same compute envelope. All unrounded losses and the original limits remain in the per-run JSON files.

That 10,752-tree check passed all 49 checks in 139.228 s with 26.96% on G03 S. A release-sized check on 767162049 passed all checks with 14.52% and 27.94% on G01 and G02 S. A separate predeclared four-shard validation of that version (see `r1/validation-plan.txt` and `r1/logs/shard-4590163*/`) passed every check on each shard, but the G01 spill margin averaged only 11.92%. The other 29 cohort margins were 16.37–22.52%. This ended the prior experiment. Its data and outcomes are retained as calibration history.

In the previous development sample G01 spill was 0.000445, versus 0.000515 in the four-shard check. No single ceiling would put those two estimates inside the 15–24% band. The expanded version increases the sampling precision of this group by doubling its size, continuing the same stream without dropping any original cases. Its spill ceiling moves from 0.000585 to 0.000610. All other limits and the per-regime weighting stay fixed. The public contract and private verifier specify the new 4,480-tree workload. The expanded version used the four independent seeds and analysis plan recorded in `r1/cohort5.txt`. Each run uses the release workload. Only the seed changes.

The first expanded cohort passed all four trials, with 16.96–24.96% cohort headroom. G03 S was the only estimate outside the target. One individual G03 S margin reached 28.11%. The last change tightens just this limit from 0.00103 to 0.00101. The final verifier draws 1,792 + 896 + 896 + 896 trees without changing any loss definitions or observations. The final independent cohort is specified in `r1/cohort6.txt`. A control started before the last image finished building was stopped and restarted with the correct image. The earlier partial log in `build-overlap` has no role in scoring.

## Final oracle evidence

### dev6 · seed 914731

49/49, reward 1.0 on 4,480 trees. The verifier took 64.155 s (8.42× against the stricter 540 s worker cap, 9.35× against 600 s). Worker peak RSS was 547.37 MiB. The 30 margins range from 15.41% to 22.68%.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
| G01 | 0.1147001 | 0.004196733 | 0.0004716437 | 0.06757809 | 0.02002327 | 0.006174021 |
| G02 | 0.1447537 | 0.007769529 | 0.0006226589 | 0.1436873 | 0.03292741 | 0.009061357 |
| G03 | 0.1328858 | 0.01084633 | 0.000854371 | 0.1970521 | 0.03459884 | 0.01367655 |
| G04 | 0.207656 | 0.009390423 | 0.0008255959 | 0.1692542 | 0.03912737 | 0.01170131 |
| pooled | 0.1499989 | 0.008050753 | 0.0006935674 | 0.1443929 | 0.03166922 | 0.01015331 |

Percent margin is 100 × (1 − value / ceiling) before display rounding.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
| G01 | 19.79 | 19.91 | 22.68 | 20.50 | 20.54 | 20.03 |
| G02 | 22.59 | 20.80 | 21.87 | 19.28 | 20.66 | 20.16 |
| G03 | 17.46 | 19.06 | 15.41 | 17.89 | 22.42 | 20.02 |
| G04 | 17.60 | 20.08 | 20.23 | 19.78 | 18.14 | 19.85 |
| pooled | 18.48 | 17.85 | 18.40 | 17.96 | 19.00 | 18.12 |

### repeat6 · seed 914731

49/49, reward 1.0 on 4,480 trees. The verifier took 66.156 s (8.16× against the stricter 540 s worker cap, 9.07× against 600 s). Worker peak RSS was 547.25 MiB. The 30 margins range from 15.41% to 22.68%.

All 30 unrounded values matched the first execution exactly.


## Additional checks on the final freeze

The final independent validation cohort consists of four equal shards defined before execution in `r1/cohort6.txt`. Each uses the exact released verifier workload with a different seed. All four must pass independently. For a higher-precision estimate of the 30 margins, average the unrounded losses for each group and axis across all four shards, equivalent to concatenating the cases within each regime. This is a statistical check on the frozen task. The grader itself always judges a single complete run. Individual margins can lie outside the design band.

| Log | Seed | Trees | Reward | Seconds | 540 s / time | Min–max margin % | Outside 15–24% |
|---|---|---|---|---|---|---|---|
| shard-8726101 | 8726101 | 4480 | 1.0 | 65.609 | 8.23× | 16.55–23.37 | None |
| shard-8726102 | 8726102 | 4480 | 1.0 | 49.784 | 10.85× | 13.92–25.91 | G01_S 13.92%, G02_D 25.91%, G04_S 25.34% |
| shard-8726103 | 8726103 | 4480 | 1.0 | 73.136 | 7.38× | 15.41–22.61 | None |
| shard-8726104 | 8726104 | 4480 | 1.0 | 56.781 | 9.51× | 16.55–28.46 | G01_S 24.36%, G03_S 28.46% |

### Independent four-shard estimates

All four runs passed 49/49. The independent 17,920-tree cohort had margins of 17.36–22.49% across all 30 comparisons.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
| G01 | 0.1133634 | 0.004177886 | 0.0004877591 | 0.0679673 | 0.02022187 | 0.006149646 |
| G02 | 0.1493306 | 0.007864646 | 0.0006282672 | 0.1434774 | 0.03326157 | 0.009129906 |
| G03 | 0.1309961 | 0.01068164 | 0.0007889741 | 0.188671 | 0.03571808 | 0.01365114 |
| G04 | 0.2012544 | 0.00966935 | 0.0008022379 | 0.1734002 | 0.03872502 | 0.01193945 |
| pooled | 0.1487361 | 0.008098382 | 0.0006768096 | 0.143379 | 0.03198164 | 0.01021754 |

Percent margins

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
| G01 | 20.72 | 20.27 | 20.04 | 20.04 | 19.75 | 20.34 |
| G02 | 20.14 | 19.83 | 21.17 | 19.39 | 19.85 | 19.56 |
| G03 | 18.64 | 20.29 | 21.88 | 21.39 | 19.91 | 20.17 |
| G04 | 20.14 | 17.71 | 22.49 | 17.82 | 18.99 | 18.22 |
| pooled | 19.17 | 17.36 | 20.38 | 18.53 | 18.21 | 17.60 |

## Final control evidence

### `r0_winner`

Reward 0.0, 19/49 checks passed in 287.854 s. Raw evidence in `r1/logs/winner6/`.

All structural checks passed. Failed losses were G01_D, G01_U, G01_S, G01_V, G01_I, G01_B, G02_D, G02_U, G02_S, G02_V, G02_I, G02_B, G03_D, G03_U, G03_S, G03_V, G03_I, G03_B, G04_D, G04_U, G04_S, G04_V, G04_I, G04_B, pooled_D, pooled_U, pooled_S, pooled_V, pooled_I, pooled_B.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
| G01 | 0.5196267 | 0.01183345 | 0.03886044 | 0.9371569 | 0.2333691 | 0.02552218 |
| G02 | 0.4409048 | 0.01396777 | 0.03540921 | 0.8553835 | 0.2174927 | 0.02748115 |
| G03 | 0.4550526 | 0.02413732 | 0.03182266 | 0.7741785 | 0.180721 | 0.03179363 |
| G04 | 0.6221923 | 0.01908013 | 0.03875922 | 0.9061005 | 0.2552021 | 0.035127 |
| pooled | 0.5094441 | 0.01725467 | 0.03621288 | 0.8682049 | 0.2216962 | 0.02998099 |

### `strong_competent_baseline`

Reward 0.0, 44/49 checks passed in 231.584 s. Raw evidence in `r1/logs/strong6/`.

All structural checks passed. Failed losses were G01_S, G02_S, G03_S, G04_S, pooled_S.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
| G01 | 0.1357244 | 0.003987391 | 0.0008982635 | 0.0681444 | 0.02270659 | 0.006956241 |
| G02 | 0.1700579 | 0.006803426 | 0.001001296 | 0.1148871 | 0.03244463 | 0.01050323 |
| G03 | 0.1490114 | 0.008815932 | 0.001253987 | 0.1431851 | 0.03452751 | 0.01415768 |
| G04 | 0.2214638 | 0.008806487 | 0.001519726 | 0.1468659 | 0.04071861 | 0.01384043 |
| pooled | 0.1690644 | 0.007103309 | 0.001168318 | 0.1182706 | 0.03259934 | 0.01136439 |

### `decoupled_or_static`

Reward 0.0, 19/49 checks passed in 33.199 s. Raw evidence in `r1/logs/decoupled_or_static6/`.

All structural checks passed. Failed losses were G01_D, G01_U, G01_S, G01_V, G01_I, G01_B, G02_D, G02_U, G02_S, G02_V, G02_I, G02_B, G03_D, G03_U, G03_S, G03_V, G03_I, G03_B, G04_D, G04_U, G04_S, G04_V, G04_I, G04_B, pooled_D, pooled_U, pooled_S, pooled_V, pooled_I, pooled_B.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
| G01 | 0.3850435 | 0.006995395 | 0.04446473 | 1.024631 | 0.2773018 | 0.03832717 |
| G02 | 0.4322684 | 0.01053051 | 0.03451895 | 0.7680959 | 0.2457478 | 0.03579724 |
| G03 | 0.5001899 | 0.01599464 | 0.03490576 | 0.7082293 | 0.2106478 | 0.0415017 |
| G04 | 0.5675408 | 0.01334495 | 0.04315372 | 0.9182618 | 0.2593617 | 0.04216979 |
| pooled | 0.4712607 | 0.01171637 | 0.03926079 | 0.8548045 | 0.2482648 | 0.03944898 |

### `standalone_bypass`

Reward 0.0, 3/6 checks passed in 0.0 s. Raw evidence in `r1/logs/standalone_bypass6/`.

Both unchanged stubs were rejected before scoring.

### `nop`

Reward 0.0, 3/6 checks passed in 0.004 s. Raw evidence in `r1/logs/nop6/`.

Both unchanged stubs were rejected before scoring.

## Interpretation and reproduction

The strongest baseline fails specifically on S in all four groups and pooled. Its smaller pooled missed-occupancy and volume losses than the reference illustrate why an improvement in those axes alone is insufficient. No claim is made that this rules out a better solver. No new frontier-agent trial was run by Role A.

From the private authoring directory, use the ARM64 base image and the commands below. The wrapper uses automatic removal, a unique sql-prefixed name, an exit trap, no network, a 4 GiB container and two CPUs with all four thread caps set to two. `r1/check.sh` independently checks all limits, strict pooling, shift direction, support and grading boundaries. `r1/freeze.txt` records build and verifier inputs. Earlier logs and files outside `r1/` describing Round 0 are historical.

```bash
id=bme-297-miccai-pulmonary-embolism-risk-str
docker build -t bmebench-a-$id:r1 ../../tasks/$id/environment
r1/check.sh
bash r1/check-replay.sh
r1/run.sh r0_winner archive
r1/run.sh oracle release dev6
r1/run.sh oracle release repeat6
for seed in 8726101 8726102 8726103 8726104; do
    r1/run.sh oracle "$seed" "shard-$seed"
done
r1/run.sh r0_winner release winner6
r1/run.sh strong_competent_baseline release strong6
for control in decoupled_or_static standalone_bypass nop; do
    r1/run.sh "$control" release "${control}6"
done
python3 r1/prove.py
python3 r1/finish.py
docker rmi -f bmebench-a-$id:r1 || true
```
