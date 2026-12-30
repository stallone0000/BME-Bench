# Role C independent audit

**ready_for_luna · 96/100 · No blocking or scoring defects found**

Task `bme-126-npjdigitalme-rapid-prediction-of-c`. Reviewed the current task, source checkout, repair history and stored verification artifacts. No Harbor rerun or task edits.

## 1. Publication and implementation — pass

- The seed year 2026 matches the [journal record](https://www.nature.com/articles/s41746-026-02399-7) and upstream README.rst. Both local full-text links resolve. The PDF parses as PDF 1.5 with 35 pages and matching title. The text has 86,894 characters. The local manuscript is the December 2025 preprint, whose numbering PROVENANCE.md uses.
- The code availability statement at paper.txt lines 1660–1661 identifies [DeepCardioSim](https://github.com/ehsanngh/DeepCardioSim). The checkout origin matches, the tree is clean and HEAD equals seed SHA `a0b271a9aee84fd7b6299602dd4dbf8a3a01698f`.
- Checked the crosswalk from §4.2 Eq. 4 to directional conduction, §4.3 Eqs. 10–19 to electrophysio/GINO/gino.py and deepcardio/neuralop_core/layers/integral_transform.py, and §4.4 Eqs. 23–24 to cardiac_models/electrophysio/predict.py. The latter equations describe inverse localization and peak minimization. The task supplies the outer optimization challenge.
- The verifier executes the digest-checked projection prefix. Upstream neighbor sorting, row splits, paired feature gathering and weighted aggregation determine the fiber moments and fractions used to generate both observations and truth. The worker checks the bound inference methods and calls on each subject. The oracle consumes the cloned sample's regional parameters and nearest-node stimulation mask. Replacing the predictor prefix scored zero.

## 2. Engineering and execution — pass

The synthetic three-layer ventricular wall couples anisotropic first arrivals, shared timing drift, missed and spurious deflections, joint six-region estimation, discrete focus recovery and delayed epicardial pacing. The surrogate omits cellular electrophysiology and trained spectral layers, as documented. The inverse problem requires handling ambiguous observations and changing shortest paths. Public equations define the forward model and scoring while leaving estimation open. No generic training wrapper, answer lookup, self-certifying objective or test access occurs in solve.sh or its four includes.

Docker inspection confirmed arm64 and default root for bmebench-base-physics-robotics:arm64. The Dockerfile only configures the CPU environment and copies local files. Zero GPUs are requested, so no GPU compose file is needed. The worker drops to UID 65534. Fixed seeds, single-thread math libraries and offline controls support reproducibility. All 24 reverse-order records matched the native oracle by subject.

The task allocates 4096 MiB at container level. The stricter published working-memory limit is enforced by sampling container usage less inactive file cache every 80 ms during worker execution, failing at 3 GiB. The oracle peaked at 726,085,632 sampled bytes with zero VRAM and ran for 27.821 seconds against 540 seconds. The verifier has 600 seconds. No timing-based accuracy score. Sampling cannot exclude brief spikes. The shared container is not a hostile-code isolation boundary.

## 3. Anonymity — pass

Read instruction.md and all five environment files. No task-root README exists. No title, named author, venue, publication identifier, repository URL or source attribution appears in the public content. Recursive case-insensitive scanning of the entire task found none of the listed usernames, hostname, internal group, private path or mirror strings. Metadata names BME-Bench and has no verifier.environment table.

## 4. Native receipts and controls — pass

Inspected both job locks and trial outputs under `synth/b-verify-jobs/<task-id>-{oracle,nop}`. Both locks specify Harbor 0.28.0 and Docker. Both trial result.json files have null exception_info, valid rewards matching verifier/reward.txt and the same task checksum `5c8c324f8c557813bf778c874b3acea336b31d9d0818c05b2228a6e1898f7b2f`. All four current test files match b-controls/freeze.sha256.

| Trial | Reward | Passed | Failed | verifier/results.json |
|---|---:|---:|---:|---|
| Oracle FiN9bhW | 1.0 | 26 | 0 | Execution, 24 scored hearts in 12 regimes, pooled check |
| Nop yCC9Fna | 0.0 | 0 | 26 | Worker exit 1, 24 missing outputs, missing pool |

The parent generates the entire suite before starting either worker. Nop stopped on the first unimplemented edge response, confirmed in test-stdout.txt. Its complete failure accounting does not imply 24 completed predictions.

Read B-REPORT.md, control scripts, strong.inc and raw control results. Nop, standalone bypass and static all scored 0.0. The strong control used bounded robust fitting, paired differences, a 12-focus shortlist, 64 rank/dropout combinations and alternating clock and material refits. It scored 0.0 with ten failed hearts across elongated, early, loss, slow_sector, late, reverse, dilated and low_twist. All six pooled axes failed. Maximum regret was 4.708 ms. The archived original solver scored 0.0 on replay, exceeding material and baseline caps on early heart 10. This was an oracle repair. No separate prior winning agent was recorded. Role A saw this cohort during repair, so margins describe the fixed suite only.

## 5. Contract and ground truth — pass

Checked input dimensions, zero-based IDs, mm/ms coordinates, layer selection, delay endpoints, noise ranges, rank sorting, immutable inputs, output shapes and domains, finite values, exact focus, tolerances and inclusive ceilings against the generator, worker and grader. Three detailed checks follow.

1. In phantom.coefficients the full displacement enters both endpoint quadratic forms with metric I − 0.8 moment. Multiplication by each endpoint's own fractions before summing and dividing by 1.5 implements the prescribed mean and 0.75 mm/ms speed. The coefficient tolerance is 1e−7 ms.
2. Undirected paths use reciprocal square-root conductivity and 6 ms capture. Only the lead receives extra delay before taking the pointwise minimum. The grader reconstructs all fields from reported parameters within 1e−5 ms, offsets the chosen row by one for baseline, and checks predicted optimality within 1e−5 ms separately from true regret ≤0.41 ms. Oracle maximum regret was zero.
3. Only matching nonnegative ranks count as hits. A wrong present rank increases both error rates. The denominators are max(1, accepted) and present. The grader compares the submitted lead's paced map against that same true lead, excludes baseline from peak RMSE and equally averages 24 per-heart errors.

Recomputed margins from raw oracle records using 100 × (1 − error/ceiling). Each axis clears 15% for both scopes.

| Axis | Mean / cap | Margin | Worst / cap | Margin |
|---|---:|---:|---:|---:|
| Material | 0.766088 / 1.007 | 23.92% | 1.544224 / 2.23 | 30.75% |
| Baseline | 0.172040 / 0.222 | 22.50% | 0.394028 / 0.64 | 38.43% |
| Paced | 0.186932 / 0.235 | 20.45% | 0.419407 / 0.77 | 45.53% |
| Peaks (ms) | 0.218733 / 0.26 | 15.87% | 0.376792 / 1.07 | 64.79% |
| False acceptance | 0.771304 / 1.85 | 58.31% | 2.802102 / 4.35 | 35.58% |
| Miss | 0.588812 / 1.55 | 62.01% | 1.769912 / 4.90 | 63.88% |

The score reflects limited evidence for unseen cohorts and sampled resource measurement. All requested gates pass on the audited suite.
