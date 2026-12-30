# Role C independent audit · Round 1

**ready_for_luna · 96/100 · No blocking defects**

Task `bme-126-npjdigitalme-rapid-prediction-of-c`. All seven public SHA-256 digests in PUBLIC-HANDOFF.md and all five test digests in b-controls/frozen-r1.sha256 match the delivered files. This assessment supersedes the earlier 26-check audit.

## 1. Full text and source integration

- The [journal article](https://www.nature.com/articles/s41746-026-02399-7) matches the seed title and 2026 publication year. The local manuscript is the December 2025 v3 preprint. Both paper links resolve. pdfinfo reports 35 pages and pdftotext extracts 86,894 characters, the same count as paper.txt.
- The code availability statement at paper.txt line 1661 identifies the checkout's GitHub origin, ignoring capitalization. The tree is clean and HEAD matches seed_spec.json exactly at `a0b271a9aee84fd7b6299602dd4dbf8a3a01698f`.
- PROVENANCE.md maps §4.2 Eq. 4 to the directional conduction approximation and stored electrophysiology fields, §4.3 Eqs. 10–19 to GINO/gino.py and deepcardio/neuralop_core/layers/integral_transform.py, and §4.4 Eqs. 23–24 to cardiac_models/electrophysio/predict.py. I compared the neighborhood sort and splits, feature gathering, coordinate pairing, kernel weighting and pacing-site lookup with that source.
- tests/projection.py matches the public projection byte for byte. Every hidden heart uses its projected dyads and region fractions for edge transit and recovery. The supplied predictor clones samples and sets regional values and nearest-site masks. The oracle consumes both regions and mask. The worker checks prefix hashes, bindings and actual calls including two clones. The standalone replacement failed at the missing prefix marker before scoring. That control establishes rejection of class replacement. The source trace independently establishes computational use.

## 2. Engineering and anonymity

- This CPU phantom combines anisotropic graph propagation, beat-dependent recovery, noisy electrogram disambiguation, regional inverse fitting and discrete energy-constrained pacing. The oracle differentiates shortest paths and recovery, fits contact and bank effects, integrates over ambiguous detections and evaluates feasible trains. The public equations define the forward model and scoring while leaving inverse estimation open. The smoke case supplies no accuracy target. No generic fit wrapper, exact-output shortcut, convex certificate, test reads or hidden answer tables appeared in solve.sh or its four includes.
- The private provenance geometry description refers to three layers. Round 1's independent hidden generator uses two (phantom.py, indices of shape 2 × 14 × n). The public contract takes arbitrary connected wall segments and prescribes no layer count. This private documentation difference does not affect scoring or the upstream mapping. The simulation is a first-arrival surrogate with benchmark-specific sensing and control, without clinical validation.
- Inspected the complete task and scanned for the specified identities, paths, mirrors, publication identifiers, author names and source links. No matches. No task-root README. task.toml uses BME-Bench and has no verifier environment section.
- Local image inspection confirmed arm64 and inherited root for bmebench-base-physics-robotics:arm64. No GPU or GPU compose file is needed. The evaluator drops worker privileges, fixes CPU affinity and uses local data and seeded generation. No downloads or online dependencies. Harbor allocates 4096 MB. The stricter working-memory gate samples every 80 ms during worker execution and rejects at 3 GiB. This is a sampled limit, not a 3 GiB container cap. Oracle peak was 750,751,744 bytes with zero VRAM. Worker time was 33.89 of 540 seconds. No speed-ranking or microbenchmark gate.

## 3. Native receipts and controls

Inspected both job locks, job and trial results, verifier/reward.txt, verifier/results.json and nop traceback under synth/b-verify-jobs. Both locks identify Harbor 0.28.0. Each Docker job completed one trial with zero errored trials, null trial exception_info and matching file and JSON rewards. No Harbor rerun.

| Trial suffix | Reward | Passed / reached | Coverage |
|---|---:|---:|---|
| Oracle xuzZ5DV | 1.0 | 382 / 382 | Worker, nine rows per heart for all 40, 16 regime and five pooled checks |
| Nop EVMbuuj | 0.0 | 0 / 62 | Starter edge_features raised NotImplementedError. All 40 missing outputs and all 21 aggregates failed. No physics scores could be computed. |

Checked b-controls/r1 raw rewards and cases against B-REPORT.md. Reverse replay matched all 381 non-accounting oracle rows exactly.

| Control | Passed / reached | Reward |
|---|---:|---:|
| Standalone replacement | 0 / 1 | 0.0 |
| Static recovery | 352 / 382 | 0.0 |
| Robust joint fit | 370 / 382 | 0.0 |
| Median restarts | 373 / 382 | 0.0 |
| Archived Round 0 winner | 294 / 382 | 0.0 |

The joint baseline uses 14 robust Gauss–Newton iterations, finite differences through the rapid train, eliminated contact intercepts and centered bank effects. It passed focus, propagation, program, selection and regret checks on every heart. Its worst timing errors were 1.9214, 1.6936, 1.3045 and 2.2129 ms against 0.61 ms in the four regimes. Median restarts also missed timing in all four. The previous winner completed the worker and failed 88 checks.

## 4. Contract and ground truth

Reviewed the execution and output rules against worker.py and verify.py, including input preservation, numeric limits, shapes, exact ranks, material bounds, zero-sum banks, focus, indexing and tolerances. Input geometry uses mm, times use ms and energy uses microjoules. Three detailed checks follow.

1. **Wavefront and memory.** Tissue forms the two endpoint quadratic lengths using I − 0.8Q and divides their fraction-weighted sum by 1.5. The rapid train starts with probes[1] and zero memory. The expit argument (apd + T − interval)/24 gives the specified sign. Only clean previous fields enter the recurrence. The scorer replays predicted tissue last before computing rapid RMS.
2. **Treatment.** Feasibility accumulates every prefix after capped recharge and pulse cost. Each lead starts at intrinsic rest. Only identical pulse prefixes share fields. Risk uses 0.6 mean plus 0.4 maximum of five individual peaks. Per-lead and global predicted checks use 1e−5 ms. True regret uses the submitted pair against the feasible true minimum at 0.45 ms.
3. **Paired errors and aggregation.** Both map stacks use submitted programs. The factor 600 implements six times percentage relative L1. Recovery pairs rapid RMS with 0.05 times gain percentage error. Timing doubles bank RMS before taking the maximum with contact RMS. Rank mismatches include dropout. Recomputed all 16 maxima and five equal-heart means from oracle rows to within 1e−12. Caps match the contract. Minimum continuous headroom was **24.43%** for pooled timing (0.362736 / 0.48 ms), using 1 − error/ceiling. Maximum regret and propagation error were 0.085381 ms and 1.14e−13 ms. B's boundary log also records acceptance inside and rejection outside coefficient tolerance.

The evidence supports release to preflight. No task or verifier edits were made.
