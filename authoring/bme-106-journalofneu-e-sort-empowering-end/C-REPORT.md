# Role C independent audit after B1 repair

**ready_for_luna · 100/100 · zero open defects**

Task `bme-106-journalofneu-e-sort-empowering-end`. The earlier nop evidence defect is closed. All ten public handoff hashes and five frozen verifier hashes match. No Harbor rerun was needed.

## 1. Grounding and integration

- The seed gives publication year 2025 for Han and Wang, E-Sort. [Crossref](https://api.crossref.org/works/10.1088/1741-2552/ae0d33) dates publication to 1 October 2025. The linked local full text is the December 2024 preprint of that work. The PDF parses as 11 pages. Both fresh PDF extraction and paper.txt contain 28,243 characters.
- The §3.1 code footnote matches the checkout origin at github.com/LucasHanCEF/e-sort. The clean checkout HEAD matches the seed and PROVENANCE.md at `b43a00120fd13cb30835b82ad5c52f5b376e3075`.
- Verified the provenance mapping from §3.1 to src/dataset.py, §3.2 to src/model.py, §3.3 to src/utils.py lines 259–278 and §4.2 Eq. (1) to the event counts in src/utils.py. Event set error is one minus the paper's event accuracy.
- The protected acquisition path runs the adapted temporal 60→8→16 filters, spatial projection and sigmoid head with frozen source weights on sliding windows. It determines which voltage clips reach the solver. The grader applies the adapted 17-point triangular filter and neighbor comparisons to the target predictions. Both steps are mandatory even when the readout ignores the optional activations.

## 2. Authenticity, resources and anonymity

- Seeded 32 kHz, 16-contact traces model position-dependent extracellular potentials, colored noise, fractional timing, collisions, motion and artifacts. Calibration and sorting require recovering six labeled units. The oracle fits spatial waveforms, tracks displacement and subtracts overlapping events. solve.sh installs only the two editable bodies. No private reads, saved answers or test access found.
- Docker inspection confirmed arm64 and default root for bmebench-base-neuro-signal:arm64. CPU only, no compose required. Internet is disabled, dependencies and weights are local, library threads are constrained and workers are seeded. The 4096 MiB container allocation includes overhead. The verifier samples process memory every 150 ms against 3 GiB, so peaks below describe sampled usage. No GPU or timing score.
- Scanned instruction.md and environment including weights and license. No root README exists. No source title, author, venue, DOI, preprint ID or repository link appeared. The whole task tree was clean for all listed usernames, host, group, storage path and mirror patterns. task.toml credits BME-Bench and has no verifier.environment section.

## 3. Fairness and ground truth

The instruction points to the contract for units, indexing, identities, array shapes, float32 and finite outputs, edit boundaries, process limits and decoding. All six error definitions, empty-output conventions and both columns of inclusive limits agree with score.py and judge.py. The contract leaves waveform estimation and sorting open. There is no exact-output or convex certificate shortcut.

1. The clean crop [19,79) moves reference index 48 to template index 29. Slot 16 maps to the absolute candidate center. Duplicate evidence uses maximum sigmoid probability before filtering. Threshold 1.8 and neighbor comparisons include ties.
2. Ran score.check() in the offline arm64 base image. Same-unit spacing 31 fails and 32 passes. The +6 predictions match, while a −7 prediction misses. A triple at 10, 10 and 22 counts three overlap members once each. A distance of 13 is excluded.
3. Recomputed all receipt metrics from the eight raw quantities per row and checked pooled sums. Pooling uses total squared energies before taking the square root. Empty predictions yield false discovery 1 and timing error 7. Minimum oracle headroom was 18.92% in session 8, with false discovery 0.03243243 against 0.040. The smallest pooled margin was 33.56%.

## 4. Native evidence and discrimination

Checked both current synth/b-verify-jobs task directories ending in -oracle and -nop, including lock.json, job and trial result.json, verifier/reward.txt and verifier/results.json. Both Harbor 0.28.0 jobs completed one shared-container trial with valid reward, null exception_info and zero errored trials.

| Agent and trial suffix | Reward | Measured rows | Passed | Seconds | Peak KiB |
|---|---:|---:|---:|---:|---:|
| oracle ypWfwAH | 1.0 | 13 | 13 | 7.556787 | 1651405 |
| nop ZTU7uri | 0.0 | 13 | 0 | 6.808514 | 1484538 |

Both trials measured 12 sessions across six families plus pooling, with 4,440 true events and 1,211 overlap members. Oracle matched 4,421 of 4,470 predictions and recovered 1,196 overlap members. Nop returned zero templates and no detections with full measurements throughout. No fallback rows remain.

Reviewed b-controls scripts, logs and JSON. Standalone event-file submission with dummy stage outputs earned 0.0 and failed all 13 checks. The strong sorter used robust calibration, covariance whitening, five shifts, iterative subtraction and refractory suppression. It earned 0.0 despite eight passes. Overlap misses exceeded limits in sparse reference (1), common motion (2, 3) and differential motion (5). Pooled miss, overlap miss and event set errors also failed. No previous winning round was identified.
