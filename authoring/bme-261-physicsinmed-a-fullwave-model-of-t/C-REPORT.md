# Role C Independent Quality, Real-Systems & Anonymity Audit — `bme-261-physicsinmed-a-fullwave-model-of-t`

- **Task ID**: `bme-261-physicsinmed-a-fullwave-model-of-t`
- **Theme / Stack**: `T02_BIIP_TECH` / `imaging-gpu` (CPU-deterministic execution inside `bmebench-base-imaging-gpu:arm64`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding (PASS)

- **Metadata & Full Text**: Verified in [seed_spec.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-261-physicsinmed-a-fullwave-model-of-t/seed_spec.json) (`pub_year = 2026`, *Physics in Medicine & Biology*, DOI `10.1088/1361-6560/ae9116`).
  - [paper.pdf](file:///data/shared/benchmarks/bme-bench/authoring/bme-261-physicsinmed-a-fullwave-model-of-t/paper.pdf): valid PDF v1.7 (20 pages, 10.8 MB, verified via `file` and `pdfinfo`).
  - [paper.txt](file:///data/shared/benchmarks/bme-bench/authoring/bme-261-physicsinmed-a-fullwave-model-of-t/paper.txt): 68,804 chars / 69,871 bytes (`>= 14,000` chars requirement satisfied; arXiv:2106.11476v2, 31 Jul 2026).
- **Provenance Mapping**: [PROVENANCE.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-261-physicsinmed-a-fullwave-model-of-t/PROVENANCE.md) explicitly maps paper sections and equations (§§2.1, 3.2 Eqs. 1–8 & 32–35, Appendix A Eqs. 43–59; §4.1 Eqs. 40–42, Table 2, §§5.2, 5.6; §§5.1, 5.7, Appendix B Figs. 7–8) to concrete upstream repo files.
- **Official Upstream Repository**: [upstream-repo](file:///data/shared/benchmarks/bme-bench/authoring/bme-261-physicsinmed-a-fullwave-model-of-t/upstream-repo) exists on disk with exact `HEAD = 7dc9ec9494ecd5abab7ddedae5d9fe9b5debcd3b` matching `seed_spec.json`. All 7 referenced upstream files (`fullwave/solver/utils.py`, `fullwave/utils/relaxation_parameters.py`, `fullwave/solver/shipped_database.py`, `tests/utils/test_relaxation_transfer.py`, `fullwave/solver/bins/database/relaxation_params_database_num_relax=4_20261102_2221.mat`, `fullwave/medium_builder/presets/domain_abdominal_wall.py`, `fullwave/medium.py`) exist on disk.
- **Critical-Path Integration**: Verified directly that [relaxation_parameters.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/environment/relaxation_parameters.py) integrates the upstream four-pole relaxation parameter key ordering, first-order and exact attenuation scaling, sound-speed transfer, band transfer, Kramers-Kronig dispersion shift (`band_scaled_sound_speed`), and complex stretched-operator spectral response directly on the critical execution path (`reconstruct` -> `spectral_bank` -> `invert`). The verifier enforces exact 14,664-byte prefix SHA-256 (`c2597942...`), symbol immutability, call tracking on `spectral_bank`, and a material-swap spectral sensitivity check (`max_abs_diff > 0.05`). Role B proved `ctrl2_standalone_bypass` earns `0.0` (10/89 cases passed, 12/12 regimes failed).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- Case-insensitive recursive regex scan across the entire task directory [tasks/bme-261-physicsinmed-a-fullwave-model-of-t](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t) (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **0 matches** for:
  - Paper title, authors (`Sode`, `Pinton`, `Masashi`, `Gianmarco`), affiliations (`unc.edu`, `Chapel Hill`, `Lampe`), venue (`Physics in Medicine`), DOI (`10.1088`, `ae9116`, `1361-6560`), arXiv/bioRxiv (`2106.11476`, `arxiv`, `biorxiv`), or repository identifiers (`fullwave25`, `fullwave`, `github`, `gitlab`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua`, `hf-mirror`, `modelscope`).
- [task.toml](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/task.toml) sets `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T02_BIIP_TECH"`, and contains no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authenticity**: Genuine biomedical ultrasound transmission tomography and viscoelastic tissue characterization problem grounded in the upstream four-pole relaxation physics library. Candidates must jointly solve heterogeneous straight-path acoustic inversion across multiple frequencies for attenuation (dB/mm) and Kramers-Kronig relative phase delay (ns/mm) under superposed view/detector instrument drift (intercept, spectral tilt, clock offset), coherent delayed multipath echoes, discrete whole-cycle phase unwrapping slips, unlabelled missing observations, sparse/limited-angle views, and cross-band/cross-angle reprojection. Neither a toy stdin/stdout puzzle nor a generic black-box `model.fit()` benchmark.
- **Container & Resources**: [Dockerfile](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/environment/Dockerfile) uses the authorized `bmebench-base-imaging-gpu:arm64` base image, retains default root user, sets deterministic thread counts and `NVIDIA_VISIBLE_DEVICES=void` (consistent with CPU-only `gpus = 0` in `task.toml`), runs 100% offline, and consumes `73.38 MiB` peak RSS (`<< 3072 MiB` / 3 GiB limit).
- **Oracle Integrity**: [solve.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/solution/solve.sh) cleanly appends a deterministic NumPy/SciPy `invert` implementation to `/workspace/relaxation_parameters.py` with zero file I/O, zero `/tests/` inspection, and zero cheating.

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination (PASS)

- **No Algorithm Leakage & Anti-Shortcut**: [instruction.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/instruction.md) and [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/environment/CONTRACT.md) specify exact data layouts, coordinate conventions, measurement physics, and scoring thresholds without leaking solver recipes. The non-convex robust inverse problem with unlabelled multipath, discrete whole-cycle phase slips, and unseen probe reprojection cannot be self-fuzzed or solved by a trivial convex KKT check.
- **Fairness & Oracle Headroom**: Every graded metric, mask boundary (`< 0.20`, `> 0.32`, `< 0.16`), probe geometry (16 angles × 15 offsets in `[-12, 12]` mm × 11 frequencies in `[1.5, 14]` MHz), and threshold in [regimes.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/tests/regimes.py) matches [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/environment/CONTRACT.md) verbatim. Across all 78 continuous metrics (12 regimes × 6 axes + 6 pooled axes), minimum oracle headroom is **`31.79%`** (`regime_01_nominal_full_angle` quiet RMSE `0.011733 / 0.0172`), and pooled headroom ranges from **`35.7%`** to **`73.0%`** (`>= 15%` required). Runtime budget is `540 s` vs `13.69 s` oracle runtime (`39.4×` margin; no flaky timing microbenchmarks).
- **Wrong-Control Receipts Verified** (from [b-controls](file:///data/shared/benchmarks/bme-bench/authoring/bme-261-physicsinmed-a-fullwave-model-of-t/b-controls)):
  - `ctrl1_nop`: `reward = 0.0` (`1/2` cases).
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`10/89` cases, `12/12` regimes failed).
  - `ctrl3_decoupled_static`: `reward = 0.0` (`10/89` cases, `12/12` regimes failed).
  - `ctrl4_strong_competent_baseline`: `reward = 0.0` (`32/89` cases, `12/12` regimes failed).
  - `ctrl5_strong_tv_huber` (directly inspected [ctrl5_strong_tv_huber.py](file:///data/shared/benchmarks/bme-bench/authoring/bme-261-physicsinmed-a-fullwave-model-of-t/b-controls/ctrl5_strong_tv_huber.py): genuine 163-line classical solver with joint loss+delay, exact Schur-complement view+detector drift elimination, edge-preserving Huber-TV IRLS, sample-wise Huber IRLS, and simplex ADMM): `reward = 0.0` (`39/89` cases, `12/12` regimes failed).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts (PASS)

- **Artifact Consistency & Timestamps**: All task files under `tasks/bme-261-physicsinmed-a-fullwave-model-of-t/` were finalized at or before `2026-12-31 14:34:43 +0800`, strictly preceding both Harbor runs (`14:36:29` and `14:36:47 +0800`). Both runs share identical `task_checksum = e8eb079d5c11aa47ef979643e82610785bb2538cf456b34c9da6542ffdea65ca`.
- **Harbor `oracle`** ([result.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-261-physicsinmed-a-fullwave-model-of-t-oracle/bme-261-physicsinmed-a-fullwave__KfwSZTe/result.json), [results.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-261-physicsinmed-a-fullwave-model-of-t-oracle/bme-261-physicsinmed-a-fullwave__KfwSZTe/verifier/results.json)):
  - `verifier/reward.txt = 1.0`, `exception_info = null`, `reward_valid = true`.
  - `89/89` cases passed across all 15 families (`integrity_and_antibypass`, `interface_invariants_and_edge_cases`, `regime_01`–`regime_12`, `pooled_384_sla`), `completed_graded_scans = 384`, `invalid_graded_scans = 0`, `worker_elapsed_sec = 13.689 s`, `peak_rss_mib = 73.38 MiB`.
- **Harbor `nop`** ([result.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-261-physicsinmed-a-fullwave-model-of-t-nop/bme-261-physicsinmed-a-fullwave__TZQ67An/result.json), [results.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-261-physicsinmed-a-fullwave-model-of-t-nop/bme-261-physicsinmed-a-fullwave__TZQ67An/verifier/results.json)):
  - `verifier/reward.txt = 0.0`, `exception_info = null`, `reward_valid = true`.
  - Cleanly fails `appended_source_nonempty` (`appended_bytes=0`).

---

## 6. Independent Ground-Truth Spot-Checks (PASS)

Executed 5 targeted ground-truth assertions inside `bmebench-base-imaging-gpu:arm64` (`--network none`, read-only mount) verifying [regimes.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/tests/regimes.py) and [relaxation_parameters.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/environment/relaxation_parameters.py) directly against [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t/environment/CONTRACT.md):

1. **Chord Geometry & Coordinate System**: Verified `build_chord_lengths` for `θ = 0` (vertical columns), `θ = π/2` (horizontal rows), and `θ = π/4` (anti-diagonal `x + y = 0` with chord length `2√2` mm) matches `cell (i, j) -> centre (2j+1-N, 2i+1-N)` and normal `(cos θ, sin θ)`.
2. **Physical Passivity & Exact Admissibility**: Verified all 6 `TISSUE_TEMPLATES` produce strictly positive passive loss across `1.5–14 MHz` and pass `_exact_attenuation` admissibility at max gain `1.25`.
3. **Strict Mask Boundaries & Detail Metric**: Verified `score_scan` strictly excludes boundary equalities (`0.20`, `0.32`, `0.16`) and computes unweighted horizontal + vertical neighbor differences without diagonals or pitch division.
4. **Probe Clean Line Integral Identity**: Verified `score_scan` probe loss and delay MSEs exactly equal the mean squared difference of full 3-constituent clean line integrals (`u_0 = 1 - u_1 - u_2`).
5. **Exact Threshold & Probe Constant Parity**: Verified `POOLED_LIMITS`, `REGIME_LIMITS`, `PROBE_HERTZ`, and `PROBE_OFFSETS` match `CONTRACT.md` to float64 precision.
