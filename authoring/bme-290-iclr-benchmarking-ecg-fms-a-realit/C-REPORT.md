# Role C Independent Quality, Real-BME-Systems & Anonymity Audit Report

**Task ID:** `bme-290-iclr-benchmarking-ecg-fms-a-realit` (`T01_BSP` / `neuro-signal`)  
**Decision:** `ready_for_luna`  
**Score:** `96 / 100`  
**Defects:** `0`

---

## 1. Iron Law — Full-Text 2025–2026 Paper & Official Upstream Repo Grounding

- **Publication Year & Paper Artifacts:** PASS.
  - [seed_spec.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-290-iclr-benchmarking-ecg-fms-a-realit/seed_spec.json) records `pub_year = 2026` (ICLR 2026, arXiv:2509.25095v2, 4 Mar 2026).
  - [paper.txt](file:///data/shared/benchmarks/bme-bench/authoring/bme-290-iclr-benchmarking-ecg-fms-a-realit/paper.txt) exists on disk at `109,551` bytes (`>= 14,000` chars) containing full text of *"Benchmarking ECG FMs: A Reality Check Across Clinical Tasks"*.
  - [paper.pdf](file:///data/shared/benchmarks/bme-bench/authoring/bme-290-iclr-benchmarking-ecg-fms-a-realit/paper.pdf) exists on disk as a valid PDF 1.7 document (`33` pages, `1,332,928` bytes, matching title and authors).
- **Provenance Mapping:** PASS. [PROVENANCE.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-290-iclr-benchmarking-ecg-fms-a-realit/PROVENANCE.md) concretely maps paper sections (`§3.1`, `§3.2`, `§3.3`, `§4.3`, `§5`, `A.2.1`, `A.2.2`, `A.4`, Tables 1, 3–5, 27, 34) to upstream files, classes, and line numbers (`code/clinical_ts/models/s4_model.py`, `models/s42.py`, `utils/heads.py`, `data/time_series_dataset.py`, `data/time_series_dataset_transforms.py`).
- **Upstream Repository & Substantive Integration:** PASS.
  - `upstream-repo/` resolves to exact `head_sha = 238409835ef55358a10bbc3459dfa9aaa91ad5e5` via `git rev-parse HEAD`.
  - Substantive upstream code executes directly on the critical path:
    - [s4_model.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/clinical_ts/models/s4_model.py) (`76.0%` non-trivial lines verbatim from upstream)
    - [s42.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/clinical_ts/models/s42.py) (`68.1%` / 216 of 317 non-trivial lines verbatim: HiPPO NPLR kernel, bilinear discretization, bidirectional padded FFT convolution)
    - [heads.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/clinical_ts/utils/heads.py) (`76.5%` verbatim: `LearnableQueryAttentionPool1d`)
    - [time_series_dataset.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/clinical_ts/data/time_series_dataset.py) (`TimeSeriesDataset.aggregate_predictions` verbatim + `reconstruct` interface)
    - [time_series_dataset_transforms.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/clinical_ts/data/time_series_dataset_transforms.py) (`Compose`, `FixedCrop`, `Transform` verbatim + `VectorTransform.estimate` interface)
  - Standalone bypass verified `0.0` (enforced by SHA-256 digests in [manifest.json](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/manifest.json) and call-count wrapping in [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/worker.py)). All 8 live file/prefix SHA-256 digests match `manifest.json`.

---

## 2. Day-1 Anonymity & Environment Hygiene Audit

- **Zero Provenance Leaks:** PASS. Comprehensive case-insensitive regex scan across all files under [tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit) confirmed `0` matches for paper title, author names, venue (`ICLR`), arXiv/bioRxiv/OpenReview/DOI IDs, GitHub/GitLab/HTTP URLs, copyright/license headers, Stanford/Oldenburg/HazyResearch affiliations, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` Hygiene:** PASS. [task.toml](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/task.toml) has `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **Docker & Runtime Hygiene:** PASS. [Dockerfile](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/Dockerfile) uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, runs 100% offline deterministically (`max_abs_diff = 0.00e+00`), and stays well below `3 GiB` (`1250.6 MiB` combined verifier + worker RSS).

---

## 3. Real-BME-Systems Authenticity, Anti-Shortcut & Fairness Audit

- **Real-BME-Systems Authenticity:** PASS. Genuine biomedical inverse signal-processing problem grounded in 12-lead electrocardiography physics: jointly separating a 3D equivalent cardiac dipole `C(t)` and smooth sub-Hz source-space displacement `D(t)` through a subject-specific `(12, 3)` lead field obeying exact Einthoven/Goldberger limb laws under acquisition faults (EMG bursts, 40/49.6 Hz coherent & lead-specific line interference, electrode step-exponential/spike transients, rank-deficient precordial/limb dropouts, and simultaneous 10–12 lead blackouts) and morphological variations (ST-elevation plateaus, broad discordant ectopics, T-wave alternans, tachycardia T-P overlap, bradycardia/AF edge beats), paired with a frozen upstream S4 + `LearnableQueryAttentionPool1d` 4-crop measurement network ([probe.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/probe.py)).
- **Anti-Shortcut & Recipe Non-Leakage:** PASS. [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/CONTRACT.md) clearly specifies all coordinates, units, masks, hard limits, batching semantics, and acceptance thresholds without leaking closed-form algorithm recipes (Cauchy IRLS schedule, Fourier basis, banded GP wave-envelope kernels, or precision schedules in [vector.inc](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/solution/vector.inc) and [beats.inc](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/solution/beats.inc)).
- **Solution Integrity:** PASS. [solve.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/solution/solve.sh) cleanly splices only the two permitted method bodies in `/workspace/clinical_ts/data/` and never accesses `/tests/` or modifies fixed files.
- **Discrimination & Headroom:** PASS.
  - Role B's [B-REPORT.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-290-iclr-benchmarking-ecg-fms-a-realit/B-REPORT.md) and [wrong_controls_results_v2.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-290-iclr-benchmarking-ecg-fms-a-realit/b-controls/wrong_controls_results_v2.json) prove `0.0` on `nop`, `standalone-bypass`, naive ridge+median (`C3`, 31/101), strong classical Huber-IRLS+spline+notch+LP (`C4`, 32/101), and a genuinely competent beat-template + Cauchy-IRLS + iterative spline + ectopic-filter + lead-space refinement solver (`C5`, 63/101, failing all 10 SLAs across >= 7 regimes by `1.37×–2.46×`).
  - Oracle passes `101/101` with `18.7%–21.9%` headroom (`>= 15%` required) across all 10 continuous metrics, `51.8%` margin on `max|diff(B)|`, `25.2%` margin on residual median, `18.9×` runtime margin (`31.7 s` vs `600 s`), and also passes `101/101` on a fresh unseen seed (`master_seed=20270519`, `17.2%–21.8%` headroom).

---

## 4. Native Harbor 0.28.0 Receipts Verification

- **Oracle Receipt** ([result.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-290-iclr-benchmarking-ecg-fms-a-realit-oracle/bme-290-iclr-benchmarking-ecg-fm__PV7S2AS/result.json), [reward.txt](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-290-iclr-benchmarking-ecg-fms-a-realit-oracle/bme-290-iclr-benchmarking-ecg-fm__PV7S2AS/verifier/reward.txt), [results.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-290-iclr-benchmarking-ecg-fms-a-realit-oracle/bme-290-iclr-benchmarking-ecg-fm__PV7S2AS/verifier/results.json)):
  - `reward = 1.0`, `reward_valid = true`, `exception_info = null`, `n_errors = 0`.
  - `101 / 101` checks passed across all 16 families (`1,176` worker records evaluated: 12×2 determinism + 12×96 hidden suite), `elapsed_sec = 31.703`, `combined_rss_mib = 1250.59`.
  - Executed `2026-12-31 18:13:22+08:00`, strictly after the last file modification in `tasks/` (`18:09:07+08:00`).
- **NOP Receipt** ([result.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-290-iclr-benchmarking-ecg-fms-a-realit-nop/bme-290-iclr-benchmarking-ecg-fm__nyzm8EG/result.json), [reward.txt](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-290-iclr-benchmarking-ecg-fms-a-realit-nop/bme-290-iclr-benchmarking-ecg-fm__nyzm8EG/verifier/reward.txt), [results.json](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-290-iclr-benchmarking-ecg-fms-a-realit-nop/bme-290-iclr-benchmarking-ecg-fm__nyzm8EG/verifier/results.json)):
  - `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `n_errors = 0`, identical `task_checksum` (`c4e60958...c1ed9`).
  - `9 / 10` checks passed; fails cleanly on first `NotImplementedError` call.

---

## 5. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Timing Mask Unions & Boundary Clipping** ([verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/verifier.py#L408-L416) vs `CONTRACT.md`):
   - `q_mask[max(0, ri - 7) : min(1000, ri + 8)] = True` and `t_mask[max(0, ri + 8) : min(1000, ri + 41)] = True` implement exact closed intervals `[-7, +7]` and `[+8, +40]` clipped to `[0, 999]` without double-counting, including missing cells across all 12 leads. Verified `phantom.py` guarantees `>= 2` beats with first trigger well before sample 992 so both masks are always non-empty. Exact match.
2. **Interleaved 16-Record Probe Batching & Dtype Semantics** ([verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/verifier.py#L377-L428) + [probe.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/environment/probe.py#L24-L31) vs `CONTRACT.md`):
   - Consecutive batches of 16 records interleave `[clean Y, restored X]`, run four `[0,250), [250,500), [500,750), [750,1000)` crops independently in float32 eval mode, average the four crop outputs in float32, promote to float64, and compute MAE over the 5 standardized probe outputs. Exact match.
3. **Physical Lead Identities, Hard Limits & Argument Immutability** ([phantom.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/phantom.py#L27-L87), [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/worker.py#L102-L157), [verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit/tests/verifier.py#L25-L41) vs `CONTRACT.md`):
   - `_EINTHOVEN` enforces exact `III = II − I`, `aVR = −(I+II)/2`, `aVL = I − II/2`, `aVF = II − I/2`; `worker.py` sets inputs read-only and checks `apparent`/`baseline` immutability; `HARD_LIMIT_BASE_DIFF = 0.0345`, `HARD_LIMIT_MEDIAN_RES = 0.063`, and all 10 inclusive `LIMITS_POOLED`/`LIMITS_WORST` ceilings match `CONTRACT.md` verbatim. Exact match.
