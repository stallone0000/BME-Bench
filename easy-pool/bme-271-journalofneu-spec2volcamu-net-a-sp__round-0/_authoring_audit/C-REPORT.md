# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-271-journalofneu-spec2volcamu-net-a-sp`

- **Task ID**: `bme-271-journalofneu-spec2volcamu-net-a-sp`
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Audit Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification (PASS)
- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2025` (Journal of Neural Engineering, DOI `10.1088/1741-2552/ae15bf`, arXiv `2505.09521v2`, official repo `https://github.com/hdy6438/spec2volcamu-net`, `head_sha = ce9222c374a5a78f0818eb7c09e8c3799d4f11b7`).
- **On-Disk Evidence**:
  - `authoring/.../paper.pdf`: valid PDF v1.7 document (`2.4 MiB`, symlinked to prefetched manuscript).
  - `authoring/.../paper.txt`: `56,769` bytes (`>= 14,000` char requirement), full 16-page arXiv v2 manuscript text verified end-to-end.
  - `authoring/.../upstream-repo/`: verified on disk with exact `git rev-parse HEAD = ce9222c374a5a78f0818eb7c09e8c3799d4f11b7`, containing all 16 Python source files (`Spectrogram2fMRI.py`, `vmunet/vmamba.py`, `vmunet/vmunet.py`, `losses.py`, `process_data.py`, etc.).
  - `authoring/.../PROVENANCE.md`: explicitly maps Paper §§2.1, 2.2.1–2.2.3, 2.3 Eq (1), 3.1–3.2 Table 1, 3.4 Eqs (2)–(3), and §§3.3–5 to concrete upstream repo files and classes, documenting exact scope adaptations and discrepancies between text and code.
- **Substantive Source-Code Integration on Critical Execution Path**:
  - `environment/instrument.py` (SHA-256 `f409329d4c4f880ecbea38bf36fa783882ee50d658c3b38ada74b63bb065f51a`) integrates verbatim upstream PyTorch modules `MultiScaleConv` and `TimeSelfAttention` from `Spectrogram2fMRI.py` (inside `Temporal` / `features()`) and `forward_corev0` 4-way 2D selective-scan routing from `vmunet/vmamba.py` (inside `Spatial` / `maps()`), paired with a deterministic CPU diagonal recurrence `selective_scan_fn` and linear spatial volume synthesis `volumes()`.
  - `tests/run_verifier.py` enforces exact `instrument.py` SHA-256, exact `model.py` enclosing AST equality outside `SpectrogramEncoder.restore` and `VolumeDecoder.calibrate`, and `upstream_cascade_equivalence` verifying `model.Reconstruction()` calls `instrument.{features,maps,volumes}` once each with `0.00e+00` mismatch against split-process grading. `standalone_bypass` is proven to fail `0.0`.

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- Audited all agent-visible and task-root files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/instrument.py`, `environment/model.py`, `environment/smoke.py`, plus `solution/` and `tests/`):
  - **Zero** paper titles, author names, venues, DOIs, arXiv/bioRxiv IDs, GitHub/GitLab URLs, upstream dataset names (`NODDI`, `Oddball`, `CN-EPFL`), or architecture brand names (`Spec2Vol`, `CAMU`, `VMUNet`, `VMamba`).
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `task.toml` has `author_name = "BME-Bench"`, `category = "T07_NRE"`, and **no** `[verifier.environment]` section.

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Authentic Biomedical Engineering Computation**: Couples two non-trivial neuro-signal/neuroimaging inverse problems through the fixed upstream PyTorch encoder and 4-way selective-scan spatial decoder:
  1. Unsupervised multi-channel scalp EEG spectrogram restoration (`restore`) under subject-specific ±1-bin spectral peak shifts, overlapping rank-1 nonstationary coherent interference, sensor-specific broadband offsets, heteroscedastic noise, unmarked high-energy transients, and full-epoch electrode dropouts (`NaN`).
  2. Subject-specific hemodynamic response calibration (`calibrate`) from noisy single-volume BOLD contrasts corrupted by spatially correlated voxel noise, per-epoch common tissue offsets, and large regional outliers, evaluated on active (`|B| >= 0.5`) and quiet (`|B| <= 0.04`) contrast fidelity and 3D structural similarity.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` (verified locally), keeps default `root` user, pins thread counts (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and copies only `*.py` and `CONTRACT.md`.
  - Runs 100% offline, CPU-only (`gpus = 0`), deterministic (`max_diff = 0.00e+00`), and well within the `<= 3 GiB` RAM cap (oracle peak RSS across parent + 2 persistent workers = **`1574.7 MiB <= 3072.0 MiB`**).

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)
- **Non-Trivial / Non-Leaky Contract**: `CONTRACT.md` specifies the physical acquisition model, coordinate/unit conventions, exact interfaces, and exact float64 scoring rules without leaking solver algorithms (no mention of eigenspace projection, orthogonal interference estimation, leverage outlier screening, or GP temporal smoothing). Not a tiny self-fuzzable puzzle or self-certifiable KKT problem.
- **Oracle Integrity**: Inspected `solution/solve.sh`, `solution/restore.inc`, and `solution/calibrate.inc`. Pure NumPy/SciPy statistical signal-processing and hemodynamic calibration; patches only the two permitted method bodies; zero `/tests/` access, zero cheating, zero hardcoded seeds.
- **Oracle Headroom**: Across 120 hidden graded subjects (12 regimes × 10 subjects), oracle clears every pooled limit by **`+26.0%` to `+44.9%`** and every per-regime limit by **`+17.8%` to `+41.7%`** (binding axis: `Structure` on `R12` at `+17.8%`, well above the `>= 15%` fairness requirement).
- **Wrong-Control Discrimination (Verified on Disk in `authoring/.../b-controls/out/`)**:
  - `nop`: `reward = 0.0` (`4/24`)
  - `standalone_bypass`: `reward = 0.0` (`1/2`, aborted at AST check)
  - `decoupled_naive`: `reward = 0.0` (`7/24`, failed 12/12 regimes; `Source=2.068`, `Volume=1.364`)
  - `strong_competent_baseline`: `reward = 0.0` (`7/24`, failed 12/12 regimes; `Source=1.142`, `Volume=0.760`)
  - `strong_shift_no_coh`: `reward = 0.0` (`7/24`, failed 12/12 regimes; `Source=1.261`, `Volume=0.749`)
  - `good_restore_naive_calibrate`: `reward = 0.0` (`8/24`, passes `Source=0.188` but fails 12/12 regimes on BOLD metrics `Volume=0.612`)
  - Additionally, Role B's independent blind reference solver (`blind_ref`) reached `23/24` (`Source=0.170`, `Volume=0.134`, `Structure=0.0157`), confirming solvability purely from `CONTRACT.md`.

## 5. Verification of Role B Native Harbor 0.28.0 Receipts (PASS)
- **Timestamps Consistency**: All files in `tasks/bme-271-journalofneu-spec2volcamu-net-a-sp/` were last modified at or before `2026-12-31 15:18:10 +0800` (`07:18:10Z`), strictly before both Harbor trials began (`07:18:17Z` and `07:19:29Z`). Both trials share identical `task_checksum = c6d9f99598b3473ec51d9c6b66e0096b71672e145b0ec376524d1c3f363c6616`.
- **Oracle Receipt** (`synth/b-verify-jobs/bme-271-journalofneu-spec2volcamu-net-a-sp-oracle/bme-271-journalofneu-spec2volcam__rnCg6MQ/`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward = 1.0`
  - `verifier/results.json`: `24/24` passed across all 9 families (`elapsed_sec = 38.095`, `total_peak_rss = 1574.67 MiB`).
- **Nop Receipt** (`synth/b-verify-jobs/bme-271-journalofneu-spec2volcamu-net-a-sp-nop/bme-271-journalofneu-spec2volcam__JjXQeV6/`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward = 0.0`
  - `verifier/results.json`: `4/24` passed, `20/24` failed cleanly on `NotImplementedError`.

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **3×3×3 Zero-Padded Raw-Moment SSIM (`tests/metrics.py` vs `CONTRACT.md`)**: Verified `box_mean_3d()` casts to `float64`, zero-pads `((0,0),(1,1),(1,1),(1,1))`, sums the centered `3×3×3` neighborhood, divides by `27.0`, computes raw-moment population variance/covariance (`mean(x²) - mean(x)²`), uses exact constants `0.01` and `0.03`, and averages `1 - SSIM` over tissue mask centers on query epochs only. **Exact match.**
2. **Spectral Peak Shift & Nominal Encoder Evaluation (`tests/workloads.py` & `tests/run_verifier.py` vs `CONTRACT.md`)**: Verified `spectra` is a unit-peak Gaussian in bin coordinates `0..11`, `spectra_actual` shifts the mean by `delta_r in [-1, 1]` without altering width, peak height, wrapping, or renormalizing, `power` is generated with `spectra_actual`, and both clean targets and candidate evaluation call `features(A, spectra)` using the nominal `spectra`. **Exact match.**
3. **Split-Process Isolation, Read-Only Arrays, Inclusive Bounds & Cascade Equivalence (`tests/worker_stage.py` & `tests/run_verifier.py` vs `CONTRACT.md`)**: Verified separate persistent child processes for `restore` and `calibrate`, `flags.writeable = False` on every input array, float32/float64 return validation with float64 promotion, inclusive bound checks (`<= 2.0`, `<= 4.0`, `<= REGIME_LIMITS`, `<= POOLED_LIMITS`), strict off-mask zero check, `0`-byte stdout enforcement, `A -> B -> A` determinism check, and `1e-5` cascade-equivalence tolerance safely accommodating both float32 and float64 candidate returns. **Exact match.**

---

## Final Decision
Approve **`ready_for_luna`** with score **96 / 100** and **0 defects**.
