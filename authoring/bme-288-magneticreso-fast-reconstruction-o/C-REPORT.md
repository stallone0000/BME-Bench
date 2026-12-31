# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

- **Task ID**: `bme-288-magneticreso-fast-reconstruction-o`
- **Theme / Stack**: `T02_BIIP_TECH` / `imaging-gpu` (offline deterministic CPU execution, `gpus = 0`)
- **Audit Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100**
- **Defects**: `0`

---

## 1. Iron Law: 2025–2026 Full-Text Paper & Official Upstream Repo Verification

- **Seed & Manuscript (`seed_spec.json`, `PROVENANCE.md`, `paper.pdf`, `paper.txt`)**:
  - `pub_year = 2026` (within 2025–2026).
  - Paper: *"Fast Reconstruction of Motion-Corrupted Data With Mobile-GRAPPA: Motion and δB0 Inhomogeneity Correction Leveraging Efficient GRAPPA"*, *Magnetic Resonance in Medicine* (2026), DOI `10.1002/mrm.70575`, arXiv `2511.06257v2` (13 May 2026).
  - `paper.txt` exists on disk (**65,039 bytes** `>= 14,000` chars) and matches the manuscript title, authors, and sections.
  - `paper.pdf` exists on disk (**18.8 MB**, valid PDF v1.7, **20 pages** verified via `pdfinfo`).
  - `PROVENANCE.md` maps concrete manuscript sections and equations (§2.1 Eqs 1–6, §§2.2–2.6 Eqs 7–20, §§3–5) to exact upstream files (`mr_recon/imperfections/motion.py`, `mgrappa/gridding.py`, `mgrappa/datasets.py`, `mgrappa/grogify.py`, `mgrappa/implicit_grog.py`, `mr_recon/algs.py`, `mr_recon/recons.py`) and documents the Round 1 extensions cleanly.
- **Upstream Repository (`upstream-repo/`)**:
  - Exists on disk with exact `HEAD = fc7a9ea75406b60ba80b85e26e443c977249fb45` matching `seed_spec.json` and `PROVENANCE.md`.
  - Substantive source-code integration verified on the critical execution path: `environment/engine.py` directly adapts `gridding_params`, `_readout_offsets`, `choose_source_target`, `grid_data`, `KernelBank`, and `conjugate_gradient` from `mgrappa/gridding.py`, `mgrappa/implicit_grog.py`, and `mr_recon/algs.py`; `environment/datasets.py` adapts `Calibration` and `pairs` from `mgrappa/datasets.py`; `environment/grogify.py` exposes the calibration entry point from `mgrappa/grogify.py`.
  - Role B's `ctrl2_standalone_bypass` confirms `standalone-bypass == 0.0` (fails `independent_probe` + all 28 accuracy SLAs).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- Scanned the entire task tree `tasks/bme-288-magneticreso-fast-reconstruction-o/**` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **Zero** paper title, Mobile-GRAPPA, author names, venue (*Magnetic Resonance in Medicine*), DOI (`10.1002/mrm.70575`), arXiv ID (`2511.06257`), or GitHub/GitLab URL leaks.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Zero** symlinks, hidden files, or archives in the task directory.
  - `task.toml` specifies `author_name = "BME-Bench"`, has no `[verifier.environment]` block, and matches all resource constraints (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
  - All 9 public file SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte, and `engine.py` / `worker.py` hashes match `EXPECTED_HASHES` in `tests/verify_suite.py`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Physics & Imaging Pipeline**:
  - Genuine 2D multicoil gradient-echo MRI forward encoding with unrounded motion-rotated trajectories, pose-specific coil sensitivity pullback, off-resonance phase `exp(2πi (te F - k·r))`, post-gain correlated receiver noise `E[n n^H] = sigma^2 cov`, accelerated bipolar 5-echo/2-echo navigators with odd-echo eddy-current affine phase `P` and sparse full-circle phase corruption, and low-flip complex coil pilots with drifting electronic channel gains `G` and impulsive spikes.
  - Gridding kernel bank applied via upstream `engine.grid_data(engine.KernelBank(), ...)` and reconstructed via Cartesian sensitivity-encoded complex CG (`engine.reconstruct` / `engine.conjugate_gradient`).
  - Persistent binary-IPC worker boundary (`worker.py`) + isolated `Calibration.estimate` invocation probe.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, sets thread limits to 2 (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically (`max_df = 0.0`, `max_db = 0.0` on repeat scan), and peaks at `652.86 MiB` RSS (`<= 3072 MiB`).

---

## 4. Anti-Shortcut, Fairness, Control Matrix & Ground-Truth Spot-Checks

- **No Algorithm Leakage & Anti-Shortcut**:
  - `CONTRACT.md` specifies exact array conventions, forward physics, physical bounds, and evaluation metrics without leaking closed-form estimation recipes (no hints on RBF/polynomial basis, IRLS leverage weights, or coherent scout-weighted shrinkage).
  - `solution/solve.sh` is clean, self-contained, modifies only `/workspace/datasets.py` and `/workspace/grogify.py`, and never reads `/tests/`.
- **Role B Discrimination Matrix (Verified from `b-controls/r1/out/*/results.json`)**:
  - `ctrl1_nop`: `6 / 46`, reward `0.0`.
  - `ctrl2_standalone_bypass`: `17 / 46`, reward `0.0` (fails `independent_probe` + all 28 accuracy SLAs).
  - `ctrl3_decoupled_static`: `10 / 46`, reward `0.0`.
  - `ctrl4_strong_competent` (bipolar `P` + IRLS quadratic `B0` + robust IRLS pilot `G` + scout/dup-tap isotropic kernel): `37 / 46`, reward `0.0` — fails **9 checks across 5 families** (`Susceptibility` all 5 axes, `Coupling` NG, `Intermittent` Field, `Reposition` NG, `Pooled` NG).
  - `ctrl5_strong_l2pilot_nocov`: `43 / 46`, reward `0.0` — fails **3 checks across 3 families** (`Coupling`, `Susceptibility`, `Pooled`).
  - `ctrl6_r0_winner` (Round 0 winning solver): `10 / 46`, reward `0.0` — fails physical bounds and all 35 SLAs.
  - `ctrl7_strong_full_diag_mmse`: `45 / 46`, reward `0.0` — fails `Susceptibility_noise_gain`.
- **Direct Ground-Truth Spot-Checks (`tests/verify_suite.py` & `tests/workloads.py` vs. `CONTRACT.md`)**:
  1. **Duplicate-tap correlated local noise gain (`_compute_local_noise_v`)**: Sums `bank[i][:, :, hs == h, :]` across taps mapping to the same clamped index `h = clip(i + j - 2, 0, N - 1)` and evaluates `einsum("loc,cd,lod->l", Bh, cov, Bh.conj()).real / C`, exactly matching `sum_h trace(B_h cov B_h^H) / C` and `sqrt(mean(v))` in `CONTRACT.md`.
  2. **Forward encoding `Y`, clean target `T`, `engine.reconstruct`, and circular gradient `D`**: Confirmed exact Fourier sign/centering agreement between `exp(-2πi g·r)/N` and `fftshift(fft2(ifftshift(maps*img), norm='ortho'))`, post-gain correlated noise `L_cov @ z` matching `E[n n^H] = sigma^2 cov`, `M = |X| > 0.08`, and `img - np.roll(img, 1, axis=...)` matching current-minus-previous circular finite differences.
  3. **All-84-Scan Contract Invariant Verification**: Independently generated all 84 hidden scans from `tests/workloads.py` inside `bmebench-base-imaging-gpu:arm64` and verified zero violations across every contract guarantee:
     - `max|F| = 54.74 <= 65.0` Hz
     - `max|Re(log G)| = 0.3935 <= 0.40`, `max|Im(log G)| = 0.8677 <= 0.87`, `max|sum(log G)| = 9.16e-16`
     - Navigator patterns strictly `{all-5, (0,3), (1,4)}` with `max_p5 = 0.407 < 0.50` (strictly majority 2-echo pairs)
     - `cov` Hermitian, unit diagonal, strictly PD (`min_eig = 0.0474 > 0`)
     - `reference` / `moving` unit sum-of-squares (`<= 1.11e-15`), `min |M| = 257` pixels, valid `te` and `times`.

---

## 5. Verification of Role B's Native Harbor 0.28.0 Receipts

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-288-magneticreso-fast-reconstruction-o-{oracle,nop}` (both generated strictly after the latest task file timestamp `2026-12-31 20:00:33 +0800`):

- **`oracle`** (`bme-288-magneticreso-fast-recons__qTcM2HE`, `20:01:47 +0800`):
  - `verifier/reward.txt = 1.0`, `result.json` has `exception_info: null`, `verifier_result.rewards = {"reward": 1.0}`.
  - `verifier/results.json`: **`46 / 46` passed** (`0` failures), full 84-scan + repeat + probe execution.
  - Elapsed: **`67.157 s`** (`8.9x` below `600 s` Harbor timeout; `8.0x` below `540 s` suite budget).
  - Peak memory: **`652.86 MiB`** (`560.13 MiB` scanner + `92.73 MiB` worker `<= 3072 MiB`).
  - **Fair Oracle Headroom**: All 35 continuous SLAs have `>= +17.4%` headroom (minimum `+17.4%` on `Susceptibility_detail`: `0.08424 / 0.102`; Pooled margins `+22.0%` to `+30.6%`).
- **`nop`** (`bme-288-magneticreso-fast-recons__RpuWRrf`, `20:02:37 +0800`):
  - `verifier/reward.txt = 0.0`, `result.json` has `exception_info: null`, `verifier_result.rewards = {"reward": 0.0}`.
  - `verifier/results.json`: **`6 / 46` passed** (`40` failures — probe, worker execution, bounds, determinism, and all 35 SLAs fail cleanly).

---

## 6. Final Decision

All Iron Law, Real-BME-Systems authenticity, anonymity, fairness, control discrimination, and Harbor 0.28.0 verification gates pass with zero defects. **Approved as `ready_for_luna` (score 96).**
