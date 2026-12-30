# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-182-neurips-from-heartbeat-to-cardioch`)

- **Task ID**: `bme-182-neurips-from-heartbeat-to-cardioch` (`T06_CPS`, stack: `physics-robotics`)
- **Audit Verdict**: `ready_for_luna` (**Score: 96 / 100**, **0 defects**)

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (PASS)
- **Publication year**: `pub_year = 2026` (NeurIPS 2026) verified in `seed_spec.json`.
- **Full-text artifacts on disk**:
  - `paper.pdf`: Valid PDF v1.5, 25 pages.
  - `paper.txt`: 88,218 bytes (`>= 14,000` chars required).
- **Upstream repository**:
  - `upstream-repo/` exists on disk; `git rev-parse HEAD` verified exact match `0a9da5232b6902dccf2fcf3db0a50019fe4c8745` against `seed_spec.json` and `PROVENANCE.md`.
- **Provenance mapping**:
  - `PROVENANCE.md` maps concrete manuscript sections, equations, figures, and tables (§1 Fig. 1, §3 Eqs. 1–11, §3.1 Eqs. 4–9, §4 Tables 1–3, Figs. 4–6, §5, A.1–7) to upstream source files (`generate_4d_heart.py`, `src/model/ecg_mesh_model.py`, `eval_vertex_multiscale.py`, `eval_facearea_multiscale.py`, etc.), documents exact executable boundary, and preserves the upstream MIT license privately.
- **Substantive critical-path integration**:
  - Executed `prove.py`: confirmed **identical executable ASTs** for `_delay_descriptor_wave_spec` and `_fourier_features` between upstream `DelayWaveECGEncoderV4` (`upstream-repo/src/model/ecg_mesh_model.py`) and task `environment/ecg_mesh_model.py:Encoder`.
  - Both operators run on the critical forward/scoring path (`Encoder.condition` -> `phantom.encode` -> `phantom.render` / `phantom.positions` / `phantom.tracks`) and inside Stage-2 recovery.
  - Role B's `c2_standalone_bypass` control scored `0.0` (`21/39`, failing all 12 accuracy regimes and all 6 pooled SLAs), proving non-bypassability.

---

## 2. Day-1 Anonymity & Zero Provenance Leaks (PASS)
- Case-insensitive full-tree scan across `tasks/bme-182-neurips-from-heartbeat-to-cardioch/` (covering `instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for:
  - Paper title, authors, venue, repo handle, URLs, DOIs, arXiv/bioRxiv IDs, dataset/backbone names (`neurips`, `cardiochoreography`, `time2track`, `chrisa142857`, `ziquan`, `tingting`, `guorong`, `arxiv`, `biorxiv`, `github.com`, `gitlab.com`, `doi.org`, `ukbiobank`, `physiowave`, `heartbeat`) -> **0 matches**.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) -> **0 matches**.
- `task.toml` verified: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.
- Zero hidden files or symlinks inside the task directory; all 8 public files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.

---

## 3. Real-BME-Systems Authenticity & Resource Hygiene (PASS)
- **Dockerfile & runtime**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, sets deterministic single-thread BLAS/OMP variables (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`), and runs 100% offline on CPU.
- **Authentic BME computation**: Coupled electromechanical inverse problem combining 12-lead ECG waveform deconvolution (AR(1) colored noise, harmonic baseline drift, wraparound QRS bursts/outages, joint 4-component asymmetric contact faults) with PyTorch wavelet cross-spectral delay encoding (`Encoder._delay_descriptor_wave_spec`, `_fourier_features`) and a 192-vertex 3D ventricular surface mesh kinematic readout (`phantom.positions`, `phantom.tracks`) observed through sparse directional tissue tracks (track-level bias + 3.8 mm broad outliers) coupled via a non-stationary 5×5 spatio-temporal Gauss-Markov prior.
- **Resource envelope**: Oracle Harbor run completed in `61.40 s` (`<= 570 s` budget; `9.77×` headroom vs `600 s` `verifier.timeout_sec`) with total peak PSS `1887.95 MiB` (`<= 3072 MiB` / 3 GiB limit).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)
- **No shortcut / no recipe leak**: Non-convex, multi-modal, mixture-corrupted spatiotemporal inference across 48 hidden studies (2,304 beats, 12 regimes). `CONTRACT.md` specifies the forward model, noise laws, interfaces, physical limits, and exact scoring formulas without leaking the cavity-Laplace / Schur-complement / block-tridiagonal smoother implementation.
- **Solution cleanliness**: `solution/solve.sh` only installs `frontend.py` into `acquisition.py` and appends `inverse.inc` to `ecg_mesh_model.py` without touching `/tests/` or cheating.
- **Oracle headroom (`>= 15%` across all continuous metrics)**:
  - `voltage_mv`: pooled `0.004955 / 0.0061` (**18.77%**), worst regime `0.006503 / 0.0078` (**16.63%**, `r11_electrical_compound`).
  - `delay_d01_ms`: pooled `0.300048 / 0.405` (**25.91%**), worst regime `0.396225 / 0.511` (**22.46%**, `r11_electrical_compound`).
  - `delay_d2_ms`: pooled `1.870829 / 2.215` (**15.54%**), worst regime `2.378115 / 2.84` (**16.26%**, `r03_colored_ar_noise`).
  - `pos_mm`: pooled `0.185314 / 0.252` (**26.46%**), worst regime `0.201273 / 0.282` (**28.63%**, `r12_multimodal_compound`).
  - `vel_mm_s`: pooled `0.887373 / 1.168` (**24.03%**), worst regime `1.005326 / 1.29` (**22.07%**, `r03_colored_ar_noise`).
  - `rel_area`: pooled `0.007028 / 0.00938` (**25.08%**), worst regime `0.007638 / 0.01055` (**27.60%**, `r12_multimodal_compound`).
- **Competent baseline discrimination**: Verified all 5 Role B private control outputs (`b-controls/outputs/*/results.json`) all return `0.0`, including two genuinely competent baselines (`c4_strong_competent_baseline` and `c5_strong_ar1_nonstat_baseline`, the latter implementing exact AR(1) whitening, baseline projection, template Gauss-Newton, Huber IRLS, exact non-stationary `rho[i]` smoothing, and nonlinear Gauss-Newton on `phantom.tracks`, yet failing all 12 accuracy regimes and all 6 pooled SLAs with `voltage_mv=0.01876`, `pos_mm=0.318`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)
Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle** (`bme-182-neurips-from-heartbeat-to-cardioch-oracle/bme-182-neurips-from-heartbeat-t__nmcNczk`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `39/39` passed (`0` failed), all 15 families passed, `elapsed_sec: 61.403`, determinism canary replay `max_abs_diff = 0.0`, zero stdout violations, zero workspace writes.
- **Nop** (`bme-182-neurips-from-heartbeat-to-cardioch-nop/bme-182-neurips-from-heartbeat-t__zVroKNa`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `6/22` passed (`16` failed), `elapsed_sec: 19.616`.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`) (PASS)
1. **Oriented facet cross-product & relative area (`tests/reference_instrument.py:facet_cross_products`, `check_physical_limits`, `score_study`)**:
   - `e1 = (i, (j+1)%24) - (i, j)`, `e2 = (i+1, j) - (i, j)`, `C = np.cross(e1, e2)` for `i in 0..6`; non-inversion checks `min(dot(C, C[:, :1])) > 0.0`; relative area checks `(||Cp|| - ||Ct||) / ||Ct[:, :1]||` RMS over `(frame, i, j)` per beat. Exact match to `CONTRACT.md`.
2. **Delay exclusion & cyclic velocity norm (`tests/reference_instrument.py:score_study`)**:
   - Delay excludes only channel II (`index 1`), scales signed sample difference by `2.0` ms/sample, splits detail indices `0:2` and `2`. Velocity computes `(np.roll(xyz, -1, axis=1) - xyz) / 0.024` (wrapping frame 49 -> 0) and sums squared Cartesian components without dividing by 3 prior to per-beat RMS. Exact match to `CONTRACT.md`.
3. **Generative noise/fault/boundary laws & prefix integrity (`tests/regimes.py`, `tests/reference_instrument.py:verify_workspace_integrity`)**:
   - Baseline basis `[1, u, cos(pi*u), sin(pi*u)]` (`u = 2n/599 - 1`, stds `[0.13, 0.07, 0.055, 0.055]`), contact fault `N([0,0,-0.20,-0.20], diag([5,10,0.29,0.32]^2))`, stationary AR(1) without wraparound, 8-sample tracks with `bias`, `noise`, and `3.8 mm` broad outliers, plus `phantom.py` SHA-256 and 82-line `Encoder` prefix check all match `CONTRACT.md` and `environment/` identically.

---

## Final Decision
Zero defects found. Approved as **`ready_for_luna`** with score **96 / 100**.
