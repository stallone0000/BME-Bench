# Role C Independent Audit Report — `bme-304-midl-fluenceformer-transformer-dri`

**Verdict**: `ready_for_luna`  
**Audit Score**: `95 / 100`  
**Real Defects**: `0`

---

## 1. Strict 2025–2026 Paper + Official Upstream Repo Verification — PASS
- **Publication Year & Full-Text Paper**:
  - `seed_spec.json` confirms `pub_year = 2026` (MIDL 2026, arXiv `2512.22425v2`, 5 March 2026).
  - `paper.pdf` exists (valid PDF 1.7, 16 pages, 2,294,942 bytes, verified via `pdfinfo`).
  - `paper.txt` exists (`44,024` chars >= `14,000` chars threshold) with full paper text matching title and authors.
  - `PROVENANCE.md` explicitly maps paper sections, equations, figures, and tables (§§2.1–2.2.1 (1)–(3) Fig 1, §2.2.2 (4)–(6) §§2.4–5, Fig 1 Tables 2–3/5, §2.3 (7)–(11) Table 6, §§3.1–3.5 Tables 1/4 Fig 4) to upstream files (`dataset.py`, `run_train_and_infer.py`, `utils.py`, `config.py`, `predict_save.py`, `models/builders.py`, `models/custom_nets.py`, `losses.py`, `train_eval.py`) and documents every adaptation into `environment/`.
- **Upstream Repository & Substantive Critical-Path Integration**:
  - `upstream-repo/` exists with exact `HEAD` commit `804ec7799cca82d5341d2c8045943b27b62ce4a1`, matching `seed_spec.json` and `PROVENANCE.md`.
  - Direct source-code inspection confirms substantive upstream adaptation:
    - `environment/network.py` adapts `models/custom_nets.py` (`_gn`, `PoolMHSA2D`, `NNFormer2D` -> `FieldNet` with bottleneck `PoolMHSA2D` wired in).
    - `environment/losses.py` adapts `losses.py` (`corr_loss`, `pafr_loss` -> `field_loss`).
    - `environment/predict.py` adapts `utils.py:deg2vec` and `predict_save.py:predict_patient_9_fluences` (5-channel `[anatomy(3), sin(θ), cos(θ)]`, frozen `field.f32`, ReLU output).
    - `environment/predict_save.py` adapts `predict_save.py:align_pred_to_gt` and exposes the inference-time `recover(...)` entry point.
  - Critical execution path lock: `tests/run_verifier.py` enforces exact SHA-256 locks (`tests/frozen_hashes.json`) on `predict.py`, `network.py`, `losses.py`, and `field.f32` (all 4 verified byte-identical to `environment/*`) and executes `predict.py:predict_patient_9_fluences` on every hidden case (`ctrl2_standalone_bypass == 0.0`).

---

## 2. Day-1 Anonymity & Hygiene Check — PASS
- Exhaustive case-insensitive scans across `tasks/bme-304-midl-fluenceformer-transformer-dri/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **zero** leaks of:
  - Paper title, authors, affiliations, venue (`MIDL`/`PMLR`), DOI, arXiv/bioRxiv ID, or GitHub/GitLab URLs.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `environment/LICENSE` contains clean generic Apache-2.0 boilerplate (`Copyright [yyyy] [name of copyright owner]`) with no author attribution leak.
- `task.toml` has `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Compliance — PASS
- **Authentic Biomedical Engineering Computation**: Genuine nine-field pelvic IMRT radiotherapy fluence recovery problem combining 3D anatomical voxel grids (`12×32×32` at 5 mm), heterogeneous tissue densities (soft tissue, femoral heads / high-density hip prosthesis `rho=2.45`, low-density rectal gas `rho=0.12–0.28`), radiological depth ray-integration along `(-sin θ, cos θ)`, finite lateral/longitudinal pencil-beam CSR dose-influence operator `A` (`12288×1728`), physical MLC aperture-modulated fluence `F = aperture * M`, frozen angle-conditioned transformer-augmented CNN prior (`FieldNet`), blind beam permutation + lateral reflection + 2D planar log-gain calibration under multiplicative/additive noise + impulses + missing detector columns, and recalculated 3D target/OAR dose-volume clinical safety quantiles (`D95`, `D2`).
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, caps BLAS/Torch threads to 2, and runs 100% offline deterministically on CPU.
  - Peak worker RSS is `652.76 MiB` (well within `<= 3 GiB`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination — PASS
- **Non-triviality & Zero Recipe Leakage**: Coupled combinatorial (`9! × 2^9` permutation/flip) + continuous (27 planar log-gain parameters + 1728 beamlets under sparse outlier-contaminated 3D dose) non-convex inverse problem. Neither self-fuzzable nor self-certifiable convex KKT. `CONTRACT.md` specifies exact coordinates, units, corruption model, and scoring formulas without leaking solver recipes.
- **Solution Integrity**: `solution/solve.sh` only copies `solution/predict_save.py` to `/workspace/predict_save.py`; zero `/tests` references anywhere in `solution/` or `environment/`.
- **Wrong Controls Verified** (from `b-controls/logs/`):
  - `ctrl1_nop`: `0.0` (`7/160` passed).
  - `ctrl2_standalone_bypass`: `0.0` (`0/1` passed; caught immediately by SHA-256 frozen-file lock).
  - `ctrl3_decoupled_pure_dose`: `0.0` (`154/160` passed; fails `field`, `grad`, `struct` across `12/12` regimes).
  - `ctrl4_strong_competent`: `0.0` (`154/160` passed; genuinely competent full pipeline with NaN interp + 3×3 nanmedian despiking + flip-aware Hungarian + Huber scalar gain + joint Huber dose/draft MAP + PTV normalization, failing `grad`/`struct` across all `12/12` regimes and `field` across `8/12` regimes due to omitting 2D planar log-gain tilt and coupled calibration-inversion).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Needed) — PASS
Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Checksum & Timestamp Integrity**: Latest edit in `tasks/bme-304-midl-fluenceformer-transformer-dri/` was `tests/phantom_gen.py` at `2026-12-31T11:22:46Z`; Harbor `oracle` started at `11:22:48Z` and `nop` at `11:24:48Z`, both with identical `task_checksum = fc20b332dd59fc6ea9559c8fa378c9ff1eb809f0894204c8c58130c9c7d3941f`.
- **Harbor `oracle` (`bme-304-midl-fluenceformer-trans__bJbv9wg`)**:
  - `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: `160/160` checks passed across all 12 hidden regimes (`144` cases) + `12` quantitative locks + `2` integrity/contract checks + `2` repeatability/resource checks.
  - Elapsed: `82.899 s` (`7.24x` margin under `600.0 s` timeout), peak RSS `652.76 MiB`, reversed-order fresh-worker repeatability `max_abs_diff = 0.0`.
- **Harbor `nop` (`bme-304-midl-fluenceformer-trans__2ta3fgt`)**:
  - `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null`, `reward_valid: true`.
  - `verifier/results.json`: `7/160` checks passed, `153` failed across all 12 regimes and all 12 quantitative locks.
- **Fair Oracle Headroom (Every Continuous SLA >= 15%)**:
  - `field`: pooled `0.045247 / 0.057000` (`+20.6%`), regime max `0.050997 / 0.062000` (`+17.7%`).
  - `grad`: pooled `0.127740 / 0.175000` (`+27.0%`), regime max `0.141117 / 0.180000` (`+21.6%`).
  - `struct`: pooled `0.001320 / 0.001920` (`+31.2%`), regime max `0.001637 / 0.002250` (`+27.2%`).
  - `energy`: pooled `0.017882 / 0.021500` (`+16.8%`), regime max `0.020592 / 0.027200` (`+24.3%`).
  - `dose`: pooled `0.004960 / 0.006250` (`+20.6%`), regime max `0.005689 / 0.007050` (`+19.3%`).
  - `tdist`: pooled `0.002042 / 0.003370` (`+39.4%`), regime max `0.002230 / 0.003750` (`+40.5%`).
  - `safety` (`max(|ΔD95|, |ΔD2|)`): max across 144 cases `0.011779 / 0.021000` (`+43.9%`).

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`) — PASS
Spot-checked 4 tricky assertions directly between `CONTRACT.md` and `tests/{phantom_gen.py,run_verifier.py,isolated_worker.py}`:
1. **Gantry Geometry & Lateral Reflection**: `phantom_gen.py` uses `PX/PY = 5*(i-15.5)`, `PZ = 5*(z-5.5)`, `UC = 5*(u-7.5)`, incident direction `(-sin θ, cos θ)` (stepping `-dist*(dx,dy)` upstream for radiological depth), lateral axis `(cos θ, sin θ)`, and `fb[:, ::-1]` for reflection along `u` without changing `z` — exact match to `CONTRACT.md`.
2. **Correlation Structure Error & Gradient TV**: `run_verifier.py:_score_case` computes exact float64 per-beam mean-subtracted `(p·q)/(sqrt((p·p)(q·q) + 1e-8) + 1e-8)` and unnormalized in-grid forward differences along `u` and `z` (`V(R)/V(F)`) — exact match to `CONTRACT.md`.
3. **Linear-Interpolated `D95`/`D2` Quantiles**: `_interp_quantile` sorts ascending in float64 and interpolates at zero-based `(n-1)*q` for `q=0.05` (`ptv`) and `q=0.98` (`organ`), with inclusive `<= 0.021` — exact match to `CONTRACT.md`.
4. **Isolated Worker & Output Bounds**: `isolated_worker.py` runs via `python3 -I` with `/workspace` appended, enforces plain `np.ndarray`, shape `(9,12,16)`, native `float32`/`float64`, finiteness, exact `[0, 4]` bounds, and `run_verifier.py` enforces reversed-order fresh-process stateless repeatability.

**Non-blocking note**: `solution/predict_save.py` omits a trailing `.clip(0, 4)` after dividing by `(A @ x)[ptv.ravel()].mean()`, though all 144 hidden cases remain well inside `[0, 4]` and pass cleanly.
