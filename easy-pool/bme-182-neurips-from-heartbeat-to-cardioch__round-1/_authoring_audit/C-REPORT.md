# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-182-neurips-from-heartbeat-to-cardioch` (Round 1)

**Verdict**: `ready_for_luna` | **Score**: `97 / 100` | **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Upstream Repo Verification
- **Publication Year & Full Text**:
  - `seed_spec.json` confirms `pub_year = 2026` (NeurIPS 2026, *"From Heartbeat to Cardiochoreography: A Mechanics Foundation Model for Individualized 4D Cardiac Motion Generation Conditioned on Electrophysiology"*).
  - `authoring/.../paper.pdf`: valid PDF 1.5 document on disk (`2,531,309` bytes, 25 pages).
  - `authoring/.../paper.txt`: `87,315` characters on disk (`>= 14,000` chars requirement satisfied).
- **Provenance Mapping (`PROVENANCE.md`)**:
  - Maps concrete manuscript sections/equations/figures/tables (§1 Fig. 1, §3 Eqs. 1–11, §3.1 Eqs. 4–9, §4 Tables 1–3, Figs. 2–6, Appendices A.1–A.7) to exact upstream repo files and symbols (`src/model/ecg_mesh_model.py:DelayWaveECGEncoderV4`, `generate_4d_heart.py`, `eval_vertex_multiscale.py`, `eval_facearea_multiscale.py`, `src/pipeline_ecg.py`, etc.), clearly delineates the Round 1 extensions (fixture lever, viscoelastic carrier retention, wrapped phase-encoded displacement tags, beat-increment error, all-pairs delay metric), and privately retains the MIT copyright notice.
- **Official Upstream Repo & Critical-Path Execution**:
  - `authoring/.../upstream-repo/` exists with exact `git rev-parse HEAD` = `0a9da5232b6902dccf2fcf3db0a50019fe4c8745`, matching `seed_spec.json` `head_sha`.
  - Executed `authoring/.../prove.py` independently: confirmed AST-identical `_delay_descriptor_wave_spec` and `_fourier_features` between `upstream-repo/src/model/ecg_mesh_model.py:DelayWaveECGEncoderV4` and `tasks/.../environment/ecg_mesh_model.py:Encoder`.
  - Critical-path integration confirmed: `Encoder.condition` drives both forward rendering (`phantom.render`) and inverse tracking refresh (`solution/inverse.inc`), verified by `workspace_integrity` (`encoder_prefix_preserved`, `encoder_condition_unmodified`) and `ctrl2_standalone_bypass == 0.0` (`20/64` checks, failing `workspace_integrity` and all 6 regimes + pooled SLA).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit
- **Agent-Visible & Task-Tree Scans (`tasks/bme-182-neurips-from-heartbeat-to-cardioch/`)**:
  - Full recursive regex scan confirmed **0 matches** for paper title, authors (`ziquan`, `tingting`, `guorong`), venue (`neurips`), DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, upstream repo/backbone names (`time2track`, `chrisa142857`, `cardiochoreography`, `physiowave`, `ukbiobank`, `ukb`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Zero symlinks and zero hidden dotfiles in `tasks/bme-182-neurips-from-heartbeat-to-cardioch/`.
  - All 8 public file SHA-256 digests independently re-hashed and matched `PUBLIC-HANDOFF.md` byte-for-byte.
- **`task.toml` Metadata**:
  - Confirmed `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T06_CPS"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and **no `[verifier.environment]`**.

---

## 3. Real-BME-Systems Authenticity & Infrastructure Audit
- **Biomedical Engineering Authenticity**:
  - Genuine coupled cardiopulmonary cyber-physical inverse problem: online 12-lead ECG acquisition (600 samples at 500 Hz, AR(1) colored noise, baseline wander, contact faults with negative gain bias, bursts, trigger-straddling gaps, persistent channel outages including reference lead II) coupled via the upstream PyTorch multiscale wavelet-delay `Encoder` to a 4D (50-frame × 192-vertex) ventricular surface deformation model, viscoelastic electrode-carrier relaxation (`c_t = a c_{t-1} + (1 - a) u_t + eps_c`), mechanical probe lever (`1.25 * dot(beam, u)`), wrapped phase-encoded displacement tag tracks, and hard geometric/kinematic physical invariants.
  - Not a synthetic stdin/stdout JSONL puzzle and not a generic black-box ML `.fit()` wrapper.
- **Container & Execution Constraints**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, pins single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`), and runs 100% offline deterministically on CPU.
  - Resource footprint well within limits: sum of Linux `VmHWM` across Stage 1, Stage 2, and scorer processes is `1734.41 MiB <= 2160.0 MiB` (`<= 3 GiB` cap), runtime `58.106 s <= 570.0 s` (`9.8×` contract budget headroom, `10.3×` Harbor `600 s` timeout headroom).

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit
- **No Algorithm Leakage / Anti-Shortcut**:
  - `environment/CONTRACT.md` specifies exact sensor equations, data shapes/dtypes, physical limits, high-electrical-load classification, and scoring formulas with **zero algorithmic recipes** (no mention of whitening, IRLS, cavity EP, Schur complement, EKF/smoother, or unwrapping strategy).
  - Problem is genuinely non-convex (wrapped phase-encoded displacement observations + nonlinear `tanh`/`sin^2`/`cos^2` ventricular kinematics + discrete-mixture contact faults + coupled hidden viscoelastic carrier/fixture dynamics).
- **Oracle Solution Integrity (`solution/solve.sh`, `frontend.py`, `inverse.inc`)**:
  - Clean, self-contained two-stage physics-based estimator (whitened matched-filter grid search + Huber Gauss-Newton IRLS in Stage 1; 31-D `(x, u, c)` coupled causal Bayesian filter with cavity leave-one-lead-out fault classification, periodic `Encoder.condition` refresh, wrapped-tag residual unwrapping, and Schur-complement track offset elimination in Stage 2). Zero `/tests/` access, zero cheating.
- **Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **State & Sensor Equations (`tests/regimes.py`)**: Verified `innov_x` spatial-column covariance `(1 - r^2) cov`, `u` innovation `(1 - d^2) I_3`, `c = a c_{t-1} + (1 - a) u + 0.035 eps_c`, `x_obs4 = x[:4] + (response @ c).reshape(4, 5)`, fault mean `[0, 0, -0.20, -0.20]` & std `[5, 10, 0.29, 0.32]`, `p_fault in [0.18, 0.28]`, exact stationary AR(1) covariance `sigma^2 * ar^|i-j|`, bursts (`p in [0.05, 0.10]`, length `14..37`, std `0.28..0.55`), gaps (`0.065`, length `16..43`), broad outliers (`p in [0.05, 0.10]`, std `3.8`), and wrapped `tags in [-span, span)` with constant per-track `span` match `CONTRACT.md` exactly.
  2. **Metric Formulas & High-Load Rule (`tests/ref_model.py`, `tests/regimes.py`, `tests/verify.py`)**: Verified per-rig/tick RMS followed by arithmetic mean over ticks & rigs and unweighted pooling over 6 regimes; pairwise delay `2 * (lag_hat - lag_true)` over all 66 pairs `i < j` and 3 detail levels; cyclic velocity `(xyz[f+1] - xyz[f]) / 0.024` with Euclidean vector norm (no `/3`); ordered facet cross product `C = e1 x e2` relative norm error normalized by `||C_true(frame 0)||`; high electrical load `(n_outages >= 2) or (p_burst >= 0.10)` applying `0.01015 mV` / `0.01115 mV` ceilings to Regimes 3 and 4 only; and all 4 hard physical limits (`|x| <= 6`, disp `<= 24 mm`, step `<= 3.5 mm`, `dot(C, C_0) > 0`).
  3. **Prefix & Determinism Guards (`tests/verify.py`, `tests/worker.py`)**: Verified trailing-whitespace-tolerant prefix matching before `    def recover(`, byte-identical `phantom.py` SHA-256, audit hooks blocking `/tests`/`/logs`/writes/subprocesses, strict read-only NumPy inputs, and reverse-order replay `A, B, B, A` (`max |dx| <= 1e-10`).
- **Oracle Headroom**:
  - All 6 pooled continuous metrics sit in **+17.9% to +23.6%** headroom (`>= 15%` required):
    - Voltage: `0.007794 <= 0.009650` (**+19.2%**)
    - Voltage change: `0.008195 <= 0.010500` (**+22.0%**)
    - Pairwise delay: `1.323894 <= 1.612000` (**+17.9%**)
    - Position: `0.168864 <= 0.220000` (**+23.2%**)
    - Velocity: `0.852235 <= 1.100000` (**+22.5%**)
    - Relative area: `0.006379 <= 0.008350` (**+23.6%**)
- **Discrimination Controls (`authoring/.../b-controls/*/results.json` independently verified)**:
  - `nop` (Harbor): `0.0` (`5/6` checks).
  - `ctrl2_standalone_bypass`: `0.0` (`20/64`, fails `workspace_integrity` + all 6 regimes + pooled SLA).
  - `ctrl3_decoupled_static`: `0.0` (`22/64`, fails all 6 regimes + pooled SLA).
  - `ctrl4_r0_winning_strategy` (archived Round 0 winning strategy): `0.0` (`22/64`, fails all 6 regimes + pooled SLA by 213%–671%).
  - `ctrl5_strong_static_carrier` (strong joint `(x, u)` EKF + global 3D unwrap, static `c = u`): `0.0` (`22/64`, fails all 6 regimes + pooled SLA by 52%–263%).
  - `ctrl6_strong_local_unwrap` (strongest 31-D viscoelastic `(x, u, c)` EKF + fault EM + Woodbury + broad EM, local unwrapping): `0.0` (`32/64`, fails all 6 regimes + all 6 pooled metrics).

---

## 5. Verified Native Harbor 0.28.0 Receipts
- **Oracle Job** (`synth/b-verify-jobs/bme-182-neurips-from-heartbeat-to-cardioch-oracle/bme-182-neurips-from-heartbeat-t__2pG4Tqg`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `n_errored_trials: 0`
  - `verifier/results.json`: `64/64` passed across all 9 hidden families (`fatal_error: null`, `elapsed_sec: 58.106`, `total_vmhwm_mib: 1734.41`, `replay_diff_A: 0.0`, `replay_diff_B: 0.0`, `stage1_stdout_len: 0`, `stage2_stdout_len: 0`, `violations: []`).
- **NOP Job** (`synth/b-verify-jobs/bme-182-neurips-from-heartbeat-to-cardioch-nop/bme-182-neurips-from-heartbeat-t__TGtnYUf`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `5/6` passed (clean `NotImplementedError` caught in `stage1`).

---

## Final Decision
All hard gates (2026 full-text paper & exact upstream repo grounding, zero anonymity leaks, authentic real-BME-systems computation, 100% contract fairness, strong oracle headroom, decisive failure of R0 strategy + two strong R1 baselines + standalone bypass, and valid native Harbor 0.28.0 `oracle=1.0`/`nop=0.0` receipts) pass with **0 defects**. Approved **`ready_for_luna`** with score **97/100**.
