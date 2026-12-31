# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 2)

- **Task ID**: `bme-182-neurips-from-heartbeat-to-cardioch` (Theme: `T06_CPS`, Stack: `physics-robotics`)
- **Platform**: DGX Spark (`linux/arm64`, Docker + Harbor 0.28.0)
- **Verdict**: `ready_for_luna`
- **Audit Score**: **98 / 100** (0 defects)

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification

- **Seed & Manuscript**: [`seed_spec.json`](file:///data/shared/benchmarks/bme-bench/authoring/bme-182-neurips-from-heartbeat-to-cardioch/seed_spec.json) confirms `pub_year = 2026` (NeurIPS 2026). Both [`paper.pdf`](file:///data/shared/benchmarks/bme-bench/authoring/bme-182-neurips-from-heartbeat-to-cardioch/paper.pdf) (valid 25-page LaTeX/pdfTeX PDF) and [`paper.txt`](file:///data/shared/benchmarks/bme-bench/authoring/bme-182-neurips-from-heartbeat-to-cardioch/paper.txt) (**88,218 bytes**, well above the 14,000-char minimum) exist on disk.
- **Provenance Mapping**: [`PROVENANCE.md`](file:///data/shared/benchmarks/bme-bench/authoring/bme-182-neurips-from-heartbeat-to-cardioch/PROVENANCE.md) maps manuscript sections, equations, figures, and tables (§1 Fig. 1, §3 Eqs. 1–11, §4 Tables 1–3, §5 & A.1–A.7) to 13 concrete upstream repo files (all 13 verified present on disk), includes the upstream MIT license notice, and explicitly documents the Round 1 and Round 2 executable boundaries.
- **Upstream Repo & Critical-Path Source Integration**:
  - `upstream-repo/` exists on disk with exact git HEAD `0a9da5232b6902dccf2fcf3db0a50019fe4c8745` matching `seed_spec.json`.
  - Executing [`prove.py`](file:///data/shared/benchmarks/bme-bench/authoring/bme-182-neurips-from-heartbeat-to-cardioch/prove.py) confirms `Identical executable syntax trees _delay_descriptor_wave_spec _fourier_features` between `upstream-repo/src/model/ecg_mesh_model.py::DelayWaveECGEncoderV4` and [`environment/ecg_mesh_model.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/environment/ecg_mesh_model.py)`::Encoder`.
  - Both upstream PyTorch FFT wavelet spectral delay operators sit directly on the critical execution path (`Encoder.condition` invoked inside `phantom.render` for forward physics synthesis and prediction grading). Role B's `ctrl2_standalone_bypass` confirms tampering/bypassing fails with `reward = 0.0` (caught by 5 integrity/isolation checks plus all 42/42 accuracy SLAs).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Regex Audit across `tasks/bme-182-neurips-from-heartbeat-to-cardioch/`**: Zero occurrences of paper title (`cardiochoreography`), repo slug (`time2track`), author/handle names (`chrisa142857`, `ziquan`, `tingting`, `guorong`), venue (`neurips`), DOIs, URLs (`github.com`, `gitlab.com`, `arxiv`, `biorxiv`), dataset/backbone identifiers (`ukbiobank`, `physiowave`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups/paths (`labdata`, `/data/shared`), or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Artifacts & Hygiene**: Zero symlinks, archives, or weight blobs inside `tasks/bme-182-neurips-from-heartbeat-to-cardioch/`.
- **Metadata**: [`task.toml`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/task.toml) has `author_name = "BME-Bench"`, `category = "T06_CPS"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**: Online two-stage cyber-physical inverse problem coupling:
  1. Dual-path echoed 12-lead ECG waveform deconvolution with stationary AR(1) electronics noise, polynomial/trigonometric baseline drift, random bursts, trigger-straddling gaps, persistent channel outages (including Lead II), and 4D contact faults (`acquisition.py`);
  2. Joint online Bayesian filtering over 40 concurrent ventricular rigs × 20 ticks (`ecg_mesh_model.py` + `phantom.py`) coupling the upstream PyTorch multiscale spectral delay/phase encoder to a 192-vertex electromechanical ventricular wall, discrete rotating collar registration (`m ∈ {-3..+3}`) via wrapped optical interferometric fringes with uniform outliers, stateful eccentric carrier strain relaxation (`c = a c_prev + (1-a) u + 1.85 (R - R_prev) e_1 + ε`), wrapped phase-encoded mechanical tags with track offsets and broad outliers, and retained cyclic viscous mechanical work (`D = 0.78 D_prev + W`).
- **Container & Runtime Compliance**: [`environment/Dockerfile`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/environment/Dockerfile) builds cleanly from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-thread BLAS/OpenMP/PYTHONDONTWRITEBYTECODE env vars, runs 100% offline deterministically on 2 CPU cores, and stays well within the `<= 3 GiB` memory limit (`1954.71 MiB` total VmHWM across scorer + both workers, `<= 2160 MiB` contract cap) and time limit (`105.441 s` vs `570 s` internal / `600 s` outer).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **No Algorithm Leaks & Non-Triviality**: [`CONTRACT.md`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/environment/CONTRACT.md) specifies only physical forward equations, observation error laws, online protocol, physical limits, and metric ceilings without leaking closed-form solver recipes. The task is a coupled non-convex, mixed discrete-continuous online filtering problem (not a self-fuzzable exact-output puzzle or convex KKT problem).
- **Oracle Cleanliness**: Audited [`solution/solve.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/solution/solve.sh), [`solution/frontend.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/solution/frontend.py), and [`solution/inverse.inc`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/solution/inverse.inc) — genuine AR(1)-whitened Cauchy IRLS Stage 1 + optical fringe mixture localization and 31-state `(x, u, c)` cavity-mixture Gauss-Newton/EKF Stage 2. Zero `/tests/` reads, zero lookahead, zero hardcoded seeds.
- **Role B Discrimination Controls (`b-controls/results/*.json`)**: Verified all 5 private controls fail `0.0`:
  - `ctrl1_nop`: `reward = 0.0` (12/23 passed).
  - `ctrl2_standalone_bypass`: `reward = 0.0` (19/66 passed; caught by 5 integrity/isolation checks: `ecg_mesh_model_prefix_preserved`, `encoder_calibration_probe_pre`, `encoder_calibration_probe_post`, `audit_events_and_child_cpu`, `workspace_unmodified`, plus fails all 42/42 accuracy SLAs).
  - `ctrl3_decoupled_static`: `reward = 0.0` (24/66 passed; fails all 42/42 accuracy SLAs across all 6 regimes + pooled).
  - `ctrl4_strong_competent_baseline`: `reward = 0.0` (24/66 passed; verified genuine full AR(1) echo IRLS + optical fringe localization + 28-state `(x, u)` EKF + wrapped mechanical tags, fails all 42/42 accuracy SLAs across all 6 regimes + pooled).
  - `ctrl5_r1_winner`: `reward = 0.0` (24/66 passed; archived Round-1 winning strategy fails all 42/42 accuracy SLAs across all 6 regimes + pooled).

---

## 5. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

Verified tricky hidden assertions directly across [`tests/canonical.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/canonical.py), [`tests/regimes.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/regimes.py), [`tests/grade.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/grade.py), and [`tests/worker_stage.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/worker_stage.py):

1. **Dual-path echo & contact electrical fields**: `np.roll(V[:, l, :], k_l, axis=-1)` implements `V[l, (n - tap[l]) % 600]` identically to `CONTRACT.md`; `R_cur` is right-handed active rotation about `+z`; `reseat_jump = 1.85 * (R_cur - R_prev) @ [1,0,0]`; `c_collar = R.T @ c`; `artifact = (response @ c_collar).reshape(B, 4, 5)`; rotated basis `basis(ANGLE + theta)` applied to `x[:, :4, :]`. All 6 regimes respect every parameter interval stated in `CONTRACT.md`.
2. **Mechanical registration & cyclic work**: `v_phys = 24*(v//24) + (v+m)%24` used for `canon.tracks`; unfolded `z = ideal + 1.25 * dot(beam, u) + offset + point + broad` wrapped via half-open `[-span, span)`; cyclic velocity `(np.roll(xyz, -1, axis=1) - xyz) / 0.024` yields `W = 0.024 * sum(v^2)` and `D = 0.78 * D_prev + W` through all resets.
3. **Orientation, area & ceilings**: Primary triangle cross product `C1 = (p01 - p00) × (p10 - p00)` and complementary cross product `C2 = (p10 - p11) × (p01 - p11)` both match `CONTRACT.md` vertex ordering; hard limits (`|x| <= 6`, `disp <= 24 mm`, `step <= 3.5 mm`, `dot(C1, C1_0) > 0`, `dot(C2, C2_0) > 0`) and all 42 numerical ceilings (`REGIME_CEILINGS` + `POOLED_CEILINGS`) match `CONTRACT.md` bit-for-bit.
4. **Canonical integrity**: `PHANTOM_SHA256` (`1fba7d5787b33f916cdeee7223aa5e115d7071c4788629f1bd041db897a4b083`) matches `sha256sum environment/phantom.py`; `worker_stage.py` enforces read-only NumPy inputs, PEP 578 audit hook, separate Stage 1 / Stage 2 persistent processes, and reverse-order replay determinism (`<= 1e-10`).

---

## 6. Verified Native Harbor 0.28.0 Receipts

Both receipts were generated strictly after the latest `tasks/` edits (`tasks/` latest mtime `2026-12-30 16:49:43`, Harbor oracle finished `17:00:57`, Harbor nop finished `17:01:31`):

- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-182-neurips-from-heartbeat-to-cardioch-oracle/bme-182-neurips-from-heartbeat-t__EjsC6ci`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: **66 / 66** checks passed across all 9 families (`integrity_and_isolation` 12/12, `short_edge_cases_and_replay` 6/6, 6 graded regimes 7/7 each, `pooled_sla` 6/6); `elapsed_sec = 105.441 s`; `total_vmhwm_mib = 1954.71 MiB`.
  - **Fair Oracle Headroom**: Minimum across all 42 continuous SLA checks is **16.67%** (`regime_tp176` `metric_change`), maximum **26.34%**, pooled headroom **16.84%–21.13%** (`>= 15%` everywhere).
- **NOP** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-182-neurips-from-heartbeat-to-cardioch-nop/bme-182-neurips-from-heartbeat-t__krSsKqz`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: **12 / 23** passed (11 failed on `NotImplementedError`); `elapsed_sec = 3.516 s`; `total_vmhwm_mib = 1217.22 MiB`.

---

## Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, anti-shortcut, discrimination, and Harbor 0.28.0 receipt checks pass with **0 defects** and **score = 98**. Approved as `ready_for_luna`.
