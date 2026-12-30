# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-167-physicsinmed-magnet-free-proton-th` (Round 1)

**Verdict**: `ready_for_luna`  
**Score**: `96 / 100`  
**Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification
- **Paper Metadata (`seed_spec.json`)**: *"Magnet-free proton therapy with 4D pencil beam delivery optimisation"*, *Physics in Medicine & Biology* (**2026**, `pub_year = 2026`), DOI `10.1088/1361-6560/aeb103`.
- **Full-Text & PDF On Disk**:
  - `authoring/bme-167-physicsinmed-magnet-free-proton-th/paper.txt`: **61,675 chars** (`>= 14,000` required).
  - `authoring/bme-167-physicsinmed-magnet-free-proton-th/paper.pdf`: Valid **PDF 1.7** (`%PDF-`, 5.8 MiB).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation/figure/table mapping linking Paper §§2.1–2.4, §§3.1–3.2, §4.2, Eqs 1–8, Figs 1–4, Tables 1–5, and Supplements A–C to upstream repository files (`Simulations/phantom.py`, `Simulations/lookup_tables.py`, `Simulations/SimuPT.py`, `Configs/doseTopas_170MeV.mha`, `TimeCalculation/SVB.py`, `WeightOptimisation/Optimisation.py`, `WeightOptimisation/utils.py`), plus explicit Round 1 grounding in respiratory gating/repainting and inter-pass synchronization (`paper.txt` lines 106–114, 1295–1324).
- **Official Repository & Critical-Path Integration**:
  - `authoring/bme-167-physicsinmed-magnet-free-proton-th/upstream-repo/` exists with verified `git rev-parse HEAD == ca72f149276d672547b01f92ac36cd3adaf6fa0a` (matching `seed_spec.json` and `PROVENANCE.md`).
  - Substantive upstream code is ported onto the critical execution path: `Environment.generate_beam` (`Simulations/SimuPT.py`), `Lookups.hu_to_rsp` & `beam.dat` extracted from `Configs/doseTopas_170MeV.mha` (`Simulations/lookup_tables.py`), `Point` & `OrderPoints_SVB` (`TimeCalculation/SVB.py`), and `Optimisation.hard_radiation_criterion` & `otimizing_weights` (`WeightOptimisation/Optimisation.py`).
  - Verified by `ctrl2_standalone_bypass`: bypassing `Environment.generate_beam` / `HU_to_RSP` fails `family_02_antibypass_calibration` (`reward = 0.0`, 24/26).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check
- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Regex scan confirmed **zero** leaks of paper title, author names, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, HTTP(S) URLs, or copyright/MIT notices.
  - No task-root `README.md` exists; MIT `LICENSE` is confined to non-public `tests/LICENSE`.
- **Entire task directory (`tasks/bme-167-physicsinmed-magnet-free-proton-th/`)**:
  - Regex scan confirmed **zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, `verifier.timeout_sec = 600.0`, `gpus = 0`, and no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene
- **Domain Authenticity**: Genuine 4D magnet-free proton pencil-beam physics and closed-loop 3-pass treatment planning: piecewise rigid fixed/mobile respiratory anatomy (`z <= 34` fixed with heterogeneous wedge vs `z >= 35` mobile), HU-to-RSP water-equivalent depth ray integration, centered-difference Jacobian volume factor, 3-point Simpson temporal exposure quadrature, Bragg-peak pencil-beam transport (`generate_beam`), non-anticipative respiratory feedback trees (`stage`, `live`), discrete `q/8` pulse fluence quantization (`q in 0..20`), and lumped exponential range-shifter thermal accumulation (`tau = 28,000 ms`).
- **Container & Runtime**:
  - `environment/Dockerfile` uses authorized base image `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`), and runs 100% offline deterministically.
  - Peak planning worker RSS in Harbor oracle run is **994.8 MiB** (`<= 3072 MiB` / 3 GiB ceiling).
  - All 6 unmodified workspace SHA-256 digests and all 3 editable file prefix SHA-256 digests in `tests/verifier.py` were independently re-verified against `environment/**` with 100% exact match.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit
- **Non-triviality & Anti-Shortcut**: Coupled combinatorial discrete scheduling (`N <= 160`, `K <= 4200`, `q/8` integer quantization, shared-ancestor vs branch-specific scenario trees, nonlinear thermal decay interlock, and per-scenario DVH/peak safety bounds). Neither self-fuzzable nor reducible to convex KKT. `CONTRACT.md` specifies exact physics, interfaces, metrics, and thresholds without leaking any optimization algorithm recipe.
- **Fairness & Oracle Headroom**:
  - Every tested invariant, unit, coordinate frame, formula, tolerance, and threshold in `tests/` is derivable from `instruction.md` + `environment/CONTRACT.md`. Zero flaky microbenchmarks.
  - Harbor oracle headroom on all 5 continuous axes ranges from **+25.8% to +36.1%** (pooled) and **+18.3% to +30.0%** (regime-max), comfortably exceeding the `>= 15%` fair headroom bar (binding: regime-max heat at `+18.3%`; Role B's independent blind oracle achieves `+17.7%` to `+30.4%`).
- **Control Discrimination (Verified from `b-controls/r1/control_runs/` JSON receipts)**:
  - `ctrl1_nop`: `reward = 0.0` (`1/22` passed).
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`24/26` passed; fails both `probe_lookup_id_and_kernel` and `probe_hu_to_rsp_scale`).
  - `ctrl3_decoupled_static_naive`: `reward = 0.0` (`9/26` passed).
  - `ctrl4_strong_competent_baseline` (full-`K` continuous L-BFGS-B QP + exact path-heat continuous refit + nearest `q/8` quantization): `reward = 0.0` (`11/26` passed; fails all 6 hidden regimes `0/12`).
  - `ctrl4b_myopic_pass_discrete` (myopic pass-by-pass discrete coordinate descent with exact heat): `reward = 0.0` (`13/26` passed; fails `11/12` cases across all 6 regimes).
  - `ctrl6_r0_archived_winner` (Round 0 `gpt-6.2-sol medium` winning strategy): `reward = 0.0` (`5/22` passed; fails scaled optimizer probe, physics invariants, and all 6 Round 1 regimes).
  - `ctrl5_independent_blind_oracle`: `reward = 1.0` (`26/26` passed).
- **Oracle Cleanliness (`solution/solve.sh` + `*.inc`)**: Pure deterministic NumPy/SciPy implementation of timing, transport, and coupled discrete optimization. Zero `/tests/` access, zero hardcoded answers, zero external state.

---

## 5. Verified Native Harbor 0.28.0 Receipts (Role B)
Inspected artifacts directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle (`bme-167-physicsinmed-magnet-free-proton-th-oracle/bme-167-physicsinmed-magnet-free__Vrx8yTP`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `task_checksum: 46f46c69723f5f2c1431f4b9c6819607f307088af09468b9af8b4d230fac4f36`
  - `verifier/results.json`: **26/26 passed** across all 10 families (`elapsed_sec = 61.47s`, `9.76x` below `timeout_sec = 600.0s`, max worker `5.81s <= 60s`, max RSS `994.79 MiB <= 3072 MiB`, physics agreement `<= 5.51e-14 Gy`).
- **Nop (`bme-167-physicsinmed-magnet-free-proton-th-nop/bme-167-physicsinmed-magnet-free__ZjdAPFX`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, matching `task_checksum: 46f46c69723f5f2c1431f4b9c6819607f307088af09468b9af8b4d230fac4f36`
  - `verifier/results.json`: **1/22 passed** (immutability only; all executable probes and 12 acceptance phantoms fail cleanly with `NotImplementedError`, `elapsed_sec = 3.46s`).
- **Freshness Check**: Latest task file mtime (`tests/verifier.py`, Dec 30 13:29) strictly precedes both Harbor runs (13:34–13:36).

---

## 6. Direct Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)
1. **WED Ray Integration, Clamping & Centered-Difference Volume Factor (`tests/physics_ref.py:163-250`)**: Confirmed exact algebraic equivalence with `CONTRACT.md`. Because scored voxels exclude `z in {34, 35}` and satisfy `1 <= z <= 98`, holding world ray `(X, y)` fixed gives identical fixed-compartment WED at `z-1, z, z+1` for mobile voxels (`z >= 36`), so `(D(z+1) - D(z-1)) / 2 == 0.5 * (rsp[ix, iy, z] + rsp[ix, iy, z+1])` for both compartments. CT sampling clamps to `[-40, +40]` via `np.clip((X_q + 40.0)*0.5, 0.0, 40.0)` while transverse Gaussian distance `(x0 - X_q)^2` preserves unclamped physical `X_q`.
2. **Range-Shifter Thermal Recursion & Exact `q/8` Quantization (`tests/physics_ref.py:269-340`)**: Confirmed dyadic-exact IEEE-754 set membership `q / 8.0` for `q in 0..20`, exact global index decoding `(i*G + g)*R + r`, and exact pulse-end update `H = H * exp(-(e - u) / 28000.0) + loss[i, r] * w[i]` along `live[s, i] == 1` in increasing `i` order.
3. **Interim/Motion/Distal/Target RMS & Safety Bounds (`tests/physics_ref.py:300-375`, `tests/verifier.py:600-660`)**: Confirmed exact match on all 5 pooled ceilings (`0.560, 0.125, 5.78, 0.520, 3.31`), all 5 regime-max ceilings (`0.570, 0.131, 5.95, 0.550, 3.41`), and all 5 per-scenario safety bounds (`max_target <= 13.8`, `max_entrance <= 12.9`, `max_distal <= 10.4`, `D95 >= 7.5` at descending index `floor(0.95*M)`, `V95 >= 65%` with `>= 9.5 Gy`), plus full schema validation across all 12 hidden acceptance cases and 3 probes.
