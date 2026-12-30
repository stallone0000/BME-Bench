# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-165-miccai-dyna3dgr-4d-cardiac-motion` (Round 2)

- **Task ID**: `bme-165-miccai-dyna3dgr-4d-cardiac-motion` (`T03_MIC`, stack: `imaging-gpu`, offline CPU `gpus = 0`)
- **Audit Scope**: Round 2 independent full-text provenance, real-BME-systems authenticity, Day-1 anonymity, contract fairness & anti-shortcut audit, native Harbor 0.28.0 receipt verification, and ground-truth spot-checks
- **Verdict**: **`ready_for_luna`**
- **Score**: **`97 / 100`** (`0` real defects)

---

## 1. Strict Full-Text 2025–2026 Paper, Official Repo & Day-1 Anonymity Audit (PASS)

- **2025 Paper Grounding**:
  - [seed_spec.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/seed_spec.json): `pub_year = 2025`, MICCAI 2025 (`Dyna3DGR: 4D Cardiac Motion Tracking with Dynamic 3D Gaussian Representation`, `arXiv:2507.16608v1`).
  - [paper.txt](file:///data/shared/benchmarks/bme-bench/authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/paper.txt): exists on disk (resolving to prefetched full text), `27,859` bytes (`>= 14,000` chars).
  - [paper.pdf](file:///data/shared/benchmarks/bme-bench/authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/paper.pdf): exists on disk, `2,597,493` bytes, valid 11-page PDF 1.5 (`pdfinfo` verified).
  - [PROVENANCE.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/PROVENANCE.md): explicitly maps Paper §2 Fig. 1, Eqs. (1)–(7), §3 Tables 2–4 & Figs. 2–3—plus Round 1 and Round 2 extensions—to concrete upstream source files (`utils/discretize_grid.cu` lines 56 & 206, `utils/time_utils.py` lines 902 & 1101, `scene/gaussian_model.py`, `utils/general_utils.py`, `train.py`, `utils/loss_utils.py`, and `docs/reproducibility.md`).
- **Official Upstream Repository & Critical-Path Integration**:
  - `authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/upstream-repo/`: exists on disk with exact verified `HEAD` SHA `0f3b9a515b3654057fe83ee2a5610e55fa1af732` matching `seed_spec.json` and `PROVENANCE.md`. Upstream file line anchors (`compute_intensity_forward_kernel` at line 56, `compute_intensity_backward_kernel` at line 206 of `utils/discretize_grid.cu`, and `cal_nn_weight` at line 902 of `utils/time_utils.py`) verified directly.
  - [grid.hpp](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/environment/grid.hpp) and [discretize_grid.cpp](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/environment/discretize_grid.cpp) are direct serial C++17 double-precision ports of `upstream-repo/utils/discretize_grid.cu`, compiled via [native.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/environment/native.py) and executed on the critical path (`r2_ctrl2_standalone_bypass == 0.0`; oracle makes `77,042` native calls across the 24 graded sequences plus `3,192` on repeat).
- **Day-1 Anonymity & Zero Provenance Leak Check**:
  - Recursive case-insensitive grep across agent-visible files ([instruction.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/instruction.md), [task.toml](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/task.toml), `environment/**`; no task-root `README.md`) returned **0 matches** for paper title (`Dyna3DGR`), author names, venue (`MICCAI`), DOI, arXiv/bioRxiv ID (`2507.16608`), GitHub/GitLab URLs, or repo names (`windrise`, `3DGR-CAR`).
  - Recursive scan across the entire `tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/` tree returned **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Verbatim upstream MIT header (`Copyright (c) 2024 USTC BME Miracle Lab`) in `environment/LICENSE`, `grid.hpp`, and `discretize_grid.cpp` is retained cleanly per MIT license terms with zero paper/repo provenance leak.
  - All 10 SHA-256 digests of `instruction.md`, `task.toml`, and `environment/**` match [PUBLIC-HANDOFF.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/PUBLIC-HANDOFF.md) byte-for-byte.
  - [task.toml](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/task.toml) has `author_name = "BME-Bench"`, `category = "T03_MIC"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 1200.0`, and no `[verifier.environment]`.

---

## 2. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Biomedical Engineering Computation**:
  - Genuine offline 4D short-axis cardiac cine MRI myocardial motion tracking & inverse imaging task grounded in dynamic anisotropic 3D Gaussian representation in physical mm `(slice, row, col)` coordinates.
  - Couples native C++17 volumetric Gaussian rendering and exact 13-derivative analytical pullback (handling zero-peak unit-exponential derivative and independent nonsymmetric 3x3 precision matrices) with regional electromechanical activation delay `delta[m]`, viscoelastic intrinsic shape relaxation `S[k,m]`, continuum deformation gradient `G`, continuous closed-cycle diffeomorphic Jacobian safety `0.40 <= J(x) <= 1.60`, covariance transport `L = G basis diag(width * F)`, spin-conserving equilibrium contrast `a / J`, two-pool magnetization-transfer exchange (`recovery[k,n]`, `bound[n]`) with covariance-dependent tagging visibility `exp(-0.5 q^T Sigma q)` and variable transmit error `r[k]`, through-plane slice profile `profile[k,z,i]`, even/odd row-frequency DFT interleaving (`mix`, `alternate`), abrupt receiver gain drift `b[t]`, paired-slice SMS leakage `l[t] * folding[z]`, circular-roll plane ghosts, Gaussian noise, sparse impulses, and missing planes/blocks.
- **Container & Offline Runtime Hygiene**:
  - [Dockerfile](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/environment/Dockerfile) builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default `root` user, sets single-threaded BLAS (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), validates `smoke.py` and removes `grid.so`, and runs 100% offline.
  - Oracle runs deterministically (`max_diff = 0.0` on repeat), uses `82.23 MiB` peak RSS (`<= 3072 MiB` budget), and completes the full 85-check hidden verifier in `109.58 s` (`10.95x` timeout margin within `1200 s`).
  - [solve.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/solution/solve.sh) only copies `/solution/{motion.py,discretize_grid.cpp}` into `/workspace`; zero `/tests/` reads or shortcuts.

---

## 3. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Non-Triviality & 100% Contract Fairness**:
  - Non-convex, tightly coupled ill-posed inverse imaging problem (neither a self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem). [CONTRACT.md](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/environment/CONTRACT.md) explicitly specifies every input array, unit/coordinate convention, forward physical equation, closed-cycle Jacobian safety invariant, native operator contract, `Q`-weighting formula, and all 25 pooled/regime ceilings without leaking closed-form solver recipes.
  - All 25 continuous SLA checks have `>= 20.67%` oracle headroom (well above the `15%` floor):
    - Tightest binding gate: `Interleaving.volume_ratio` at `0.000428397 / 0.00054 = 0.7933` (**20.67% headroom**).
    - Next tightest: `Dropout.volume_ratio` (`26.28%`), `Pooled.volume_ratio` (`28.29%`), `Leakage.volume_ratio` (`32.05%`), `Dropout.tracking_mm` (`38.03%`).
- **Independent Audit of Role B's 6 Wrong Controls (`authoring/.../b-controls/r2_res_*.json` + Harbor `nop`)**:
  - `nop` (Harbor): **`0.0`** (`7/60` passed, failed interface, native probes, all 4 regimes, and pooled).
  - `r2_ctrl2_standalone_bypass`: **`0.0`** (`10/60` passed, blocked by `_TrackedLib` with `native_calls=0`, failed interface, all 4 regimes, and pooled).
  - `r2_ctrl3_decoupled_naive`: **`0.0`** (`60/85` passed, failed all 25 accuracy gates across all 4 regimes + pooled; pooled tracking ratio `135.8x`).
  - `r2_ctrl4a_strong_no_twopool_no_evenodd`: **`0.0`** (`60/85` passed; clean parametric joint L-BFGS solver with gain/leakage/ghost/impulse handling but single-pool T1 and averaged exposure; failed all 25 accuracy gates across all 4 regimes + pooled, pooled ratios `12.3x–38.4x`).
  - `r2_ctrl4b_strong_full_physics_nonparam`: **`0.0`** (`62/85` passed; genuinely competent full-physics joint L-BFGS solver implementing 100% exact two-pool exchange, covariance visibility, even/odd DFT interleaving, gain, SMS leakage, ghost detection/refinement, impulse masking, and exact adjoints, but without the electromechanical delay/relaxation dynamical parameterization; still fails all 4 regimes and pooled—23/25 accuracy gates failed, pooled ratios `1.086x–2.029x`).
  - `r2_ctrl5_r1_winner` (archived Round 1 winning `gpt-6.2-sol medium` submission from [HARBOR-SOL62M-R1.json](file:///data/shared/benchmarks/bme-bench/authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/HARBOR-SOL62M-R1.json)): **`0.0`** (`60/85` passed, failed all 25 accuracy gates across all 4 regimes + pooled, pooled ratios `29.3x–67.9x`).

---

## 4. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Directly inspected Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`. Both trials ran after the latest task file modification (`tests/generator.py` at `2026-12-30 14:29:02 +0800`) and share identical `task_checksum = a9bd9f6f3568e661742edc101f463e3ab74bee224b1d4591691cf21f1663cee2`:

- **Oracle (`bme-165-miccai-dyna3dgr-4d-cardiac-motion-oracle/bme-165-miccai-dyna3dgr-4d-cardi__8SdHSkL`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `started_at: 2026-12-30T06:29:03.225453Z`, `finished_at: 2026-12-30T06:31:09.097134Z`
  - `verifier/results.json`: **`85 / 85` passed** across all 8 hidden families (`submission_and_interface` 9/9, `native_operator_probes` 3/3, `mechanical_safety_and_fitted_native` 48/48, `regime_exchange` 5/5, `regime_interleaving` 5/5, `regime_leakage` 5/5, `regime_dropout` 5/5, `pooled_accuracy` 5/5), `worker_elapsed_sec = 108.938 s`, `total_elapsed_sec = 109.581 s`, `peak_rss_mib = 82.23`, `determinism_repeat max_diff = 0.0`, native probe max backward error `8.88e-15`, closed-cycle `J in [0.83995, 1.00000]`.
- **Nop (`bme-165-miccai-dyna3dgr-4d-cardiac-motion-nop/bme-165-miccai-dyna3dgr-4d-cardi__mn9PqFH`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `started_at: 2026-12-30T06:40:24.348385Z`, `finished_at: 2026-12-30T06:40:55.604385Z`
  - `verifier/results.json`: **`7 / 60` passed (`53` failed)** across 7 reported families (`0` exceptions).

---

## 5. Ground-Truth Spot-Checks Against `CONTRACT.md` (3/3 Exact Parity)

1. **Continuous Closed-Cycle Cubic Jacobian Safety ([physics.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/physics.py#L102-L163) vs `CONTRACT.md`)**:
   - Verified `check_continuous_jacobian_safety` iterates over all `T` intervals `k -> (k + 1) % T` (including closing segment `T-1 -> 0`), reconstructs the exact cubic determinant polynomial `J(x) = c0 + c1*x + c2*x^2 + c3*x^3` from `(J(0), J(1), J(-1), J(2))` (`c2 = 0.5*(j1+jm1)-j0`, `c3 = (j2 - 2*j1 + j0 - 2*c2)/6`, `c1 = j1 - c0 - c2 - c3`), solves `3*c3*x^2 + 2*c2*x + c1 = 0` for all interior roots `0 < r < 1`, evaluates `det(G0 + r*dG)` directly, and enforces `0.40 <= J <= 1.60` inclusively.
2. **Even/Odd Row-Frequency DFT Interleaving, Two-Pool Exchange & SMS Leakage ([physics.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/physics.py#L218-L279) vs `CONTRACT.md`)**:
   - Verified two-pool update `m[k+1] = 1 + recovery[k] @ (retained * m[k] - 1)` with `visibility = exp(-0.5 q^T Sigma q)` and `depth = tag[k,4] * exp(r[k])`; verified 1D unshifted FFT along row axis (`axis=-2`) combining even indices from `E` and odd indices from `O` and taking `ifft(...).real` (also mathematically identical to the half-FOV shift identity used in [solution/motion.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/solution/motion.py) for even `H=32`); verified `D0 = exp(b * sensitivity) * I`, `D1 = D0 + l * folding * roll_column(D0[:, partner], W/2)`, plane ghosts (`shift in 6..14`, `alpha in [0.15, 0.25]`), Gaussian noise, sparse impulses (`[0.35, 1.30]`), and invalid zero-fill last.
3. **Native Backward Adjoint, `Q`-Weighting, Ceilings & Anti-Bypass Isolation ([ref_kernel.cpp](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/ref_kernel.cpp), [physics.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/physics.py#L282-L306), [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/worker.py), [run_verifier.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/tests/run_verifier.py) vs `CONTRACT.md`)**:
   - Verified `ref_backward` uses explicit `std::exp(power)` for zero-peak safety, `0.5 * (P + P^T) r` for nonsymmetric precision center gradients, and `-0.5 * cot * peak * exp(power) * r_i * r_j` for all 9 independent precision entries under `<= 1e-8 * (1 + |ref|)`.
   - Verified `compute_sequence_Q` matches `sqrt(mean_{t,z,r,c}(valid * sum_{k,i} 0.5*(mix^2 + alternate^2)*profile^2))` with all slots in denominator, and all 25 pooled and per-regime ceiling constants in `POOLED_CEILINGS` and `REGIME_CEILINGS` match `CONTRACT.md` verbatim.
   - Verified unprivileged `nobody` isolation, `/tests` locked `0700`, `grid.so` unlinked after `dlopen`, and `_TrackedLib` enforcing `>= 1` public native symbol call per sequence while blocking private `_` handle bypasses.

---

## 6. Final Verdict

Zero real defects found. All mandatory gates—strict 2025 full-text paper + pinned official repo integration on the critical execution path, real-BME-systems authenticity, Day-1 anonymity, 100% contract fairness (`>= 20.67%` oracle headroom across all 25 continuous metrics), strong baseline & Round 1 winner discrimination (`6/6` wrong controls failing `0.0`), and verified native Harbor 0.28.0 `oracle=1.0` & `nop=0.0` receipts—pass cleanly. **Approved: `ready_for_luna` (score 97/100).**
