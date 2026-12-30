# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-165-miccai-dyna3dgr-4d-cardiac-motion` (Round 1)

- **Task ID**: `bme-165-miccai-dyna3dgr-4d-cardiac-motion` (`T03_MIC`, stack: `imaging-gpu`, CPU-only `gpus = 0`)
- **Audit Scope**: Round 1 full independent quality, real-BME-systems authenticity, anonymity, fairness, Harbor 0.28.0 receipt verification, and ground-truth spot-check
- **Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`** (`0` defects)

---

## 1. Strict Full-Text 2025–2026 Paper, Official Repo & Day-1 Anonymity Audit (PASS)

- **2025 Paper Grounding**:
  - `seed_spec.json`: `pub_year = 2025`, MICCAI 2025 (`Dyna3DGR: 4D Cardiac Motion Tracking with Dynamic 3D Gaussian Representation`, `arXiv:2507.16608v1`).
  - `authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/paper.txt`: exists on disk (resolving to prefetched full text), `27,859` bytes (`>= 14,000` chars).
  - `authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/paper.pdf`: exists on disk, `2,597,493` bytes, valid 11-page PDF 1.5 (`pdfinfo` verified).
  - `PROVENANCE.md`: explicitly maps Paper §2 Fig. 1, Eqs. (1)–(7), §3 Tables 2–4 & Figs. 2–3—plus Round 1 extensions—to concrete upstream repository files (`scene/gaussian_model.py`, `utils/general_utils.py`, `utils/discretize_grid.cu`, `utils/time_utils.py`, `scene/deform_model.py`, `train.py`, `utils/loss_utils.py`).
- **Official Upstream Repository & Critical-Path Integration**:
  - `authoring/bme-165-miccai-dyna3dgr-4d-cardiac-motion/upstream-repo/`: exists on disk with exact verified `HEAD` SHA `0f3b9a515b3654057fe83ee2a5610e55fa1af732` matching `seed_spec.json` and `PROVENANCE.md`.
  - `environment/grid.hpp` and `environment/discretize_grid.cpp` are direct serial double-precision C++17 ports of `upstream-repo/utils/discretize_grid.cu` (`compute_intensity_forward_kernel`, backward kernel, center and inverse-covariance derivative helpers), compiled via `environment/native.py` and executed on the critical path (`r1_ctrl2_standalone_bypass == 0.0`, oracle executes `96,628` native calls across 24 sequences).
- **Day-1 Anonymity & Zero Provenance Leak Check**:
  - Recursive case-insensitive scan across the entire `tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/` tree returned **0 matches** for paper title (`Dyna3DGR`), author names, venue (`MICCAI`), DOI, arXiv/bioRxiv ID (`2507.16608`), GitHub/GitLab URLs, repo names (`windrise`, `3DGR-CAR`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - The verbatim upstream MIT notice (`Copyright (c) 2024 USTC BME Miracle Lab`) in `environment/LICENSE`, `grid.hpp`, and `discretize_grid.cpp` is retained cleanly per MIT license obligations with zero paper/repo provenance leak.
  - `task.toml` specifies `author_name = "BME-Bench"`, `category = "T03_MIC"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 1200.0`, and contains no `[verifier.environment]`.

---

## 2. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Biomedical Engineering Computation**:
  - Patient-specific 4D short-axis cardiac cine MRI myocardial motion tracking and inverse imaging grounded in dynamic anisotropic 3D Gaussian representation in physical millimeter `(slice, row, col)` coordinates.
  - Combines native C++17 volumetric Gaussian rendering and exact 13-derivative analytical pullback (including zero-peak unit-exponential derivative and nonsymmetric precision handling) with coupled continuum mechanics (`G = I + sum outer(d, spatial)`, `J = det(G)` guarded in `[0.40, 1.60]` across frames and `1/4, 1/2, 3/4` linear path checkpoints, isochoric intrinsic shape `F`, covariance transport `L = G basis diag(width * F)`, spin-conserving equilibrium amplitude `a / J`), material-following spatially selective SPAMM preparation & `T1` longitudinal recovery (`m[k, n]`), through-plane slice profile (`profile[T, D, D]`), temporal exposure mixing (`mix[D, T, T]`), abrupt signed receiver drift (`b[t]`), circular-roll phase-encode ghosts, Gaussian noise, sparse impulses, and missing blocks/planes.
- **Container & Offline Runtime Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, retains default `root` user, pins single-threaded BLAS (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), runs `python3 smoke.py && rm grid.so`, and executes 100% offline.
  - Oracle runs deterministically (`max_diff = 0.0` across `d, s, a` on repeat), uses `142.20 MiB` peak RSS (`<= 3072 MiB` limit), and completes the full 86-check hidden verifier in `147.243 s` (`8.15x` below `1200 s` timeout).
  - `solution/solve.sh` strictly copies `/solution/{motion.py,discretize_grid.cpp}` into `/workspace`; zero `/tests/` reads or shortcuts.

---

## 3. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Non-Triviality & Contract Fairness**:
  - Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem; `CONTRACT.md` specifies exact units, coordinate conventions, forward equations, Jacobian path invariants, native operator contract, `Q`-weighting formula, and pooled/worst-regime ceilings without leaking closed-form solver recipes.
  - All 10 continuous accuracy gates maintain `>= 15%` oracle headroom:
    - Pooled headroom: tracking `+44.17%`, intrinsic shape `+62.04%`, volume ratio `+60.96%`, reconstruction `+54.92%`, velocity `+35.17%`.
    - Worst-regime (`Q`-weighted) headroom: tracking `+31.24%` (Regime 3), intrinsic shape `+48.05%` (Regime 2), volume ratio `+58.23%` (Regime 2), reconstruction `+45.41%` (Regime 3), velocity **`+21.97%`** (Regime 3, binding gate).
- **Independent Verification of Role B's 6 Wrong Controls (`authoring/.../b-controls/r1_res_*.json` + Harbor `nop`)**:
  - `nop` (Harbor): `0.0` (`24/86` passed, 8/10 families failed, pooled tracking `2.61040`, velocity `8.88358`). *(Minor note: `B-REPORT.md` table had a cosmetic copy-paste typo in `nop`'s printed tracking/velocity cells vs actual `nop` `results.json`; does not affect `tasks/` or Harbor validity.)*
  - `r1_ctrl2_standalone_bypass`: `0.0` (`60/86` passed, failed `runtime_isolation_and_anti_bypass` 4/5 and all 5 accuracy families).
  - `r1_ctrl3_decoupled_naive`: `0.0` (`37/86` passed, failed `biomechanical_and_output_safety` 0/24 and all 5 accuracy families).
  - `r1_ctrl4a_strong_huber_joint`: `0.0` (`61/86` passed, failed all 5 accuracy families 0/5).
  - `r1_ctrl4b_strong_ghost_cauchy`: `0.0` (`72/86` passed, genuinely strong full-rank exact-gradient joint L-BFGS-B solver with full SPAMM/T1/profile/mix/gain physics, ghost subtraction, and Cauchy bounded-influence impulse rejection; still fails all 5 accuracy families: `reg0` 4/5, `reg1` 4/5, `reg2` 0/5, `reg3` 1/5, `pooled` 2/5).
  - `r1_ctrl5_r0_winner` (archived Round 0 winning solver): `0.0` (`37/86` passed, failed `biomechanical_and_output_safety` 0/24 and all 5 accuracy families 0/5).

---

## 4. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected actual Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`. Both trials ran after the latest task file modification (`2026-12-30 12:53:27 +0800` / `04:53:27 UTC`) and share identical `task_checksum = 9229631f19d8369be883e4b2008f103630b6842ce6d17d05459b8c425a065472`:

- **Oracle (`bme-165-miccai-dyna3dgr-4d-cardiac-motion-oracle/bme-165-miccai-dyna3dgr-4d-cardi__wMg4mMQ`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `started_at: 2026-12-30T04:53:33Z`, `finished_at: 2026-12-30T04:56:16Z`
  - `verifier/results.json`: **`86 / 86` passed** across all 10 hidden families, `verifier_sec = 147.243 s`, `worker_wall_sec = 145.158 s`, `peak_rss_mib = 142.20`, `determinism max_diff = 0.0`, native probe max relative error `1.17e-15`, 168-frame fitted native max backward error `6.57e-15`, safety `J in [0.6434, 1.0000]`, max isochoric product error `3.33e-16`.
- **Nop (`bme-165-miccai-dyna3dgr-4d-cardiac-motion-nop/bme-165-miccai-dyna3dgr-4d-cardi__XKVNrV7`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `started_at: 2026-12-30T05:16:55Z`, `finished_at: 2026-12-30T05:17:30Z`
  - `verifier/results.json`: **`24 / 86` passed (`62` failed)** across 8/10 families, `verifier_sec = 3.618 s`, `peak_rss_mib = 97.12`.

---

## 5. Ground-Truth Spot-Checks Against `CONTRACT.md` (3/3 Exact Parity)

1. **Independent Reference Kernel & Native Adjoint (`tests/ref_kernel.cpp` & `tests/verify_submission.py` vs `CONTRACT.md`)**:
   - Verified `ref_render` and `ref_backward` match `grid.hpp` traversal (`ceil(c/sp - ext/sp)` to `floor(c/sp + ext/sp)` clamped to `[0, dim-1]`), compute `dL/dpeak` via explicit `std::exp(power)` (handling zero peak cleanly), symmetrize `0.5 * (P + P^T) r` for `dL/dC` on nonsymmetric precision matrices, accumulate all 9 independent `dL/dP` entries as `-0.5 * cot * peak * exp(power) * r_i * r_j`, and evaluate fitted frames with cotangent `cine[k] - V[k]` under `abs(cand - ref) / (1 + abs(ref)) <= 1e-8`. Verified `EXPECTED_HASHES` for `grid.hpp` and `native.py` match `sha256sum` of `environment/` byte-for-byte.
2. **Coupled Continuum Mechanics, SPAMM Preparation & Acquisition Physics (`tests/phantom_suite.py` vs `CONTRACT.md`)**:
   - Verified `G = I + sum_m outer(d[k,m], spatial[n,m])` (displacement on left), `L = G basis diag(width * F)`, `P = inv(L L^T)`, `halfbox = 3.75 sqrt(diag(Sigma))`, `eq_peak = a / J`, linear path `J` checks at `1/4, 1/2, 3/4` excluding closing interval, recurrent `m[k+1,n] = 1 - (1 - retained * m[k,n]) exp(-dt / t1[n])`, `B = profile @ R`, `A = exp(b * sensitivity) * (mix @ B)`, and corruption order (circular-roll ghosts `6..14 px`, scale `[0.15, 0.25]`, Gaussian noise, sparse impulses `[0.35, 1.30]`, invalid zero-fill last).
3. **`Q`-Weighting, Five Metrics & Anti-Bypass Isolation (`tests/phantom_suite.py`, `tests/worker_runner.py`, `tests/verify_submission.py` vs `CONTRACT.md`)**:
   - Verified `compute_Q` computes `sqrt(mean_{t,z,r,c}(valid * sum_{k,i}(mix[z,t,k] * profile[k,z,i])^2))` with all voxel slots in denominator; verified all 5 RMS formulas, unweighted 24-sequence pooled average, Q-weighted per-regime RMS, and exact ceiling constants (`0.03225/0.0185`, `0.00287/0.00168`, `0.00162/0.00098`, `0.00119/0.00068`, `0.247/0.144`). Verified `worker_runner.py` runs as `nobody` with `/tests` locked `0700` and `MonitoredLib` cleanly allows both supplied and custom public C symbols via `__getattr__`/`__getitem__` while blocking private `_` attribute bypasses.

---

## 6. Final Verdict

Zero real defects found. All hard gates (full-text 2025 paper + pinned official repo integration, real-BME-systems authenticity, Day-1 anonymity, contract fairness with `>= 21.97%` binding oracle headroom, 6/6 wrong controls including strong ghost+Cauchy joint solver and Round 0 winner failing `0.0`, and verified native Harbor 0.28.0 `oracle=1.0` & `nop=0.0` receipts) pass cleanly. **Approved: `ready_for_luna` (score 96/100).**
