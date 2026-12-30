# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-165-miccai-dyna3dgr-4d-cardiac-motion`

- **Task ID**: `bme-165-miccai-dyna3dgr-4d-cardiac-motion` (`T03_MIC`, stack: `imaging-gpu`, CPU-only `gpus = 0`)
- **Audit Scope**: Post-Role-B repair re-audit (verifying fix for Round 0 `needs_b_repair` false-negative check `native_library_used_in_fit` + full checklist re-verification)
- **Verdict**: **`ready_for_luna`**
- **Score**: **`97 / 100`** (`0` defects)

---

## 1. Strict Full-Text 2025–2026 Paper, Official Repo & Day-1 Anonymity Audit (PASS)

- **2025 Paper Grounding**:
  - `seed_spec.json`: `pub_year = 2025`, MICCAI 2025 (`Dyna3DGR: 4D Cardiac Motion Tracking with Dynamic 3D Gaussian Representation`, `arXiv:2507.16608v1`).
  - `authoring/.../paper.txt`: exists on disk, `27,859` bytes (`>= 14,000` chars).
  - `authoring/.../paper.pdf`: exists on disk, `2,597,493` bytes, valid 11-page PDF 1.5 (`pdfinfo` verified).
  - `PROVENANCE.md`: explicitly maps Paper §2 Fig. 1, Eqs. (1)–(7), §3 Tables 2–4 & Figs. 2–3 to concrete upstream repo files (`scene/gaussian_model.py`, `utils/general_utils.py`, `utils/discretize_grid.cu`, `utils/time_utils.py`, `scene/deform_model.py`, `train.py`, `utils/loss_utils.py`).
- **Official Upstream Repository & Critical-Path Integration**:
  - `authoring/.../upstream-repo/`: exists on disk with exact `HEAD` SHA `0f3b9a515b3654057fe83ee2a5610e55fa1af732` matching `seed_spec.json` and `PROVENANCE.md`.
  - `environment/grid.hpp` and `environment/discretize_grid.cpp` are direct double-precision serial C++17 ports of `upstream-repo/utils/discretize_grid.cu` (`compute_intensity_forward_kernel`, `compute_intensity_backward_kernel`, `compute_grad_gaussian_center`, `compute_grad_inv_covariance`), compiled at verification time via `environment/native.py` and executed on the critical path (`ctrl2_standalone_bypass == 0.0`).
- **Day-1 Anonymity & Zero Provenance Leak Check**:
  - Recursive case-insensitive scan across the entire `tasks/bme-165-miccai-dyna3dgr-4d-cardiac-motion/` tree returned **0 matches** for paper title, author names, venue (`MICCAI`), DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), `labdata`, `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Upstream MIT copyright notice in `environment/LICENSE`, `grid.hpp`, and `discretize_grid.cpp` is retained cleanly without any provenance leak.
  - `task.toml` has `author_name = "BME-Bench"`, `category = "T03_MIC"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]`.

---

## 2. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Biomedical Engineering Task**: Patient-specific 4D short-axis cardiac cine MRI myocardial motion tracking via dynamic anisotropic 3D Gaussian representation in physical millimeter coordinates (`slice, row, col`), combining:
  - Native C++17 volumetric Gaussian rasterization & exact analytic adjoint (`discretize_grid.cpp` / `grid.hpp`),
  - Control-node radial interpolation (`weights`, `spatial`) with radial/circumferential/longitudinal principal deformation frames,
  - Diffeomorphic local Jacobian volume guard (`J in [0.40, 1.60]`),
  - Slice-varying temporal exposure mixing deconvolution (`mix[D,T,T]`), missing-plane inpainting (`valid`), sparse impulsive corruption, in-plane circular ghost replicas, and regional ischemic dyssynchrony.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, preserves default `root` user, pins single-threaded BLAS (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), runs `smoke.py` and removes `grid.so` cleanly.
  - Runs 100% offline, deterministic (`max_diff = 0.0`), and well within the `3 GiB` RAM budget (oracle peak RSS `84.83 MiB <= 3072 MiB`).
  - `solution/solve.sh` only copies `/solution/{motion.py,discretize_grid.cpp}` into `/workspace`; zero `/tests/` access or cheating.

---

## 3. Anti-Shortcut, Fairness & Role B Repair Verification (PASS)

- **Role B False-Negative Repair Verified (`tests/worker_runner.py` & `tests/grader.py`)**:
  - Inspected `_TrackedLib` / `_TrackedFn` in `tests/worker_runner.py` and `native_library_used_in_fit` in `tests/grader.py`.
  - `_TrackedLib` transparently proxies `ctypes.CDLL` attribute (`lib.fn`) and item (`lib['fn']`) access, preserves `argtypes`/`restype` assignment and private `_` attribute access, keeps the raw `lib` untouched for post-fit native exactness checks, and counts invocations of `render`, `backward`, and any custom exported `extern "C"` C++ symbol (e.g., a Gauss-Newton `linearize` kernel).
  - `native_library_used_in_fit` requires `total_native_calls = render_calls + backward_calls + custom_calls >= 12` and `seqs_with_native == 12`, eliminating the Round 0 false-negative penalty against custom C++ solvers while still blocking pure-Python bypasses (`0` native calls) and keeping strict `1e-8 * (1 + |ref|)` forward/backward verification across both the rotated-Gaussian probe and all `84` fitted frames.
- **No Closed-Form Recipe Leaks & 100% Contract Fairness**:
  - `CONTRACT.md` specifies exact units, coordinate ordering, record layout, cotangent definition, Jacobian formula, `Q`-scaled ceilings, and 5 RMS error formulas without leaking solver recipes.
  - **Oracle Headroom (`>= 15%` everywhere)**:
    - Pooled 12-sequence headroom: tracking `+63.53%`, width `+55.58%`, volume ratio `+72.27%`, reconstruction `+25.50%`, velocity `+52.53%`.
    - Minimum individual headroom across all 60 per-sequence effective ceilings: **`+17.44%`** (`R4_spikes_ghosts_A / reconstruction`: `0.001565 <= 0.001896`, `Q = 0.81762`).
- **Post-Repair Wrong-Control Matrix (`b-controls/final_ctrl*.json`)**:
  - All 5 controls re-run post-repair (timestamps `11:20–11:22`, after `grader.py`/`worker_runner.py` edit at `11:20:37`) and fail `0.0`:
    - `ctrl1_nop`: `5/21` passed (`8/8` families failed, `0` native calls).
    - `ctrl2_standalone_bypass`: `7/21` passed (`8/8` families failed, `0` native calls).
    - `ctrl3_decoupled_naive`: `8/21` passed (`7/8` families failed, `7,432` native calls).
    - `ctrl4c_strong_competent_tuned`: `8/21` passed (`7/8` families failed, `39,606` native calls).
    - `ctrl4d_strong_pseudohuber_gp`: `10/21` passed (`7/8` families failed, `40,894` native calls).

---

## 4. Verified Native Harbor 0.28.0 Receipts (Post-Repair)

Inspected actual Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (both finished after the `11:20:37` `tests/` repair and share identical `task_checksum = 71ac9f1649cc221f26c4f810a3ff67f82d466a3b3a4a1d145ad05ba206a048ac`):

- **Oracle (`bme-165-miccai-dyna3dgr-4d-cardiac-motion-oracle/...__F3FHefK`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `finished_at: 2026-12-30T03:24:07Z`
  - `verifier/results.json`: **`21 / 21` passed** across all 8 families (`R1`–`R6`, `F7`, `F8`), `elapsed_sec = 47.856 s` (`12.54x` below `600 s` timeout), `peak_rss_mb = 84.83`, `determinism max_diff = 0.0`, `native_calls = 25,165 render + 25,165 backward + 0 custom`, `84`-frame `backward_max_ratio = 2.45e-7`.
- **Nop (`bme-165-miccai-dyna3dgr-4d-cardiac-motion-nop/...__5f4AaXU`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `finished_at: 2026-12-30T03:24:31Z`
  - `verifier/results.json`: **`5 / 21` passed** (`16` failed across `8/8` families), `elapsed_sec = 1.256 s`, `native_calls = 0`.

---

## 5. Ground-Truth Spot-Checks Against `CONTRACT.md` (3/3 Exact Parity)

1. **Native Backward Kernel Exactness (`tests/ref/ref_kernel.cpp` vs `CONTRACT.md`)**:
   - Verified analytical partial derivatives for $f = a \exp(-\frac{1}{2} r^T P r)$ with $r = x - c$ treating all 9 entries of $P$ independently: center gradients use symmetric combinations `P[0]*dz + 0.5*(P[1]+P[3])*dx + 0.5*(P[2]+P[6])*dy` (etc.), peak gradient uses `exp(-0.5*quad) * cot`, precision gradients use `-0.5 * r[i] * r[j] * val * cot`, integer support bounds use `ceil(c/sp - hb/sp)` and `floor(c/sp + hb/sp)` clamped to `[0, dim-1]`, and fitted-frame cotangent is `cine[t] - ref_r` without exposure mixing. `tests/ref/grid.hpp` and `tests/ref/native.py` diff identically against `environment/`.
2. **`Q` Acquisition Factor & Effective Individual Ceilings (`tests/generator.py` & `tests/grader.py` vs `CONTRACT.md`)**:
   - Verified `compute_Q` computes $\sqrt{\text{mean}_{t,z,r,c}(\text{valid}_{t,z,r,c} \sum_k \text{mix}_{z,t,k}^2)}$ and `eff_caps = np.minimum(INDIV_CEILINGS, Q_CEILINGS / Q)` with exact constants `(0.140, 0.0091, 0.00955, 0.00225, 0.795)` and `(0.097, 0.0064, 0.00623, 0.00155, 0.558)` and inclusive `<=` comparison.
3. **Jacobian `J` & Five RMS Metrics (`tests/generator.py` & `tests/grader.py` vs `CONTRACT.md`)**:
   - Verified `J[t, n] = det(I + sum_m d[t,m,i] * spatial[n,m,j])` bounded in `[0.40, 1.60]` on all frames, tracking/width/volume/reconstruction RMS computed over frames `1..T-1`, and Euclidean velocity RMS computed over adjacent intervals `0->1 .. (T-2)->(T-1)` divided by `np.diff(time)`.

---

## 6. Final Verdict

Zero defects found. All hard gates (2025 full-text paper + official repo, real-BME-systems authenticity, Day-1 anonymity, post-repair grader soundness, oracle headroom `>= 17.44%`, 5/5 wrong controls failing `0.0`, and fresh Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts) pass cleanly. **Approved: `ready_for_luna` (score 97/100).**
