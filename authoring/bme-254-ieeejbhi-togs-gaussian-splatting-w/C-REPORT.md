# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-254-ieeejbhi-togs-gaussian-splatting-w` (Round 1)

- **Task ID**: `bme-254-ieeejbhi-togs-gaussian-splatting-w` (`T02_BIIP_TECH`, stack `imaging-gpu`, CPU-offline execution)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`98 / 100`**
- **Defects**: `0`

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding Audit

| Check | Evidence Verified on Disk | Status |
|---|---|---|
| `seed_spec.json` year & venue | `pub_year = 2025`, IEEE JBHI, DOI `10.1109/jbhi.2025.3575613` | PASS |
| `paper.pdf` existence & validity | Valid PDF 1.5, 12 pages, `3,199,690` bytes (`file` + `pdfinfo` verified) | PASS |
| `paper.txt` existence & size | `60,599` bytes (`>= 14,000` chars required), `2,066` lines, full text verified | PASS |
| `upstream-repo/` & `head_sha` | `git rev-parse HEAD` = `7eae4d54bbee5e5a2d85fd70606f1e0fc9c5f0e1` (`https://github.com/hustvl/togs`) | PASS |
| `PROVENANCE.md` mapping | Maps Sections `III A (1–5)`, `IV A–D (6–11)`, `V A–F` to 12 concrete upstream files; all 12 files verified present in `upstream-repo/` | PASS |
| Critical-path source integration | `utils/general_utils.py`, `scene/gaussian_model.py`, and `gaussian_renderer/__init__.py` preserve upstream quaternion, covariance, and temporal opacity-offset primitives; enforced via `driver.reconstruct` (`project -> prepare -> fit`), `modified:*`, `protected:*`, and `api_*` parity checks (`ctrl2_bypass = 0.0`, `16/53`) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Full-tree grep across `tasks/bme-254-ieeejbhi-togs-gaussian-splatting-w/`**: Zero occurrences of paper title (`TOGS`), authors (`Shuai Zhang`, `Huangxuan Zhao`, `Zhenghong Zhou`, `Guanjun Wu`, `Chuansheng Zheng`, `Xinggang Wang`, `Wenyu Liu`), venue (`JBHI`), DOI (`10.1109`, `3575613`), arXiv (`2403.19586`), GitHub/GitLab URLs (`hustvl`, `github.com`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **Third-party license hygiene**: Only external reference is the required upstream Inria 3DGS research license (`environment/LICENSE.md`) and copyright header (`https://team.inria.fr/graphdeco`), which belongs to the base library rather than the target paper.
- **Public handoff integrity**: All 12 SHA-256 digests in `tasks/bme-254-ieeejbhi-togs-gaussian-splatting-w/` match `PUBLIC-HANDOFF.md` byte-for-byte.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T02_BIIP_TECH"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and zero `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit

- **Authentic BME computation**: Genuine 4D dynamic rotational cerebral digital subtraction angiography (DSA) inverse rendering problem grounded directly in the upstream 3D Gaussian Splatting model. The solver jointly reconstructs time-varying contrast opacity tables `P[168, 10]`, segment-wise transverse vessel width multipliers `R[14]`, and per-frame detector registration shifts `D[F, 2]` from sparse rotational projections (`F in {17, 18, 19, 20}`, `H = 60`) corrupted by abruptly switching detector persistence `b_f`, 3-tap readout trail `a_f`, distal collateral retrograde filling, smooth residual subtraction fields, signed streak artifacts, and read noise.
- **Container & resource compliance**: `environment/Dockerfile` uses authorized base image `bmebench-base-imaging-gpu:arm64`, preserves default root user, sets deterministic 2-thread caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`), snapshots `/opt/reference_api/`, runs 100% offline deterministically on CPU, and stays far below `3 GiB` RAM (oracle peak RSS `118.93 MiB`, `25.8×` margin).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination Audit

- **Non-shortcuttable inverse problem**: Strongly nonlinear, non-convex spatiotemporal inverse rendering + detector-memory deconvolution + framewise registration. `CONTRACT.md` specifies exact forward physics, schemas, bounds, grading geometry, and ceilings without leaking any solver recipe.
- **Clean oracle (`solution/solve.sh`)**: Compiles `/workspace/adjoint.cpp` (analytical reverse-mode adjoint through splatting, 3-tap readout trail, and recursive persistence), extends `gaussian_renderer/__init__.py` and `scene/gaussian_model.py` with L-BFGS-B + bilinear background + branchwise variable-projection/SVD passage prior, uses only `self.scan` inputs, never reads `/tests/`, and leaves all protected modules untouched.
- **Wrong-control discrimination (Round 1)**: Verified Role B's `b-controls` receipts on disk (`7/7` fail `0.0`):
  - `ctrl1_nop`: `0.0` (`17/53`, aborted on integrity/blank probe)
  - `ctrl2_bypass`: `0.0` (`16/53`, aborted on protected `driver.py` / call-chain check)
  - `archived_r0_winner` (Round-0 `gpt-6.2-sol medium` winning solution): `0.0` (`23/53`, fails all 30/30 SLA cells across all 5 accuracy families; pooled `View=0.18234`, `Width=0.21750`, `Motion=0.23420`)
  - `ctrl3_r0_no_memory`, `ctrl4_strong_const_ab`, `ctrl5_ultra_perframe_b_const_a`: all `0.0` (`23/53`, fail all 30/30 SLA cells)
  - `archived_strong_competent_baseline` (verified post-freeze at `16:25:12`, after final `tests/study_synth.py` edit at `16:21:36`): `0.0` (`40/53`, fails all 5 accuracy families / 13 of 30 SLA cells; pooled `Width=0.03964 > 0.0368`, `Motion=0.13797 > 0.0704`)

---

## 5. Native Harbor 0.28.0 Receipts Verification

Verified Role B's actual Harbor 0.28.0 artifacts directly on disk (both executed **after** the final edit to `tasks/` at `2026-12-31 16:21:36`):

| Run | Trial Directory | Finished At | `exception_info` | `reward.txt` | Checks Passed | Wall Time | Peak RSS |
|---|---|---|---|---:|---:|---:|---:|
| `oracle` | `bme-254-ieeejbhi-togs-gaussian-splatting-w-oracle/bme-254-ieeejbhi-togs-gaussian-s__7u5ePze` | `2026-12-31 16:23:08` | `null` | `1.0` | `53 / 53` (`7/7` families) | `59.855 s` (`10.02×` vs `600 s`) | `118.93 MiB` (`25.8×` vs `3072 MiB`) |
| `nop` | `bme-254-ieeejbhi-togs-gaussian-splatting-w-nop/bme-254-ieeejbhi-togs-gaussian-s__6EoyysB` | `2026-12-31 16:23:30` | `null` | `0.0` | `17 / 53` (`0/7` families) | `1.755 s` | `118.86 MiB` |

- **Fair oracle headroom**: Across all 30 continuous SLA cells in `oracle/verifier/results.json`, oracle headroom ranges from **`+15.39%`** (`regime_f17_limited_arc_crowding:Quiet`: `0.007615 <= 0.00900`) to **`+44.05%`** (`regime_f17_limited_arc_crowding:Thin`), satisfying `>= 15%` fair oracle headroom on every single continuous metric.

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Conic splatting & detector memory channel (`tests/render_engine.cpp` vs `CONTRACT.md`)**: Verified `s = axial + r^2 * radial`, exact bounding box `5 * sqrt(s_ii) + 1` covering all `q <= 25`, input-order `trans *= (1 - op * exp(-0.5 * q))`, `I = 1 - trans`, 3-tap readout `T_f(u) = 0.45 I_f(u-1) + 0.33 I_f(u-2) + 0.22 I_f(u-3)` with zero boundary padding, `S_f = (1 - a_f) I_f + a_f T_f`, and `Y_f = (1 - b_f) S_f + b_f Y_{f-1}` with `Y_{-1} = 0`. **Exact match.**
2. **Grading cameras, metric formulas & all 30 ceilings (`tests/run_verifier.py` + `tests/study_synth.py` vs `CONTRACT.md`)**: Verified all 14 grading views (`t = (j+0.5)/14`, `a = 2.3 - 4.6 t`, `b = 0.24 cos(7t)`, `z = 150`, `f = 150`), all 6 error definitions (`View`, `Thin` on `scale[:,1] < 0.75`, `Change` on `diff(P, axis=1)`, `Width` MAE, `Motion` mean Euclidean px error, `Quiet` RMSE on `P_true < 0.065`), regime/pooled arithmetic-mean aggregation, and all 30 exact numerical ceilings. **Exact match.**
3. **Call-chain, API parity & resource enforcement (`tests/worker_runner.py` + `tests/run_verifier.py` vs `CONTRACT.md`)**: Verified dedicated binary IPC FDs keeping OS fd 1 monitored for strict zero-byte stdout, frame-checked `project -> prepare -> fit` hook on `driver.reconstruct.__code__` (so legitimate internal helper calls do not falsely trigger), `1e-12` atol/rtol parity on `get_covariance(1)`, `get_covariance([0,1,1])`, `project`, and `opacity_at` across 5 times, SHA-256 input immutability, `<= 1e-9` end-of-suite repeat determinism, `max(RUSAGE_SELF, RUSAGE_CHILDREN) <= 3072 MiB`, and `<= 585.0 s` wall limit. **Exact match.**
4. **Synthetic study distributions (`tests/study_synth.py` vs `CONTRACT.md`)**: Verified `B=14`, `L=12`, `N=168`, `K=10`, `H=60`, `base=0.018`, strictly increasing times `[0..1]`, non-unit quaternion normalization coverage, `a_f, b_f in [0.02, 0.46]` with 1–3 switches, background spatial std `[0.012, 0.019]`, 1–3 signed streaks (`0.45–0.90 px`, `|amp| in [0.065, 0.155]`), and read noise std `[0.018, 0.026]`. **Exact match.**

---

## 7. Final Decision

Zero defects identified. Approved **`ready_for_luna`** with score **`98/100`**.
