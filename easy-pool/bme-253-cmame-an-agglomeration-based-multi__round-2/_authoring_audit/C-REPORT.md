# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-253-cmame-an-agglomeration-based-multi` (Round 2)

- **Verdict**: `ready_for_luna`
- **Score**: `99 / 100`
- **Real Defects**: `0`
- **Audited Task Directory**: `/data/shared/benchmarks/bme-bench/tasks/bme-253-cmame-an-agglomeration-based-multi`
- **Audited Authoring Directory**: `/data/shared/benchmarks/bme-bench/authoring/bme-253-cmame-an-agglomeration-based-multi`

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (Iron Law) — PASS
- **`seed_spec.json`**: `pub_year = 2026`, venue `CMAME`, DOI `https://doi.org/10.1016/j.cma.2026.119298`, arXiv `2602.16312`, `repo_url = https://github.com/fdrmrc/polydeal`, `head_sha = ac064ca8fb486882a50cbaa430ce7352bb0b5c79`.
- **Full-Text Paper Artifacts**:
  - `paper.pdf`: exists on disk (`6.2 MiB`, valid `PDF document, version 1.7`, 41 pages).
  - `paper.txt`: exists on disk (**99,066 chars**, 3,012 lines — well above the `14,000`-char minimum).
- **Official Upstream Repository**:
  - `upstream-repo/` exists on disk and `git rev-parse HEAD` resolves to exact `ac064ca8fb486882a50cbaa430ce7352bb0b5c79`.
  - Every upstream file referenced in `PROVENANCE.md` (`examples/monodomain_DG2D.cc`, `examples/monodomain_DG3D.cc`, `include/utils.h`, `include/agglomerator.h`, `include/poly_utils.h`, `include/multigrid_amg.h`) exists on disk and maps concretely from Paper `§§2.1–2.3.1`, `§§3–3.1`, `§4.1 Algorithms 1–2`, `§5.1 Algorithm 3`, and `§§5.2, 6, 6.1` to the benchmark implementation.
- **Substantive Critical-Path Integration**:
  - `environment/poly_utils.h` extracts the upstream Boost.Geometry `Rtree_visitor` and `extract_children_of_level` (`include/poly_utils.h:145–397`) adapted to serial cell indices; the agent must implement `sheet::fill_injection_matrix` on top of the immutable `sheet::partition(n)`.
  - `environment/native.cc` preserves the upstream 2D monodomain ionic parameters (`Cm=1e-2`, `sigma=12e-2`, `kappa=19.5`, `epsilon=40`, `gamma=0.1`, `a=1.3e-2`) and `Iion`/`update_w_and_ion` kernel from `examples/monodomain_DG2D.cc`, compiled to `/opt/sheet.so` and loaded via `sheet.py` (`sheet.groups`, `sheet.reaction`).
  - Role B's `r2_c2_standalone_bypass` control proves bypassing the upstream partition and Q1 bilinear prolongation fails with `reward = 0.0` (`8/72` checks; fails `partition_unchanged`, `polynomial_exactness`, and all 8 `two_level_replay_and_physics` checks).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS
- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/**`):
  - Paper title: **0** matches.
  - Individual author names (`Feder`, `Africa`, `Marco`, `Pasquale`): **0** matches.
  - Venue (`CMAME`, `Computer Methods in Applied Mechanics`): **0** matches.
  - DOI / arXiv / bioRxiv IDs (`10.1016`, `119298`, `2602.16312`): **0** matches.
  - GitHub / GitLab URLs (`github`, `gitlab`, `fdrmrc`): **0** matches (only standard SPDX Apache-2.0 / LLVM license URLs inside `environment/LICENSE.md`).
  - *Collective Copyright Notice*: `environment/poly_utils.h:2` preserves the required Apache-2.0 §4(c) collective copyright line (`// Copyright (C) XXXX - YYYY by the polyDEAL authors`) alongside `environment/LICENSE.md`, with zero personal names, URLs, titles, venues, DOIs, or preprint IDs. Under offline `no-network` execution and a synthetic optical-shadow inverse extension absent from upstream, this creates zero benchmark leak.
- **Entire task directory** (`tasks/bme-253-cmame-an-agglomeration-based-multi/**`):
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0** matches.
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `network_mode = "no-network"`, `cpus = 2`, `memory_mb = 3072`, `storage_mb = 8192`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Public SHA-256 Manifest**: All 12 public files (`instruction.md`, `task.toml`, and `environment/*`) match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS
- **Authentic BME Computation**: Executes a genuine 2D symmetric interior-penalty Q1 discontinuous Galerkin cardiac electrophysiology monodomain PDE (`sheet.py` + `native.cc` -> `/opt/sheet.so`), Boost.Geometry R*-tree polytopic agglomeration (`poly_utils.h`), inherited two-level multigrid PCG (`P^T A P` Cholesky coarse solve + symmetric degree-3 Chebyshev polynomial smoother), and a coupled multi-shot biomedical optical-mapping inverse problem (distinguishing intermittent single-contact partial pacing failure from local optical shadowing under moving time-integrating optics, bimodal shutter switching, gain/background planes, Gaussian read noise, transient signed outliers, random missing pixels, and persistent `2×2–3×3` occlusions). Neither an offline JSONL puzzle nor a black-box ML `model.fit()` wrapper.
- **`environment/Dockerfile`**:
  - Authorized base image: `FROM bmebench-base-physics-robotics:arm64`.
  - Default `root` user retained.
  - Deterministic 2-thread limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
  - Compiles `/opt/sheet.so` offline against Boost 1.83 (`g++ -std=c++17 -O2 -fPIC -shared`) and stages immutable harness copies in `/opt/fixed/{sheet.py, transfer.cc, batch.py}`.
- **Resource & Determinism Budget**: Combined peak RSS `644.38 MiB` (`verifier = 134.69 MiB`, `estimator = 509.68 MiB`, well within `<= 3072 MiB`), verifier wall time `43.354 s` (`13.8×` margin under `600 s`), fresh-interpreter repeatability `max_abs_diff = 0.0 <= 1e-10`.

---

## 4. Anti-Shortcut, Fairness & Round-2 Discrimination — PASS
- **Non-Triviality & Zero Recipe Leak**: Nonconvex coupled nonlinear-PDE + moving-optics inverse problem with model mismatch (hidden asymmetric Gaussian shoulders) and severe identifiability hazard (co-located optical shadow vs partial electrical failure under bimodal shutter integration and motion). `CONTRACT.md` specifies exact coordinates, corner ordering, forward PDE, optical equations, replay preconditioner, and metric formulas without leaking any inverse algorithm recipe.
- **Oracle Integrity (`solution/solve.sh`)**: Cleanly implements exact Q1 bilinear prolongation in `poly_utils.h` and a principled multi-stage estimator in `estimate.py` (masked Huber-FISTA initialization, shared elliptical + local cubic skew modes, joint camera/exposure/shadow/contact Gauss-Newton with projected reaction Jacobian, adaptive intact-shot shrinkage, and merged-peak residual rescue). Zero `/tests/` access, zero hardcoded seeds or regimes, runs unprivileged as `nobody` with zero spurious file writes.
- **Fair Oracle Headroom (`>= 15%` required across all continuous metrics)**:
  - Minimum headroom across all **54** continuous checks (48 per-regime + 6 pooled): **`16.97%`** (`R5_high_diff_subtle_loss_core`: `0.02063` vs `0.02485`).
  - Pooled headroom: `Core` **19.31%**, `Spill` **19.04%**, `Loss` **21.02%**, `Intact` **23.12%**, `Late` **19.23%**, `Quiet` **29.93%**.
  - Zero host-load microbenchmarks.
- **Verified Round-2 Discrimination Controls (`b-controls/r2/summary.json`, 6/6 failed with `reward = 0.0`)**:
  - `r2_c1_nop`: `0.0` (`5/72`).
  - `r2_c2_standalone_bypass`: `0.0` (`8/72`; fails partition, polynomial exactness, and all 8 replays).
  - `r2_c3_decoupled_static`: `0.0` (`18/72`; fails all 48 per-regime and 6 pooled accuracy checks).
  - `r2_c4_strong_clamped_intact`: `0.0` (`67/72`; strong competent full joint nonlinear-PDE + moving/shutter/gain/shadow solver clamping intact shots — fails `Intact` `0.00210 > 0.00204` and `Quiet` `0.00166 > 0.00158` pooled plus 3 per-regime checks).
  - `r2_c5_strong_unconstrained_amps`: `0.0` (`50/72`; strong competent full joint solver with unconstrained per-shot amplitudes — fails 18 per-regime checks across regimes and 4/6 pooled limits: `Loss`, `Intact`, `Late`, `Quiet`).
  - `r2_c6_r1_winner_archived`: `0.0` (`23/72`; archived Round 1 `gpt-6.2-sol medium` winning solution — fails 43/48 per-regime checks and **all 6/6 pooled limits**!).

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks — PASS
- **Harbor `oracle` Receipt** (`synth/b-verify-jobs/bme-253-cmame-an-agglomeration-based-multi-oracle/bme-253-cmame-an-agglomeration-b__siwhLuh`):
  - `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null`, `task_checksum == f62dd42c73a432988a640c82c6216433ad955001e171780620957e7a756bbe75`.
  - `verifier/results.json`: **72/72 PASS** across all 7 families (`submission_boundary`, `mesh_transfer_and_partition`, `estimator_execution_and_isolation`, `repeatability_determinism`, `two_level_replay_and_physics`, `accuracy_per_regime`, `accuracy_pooled`), `wall_sec = 43.354 s`, `max_iters = 5 / 30`, `max_imbalance = 6.98e-8 <= 1e-5`, `polynomial_exactness = 0.0 <= 1e-10`.
- **Harbor `nop` Receipt** (`synth/b-verify-jobs/bme-253-cmame-an-agglomeration-based-multi-nop/bme-253-cmame-an-agglomeration-b__XhTGuoN`):
  - `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null`, identical `task_checksum == f62dd42c73a432988a640c82c6216433ad955001e171780620957e7a756bbe75`.
  - `verifier/results.json`: **5/72 PASS**, **67/72 FAIL**.
- **Timestamp Hygiene**: Latest task file mtime (`2026-12-31T10:27:20.232Z`) strictly precedes both Harbor `oracle` (`10:27:32.868Z`) and Harbor `nop` (`10:28:52.986Z`).
- **Direct Ground-Truth Spot-Checks (`tests/run_verifier.py` vs `environment/CONTRACT.md`)**:
  1. **Moving Time-Integrating Optical Model & Shadow Convention** (`shifted_blur_apply` & `generate_regime`): Confirmed exact separable Gaussian kernel `dx[i,j] = r_jx - r_ix - (s_x + (f-1) a_x)` row-normalized over `[0, n-1]` without exterior extension, `(ky @ L2 @ kx.T)` matching `i = y*n + x`, tissue-fixed shadow `T_j = 1 - D exp(-||r_j - mu||^2 / 8)` applied to `((1 - lam) v_(f+1),j + lam v_fj)`, log-gain `exp(p_i · c)`, and exposure-wise additive plane `p_i · d_f`. Exact match to `CONTRACT.md`.
  2. **Hidden Regime Parameter Bounds (`REGIME_SPECS`)**: Confirmed all 8 regimes stay strictly within every `CONTRACT.md` interval (`dt ∈ [0.00015, 0.00023]`, `rx, ry ∈ [0.08, 0.66]`, `blur ∈ [0.55, 0.90]`, `noise ∈ [0.0060, 0.0102]`, `sites ∈ {4, 5}`, `min_dist = 3.5`, `s1, s2 ∈ [0.58, 1.90]`, `alpha ∈ [0.08, 0.15]`, `rho ∈ [1.0, 1.6]`, `h1, h2 ∈ [0.9, 1.12]`, `nom ∈ [0.35, 0.66]`, `fluct` bounded `±6%`, `loss_factor ∈ [0.22, 0.66]`, `D_shadow ∈ [0.42, 0.75]`, bimodal `lam ∈ [0.02, 0.15] ∪ [0.34, 0.47]`, `|s| <= 0.63`, `|a| <= 0.48`, `c <= 0.98 * (0.23, 0.17, 0.17)`, `d_std ∈ [0.015, 0.026]`, `p_out ∈ [0.028, 0.060]`, `p_miss ∈ [0.13, 0.24]`, persistent occlusion up to `3×3`, `peak_u ∈ [0.160, 0.225]`).
  3. **Two-Level PCG Replay & All 6 Binary Acceptance Metrics** (`run_two_level_replay` & `compute_metrics`): Confirmed exact forward/reverse Chebyshev weights `1 / (L * (0.55 + 0.45 cos(j π / 6)))` for `j=1,3,5`, Cholesky on `P^T A P`, batch Frobenius PCG (`rel <= 1e-8` within `<= 30` iterations), stability `v ∈ [-0.2, 1.25]`, insulation imbalance `|sum_i (M u_next - B_rhs)_i| <= 1e-5`, exact `Core` (`>= 0.22`), `Spill` (`< 0.035`), `Loss` (`sqrt(1+rx+ry) RMS(e_loss - m)`), `Intact` (`3B/4` shots with `m` excluding shadow shot), `Quiet` (`2B/4` quiet shots), and `Late` (`sqrt(1+rx+ry) RMS(v7_pred - v7_true)`), plus all 12 unrounded limits matching `CONTRACT.md` verbatim.

---

## 6. Final Determination
All Iron Law, Real-BME-Systems, anonymity, fairness, Harbor 0.28.0 receipt, and Round-2 discrimination gates pass with zero real defects. Approved as **`ready_for_luna`** (`score = 99`).
