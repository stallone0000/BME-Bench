# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-253-cmame-an-agglomeration-based-multi`

- **Verdict**: `ready_for_luna`
- **Score**: `97 / 100`
- **Real Defects**: `0`
- **Audited Task Directory**: `/data/shared/benchmarks/bme-bench/tasks/bme-253-cmame-an-agglomeration-based-multi`
- **Audited Authoring Directory**: `/data/shared/benchmarks/bme-bench/authoring/bme-253-cmame-an-agglomeration-based-multi`

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (Iron Law) — PASS
- **`seed_spec.json`**: `pub_year = 2026` (CMAME, `10.1016/j.cma.2026.119298`, arXiv `2602.16312`), `repo_url = https://github.com/fdrmrc/polydeal`, `head_sha = ac064ca8fb486882a50cbaa430ce7352bb0b5c79`.
- **Full-Text Paper Artifacts**:
  - `paper.pdf`: exists (valid `PDF document, version 1.7`, 41 pages, exact matching title/authors).
  - `paper.txt`: exists, **99,066 chars** (`>= 14,000` chars), verified full text of the 2026 paper.
- **Official Upstream Repository**:
  - `upstream-repo/` exists and `git rev-parse HEAD` resolves to exact `ac064ca8fb486882a50cbaa430ce7352bb0b5c79`.
  - Every file mapped in `PROVENANCE.md` (`examples/monodomain_DG2D.cc`, `examples/monodomain_DG3D.cc`, `include/utils.h`, `include/agglomerator.h`, `include/poly_utils.h`, `include/multigrid_amg.h`) exists in `upstream-repo/` and matches the cited sections/equations/algorithms (`§§2.1–2.3.1`, `§§3–3.1`, `§4.1 Algorithms 1–2`, `§5.1 Algorithm 3`, `§§5.2, 6, 6.1`).
- **Substantive Critical-Path Integration**:
  - `environment/poly_utils.h` embeds the upstream Boost.Geometry `Rtree_visitor` and `extract_children_of_level` (`include/poly_utils.h:145–397`) adapted to serial cell IDs; agents must complete `sheet::fill_injection_matrix` on top of `sheet::partition(n)`.
  - `environment/native.cc` preserves the upstream 2D monodomain ionic parameters (`Cm=1e-2, sigma=12e-2, kappa=19.5, epsilon=40, gamma=0.1, a=1.3e-2`) and `Iion`/`update_w_and_ion` kernel from `examples/monodomain_DG2D.cc`, compiled into `/opt/sheet.so` and invoked by `sheet.py` (`sheet.groups`, `sheet.reaction`).
  - Role B's `c2_standalone_bypass` control proves bypassing the upstream R-tree / PDE path scores `0.0` (6/39, fails `F1_upstream_rtree_partition`, Q1 transfer exactness, and all 12 multigrid replay checks).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS
- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/**`):
  - Paper title: **0** matches.
  - Individual authors (`Feder`, `Africa`): **0** matches.
  - Venue (`CMAME`, `Computer Methods in Applied Mechanics`): **0** matches.
  - DOI / arXiv / bioRxiv IDs (`10.1016`, `119298`, `2602.16312`): **0** matches.
  - GitHub / GitLab URLs (`github`, `gitlab`, `fdrmrc`): **0** matches.
  - *License Attribution Note*: `environment/poly_utils.h:2` preserves the upstream Apache-2.0 §4(c) collective copyright header (`// Copyright (C) XXXX - YYYY by the polyDEAL authors`) alongside `environment/LICENSE.md`, with zero personal author names, URLs, paper titles, venues, DOIs, or preprint IDs. Because the task runs offline and the inverse pacing problem is a benchmark extension absent from upstream, this required collective license notice introduces no benchmark leak.
- **Entire task directory** (`tasks/bme-253-cmame-an-agglomeration-based-multi/**`):
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, internal task slug (`bme-253`, `bme26-`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0** matches.
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- Verified SHA-256 hashes of all 12 public files match `PUBLIC-HANDOFF.md` verbatim.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS
- **Authentic BME Physics & Numerical Methods**: Executes a genuine 2D discontinuous Galerkin (SIPG Q1) cardiac electrophysiology monodomain PDE solver coupled with Boost.Geometry R*-tree polytopic mesh agglomeration, two-level algebraic/geometric multigrid preconditioned CG replay (`P^T A P` Cholesky coarse solve + symmetric degree-3 Chebyshev polynomial smoother), and a multi-frame optical cardiac mapping inverse problem under anisotropic conduction, optical Gaussian PSF blur, spatially varying Phase-3 residual activation/refractoriness, frame-wise affine drift, signed transient spikes, and random/persistent/border occlusion. Not an offline JSONL puzzle or generic black-box `model.fit()` wrapper.
- **`environment/Dockerfile`**:
  - Authorized base image: `FROM bmebench-base-physics-robotics:arm64`.
  - Default `root` user retained.
  - Deterministic 2-thread env vars (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
  - Compiles `/opt/sheet.so` offline against installed Boost 1.83 (`g++ -std=c++17 -O2 -fPIC -shared`) with zero network access and stores immutable verifier copies in `/opt/fixed/`.
- **Resource & Determinism Footprint**: Peak RSS `252.8 MiB` (`<< 3072 MiB`), verifier runtime `22.273s` (`26.9×` headroom under `600s`), 2-thread determinism `max_abs_diff = 0.000e+00`.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination — PASS
- **Non-Triviality & Zero Recipe Leak**: Nonconvex nonlinear PDE inverse problem with model mismatch (hidden asymmetric contact shoulders vs symmetric elliptical parameterization), nuisance drift, outliers, and occlusion. `CONTRACT.md` specifies exact units, Q1 corner registration, forward operator equations, replay criteria, and binary acceptance formulas without leaking any inverse solver recipe.
- **Oracle Integrity (`solution/solve.sh`)**: Cleanly implements Q1 bilinear prolongation in `poly_utils.h` and a principled 3-frame defect-corrected sparse FISTA + multi-peak damped robust elliptical Gauss-Newton estimator in `estimate.py`. Zero `/tests/` access, zero hardcoded seeds or regime tables.
- **Fair Oracle Headroom (`>= 15%` required)**:
  - Pooled headroom: Core `+34.7%`, Spill `+40.7%`, Edge `+30.8%`, Late `+20.3%`, Charge `+37.6%`.
  - Worst-regime headroom: Core `+24.0%`, Spill `+38.1%`, Edge `+26.8%`, Late `+28.2%`, Charge `+35.1%`.
- **Verified Discrimination Matrix (`b-controls/`)**:
  - `c1_nop`: `reward = 0.0` (3/39).
  - `c2_standalone_bypass`: `reward = 0.0` (6/39).
  - `c3_decoupled_static`: `reward = 0.0` (22/39, fails all 12 regimes & all 5 pooled metrics).
  - `c4_strong_competent`: `reward = 0.0` (22/39 — genuinely strong 3-frame nonlinear PDE adjoint + joint affine IRLS + Huber→Cauchy loss + Laplacian/biharmonic + reweighted-L1 FISTA; passes F1/F2/F3, fails all 12 regimes across F4–F7 and all 5 pooled metrics).
  - `c5_parametric_linear_l2`: `reward = 0.0` (22/39 — parametric `sites` elliptical Gaussian Gauss-Newton + joint affine drift with linearized diffusion + L2 loss; passes F1/F2/F3, fails all 12 regimes across F4–F7 and all 5 pooled metrics).

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks — PASS
- **Harbor `oracle` Receipt** (`synth/b-verify-jobs/bme-253-cmame-an-agglomeration-based-multi-oracle/bme-253-cmame-an-agglomeration-b__kZYuQZZ`):
  - `verifier/reward.txt` == `1.0`, `result.json` has `exception_info: null`, `reward_valid: true`, `task_checksum = 542d16e43c77ba3a533269535ef42d91e8a915b00ea1cfad14eb0a401754f713`.
  - `verifier/results.json`: `39/39` PASS across all 8 families (`F1`–`F8`), `elapsed_sec = 22.273s`, `max_iters = 5–7 / 30`.
- **Harbor `nop` Receipt** (`synth/b-verify-jobs/bme-253-cmame-an-agglomeration-based-multi-nop/bme-253-cmame-an-agglomeration-b__Hp7RaFb`):
  - `verifier/reward.txt` == `0.0`, `result.json` has `exception_info: null`, `reward_valid: true`, identical `task_checksum = 542d16e43c77ba3a533269535ef42d91e8a915b00ea1cfad14eb0a401754f713`.
  - `verifier/results.json`: `3/39` PASS, `36/39` FAIL, `elapsed_sec = 7.306s`.
  - Confirmed all task file modification timestamps strictly precede both Harbor trial start timestamps.
- **Direct Ground-Truth Spot-Checks (`tests/grade.py` vs `environment/CONTRACT.md`)**:
  1. **Q1 Transfer & Corner Registration (`verify_transfer_for_n`)**: Verified little-endian `<f8` deserialization of `16*n*n` doubles reshaped `(n*n, 4, 4)`, tight axis-aligned group bounds `[x0, x1]×[y0, y1]` from `/opt/sheet.so`'s `sheet.groups(n)`, exact `(LL, LR, UL, UR)` ordering, and exact reproduction of `{1, X, Y, XY}` to `<= 1e-10` (with `[0, 1]` weight bounds mathematically implied by Q1 exactness inside the tight bounding box).
  2. **All 5 Loss Definitions & Limits (`eval_metrics`, `LIMITS_POOLED`, `LIMITS_REGIME`)**: Verified exact match on `Core` (`q_true >= 0.22`), `Spill` (`q_true < 0.035`), `Edge` (unordered interior horizontal + vertical adjacent pairs without distance division), `Late` (unblurred cell-mean RMS at step 7 = `7 dt`), `Charge` (`eg.reshape(4, 4, 4, 4).sum(axis=(1, 3))` aligned at `(0, 0)`, L1 sum divided by `sum(q_true)`), unweighted 12-regime mean, unrounded `<=` limits, and exact numeric match to `CONTRACT.md`'s acceptance table.
  3. **Hidden Regime Parameter Bounds & Two-Level MG Replay (`REGIMES`, `forward_two_level_pcg`, Case 12)**: Verified all 12 hidden regimes stay strictly inside `CONTRACT.md` intervals (`dt ∈ [0.00014, 0.00025]`, `rx,ry ∈ [0.06, 0.76]`, `blur ∈ [0.56, 0.98]`, `noise ∈ [0.0075, 0.0118]`, `sites ∈ [3, 6]`, separation `>= 3.15 > 3.0`, widths `∈ [0.58, 1.50] ⊂ [0.55, 1.95]`, peaks `∈ [0.26, 0.68] ⊂ [0.25, 0.70]`); verified symmetric degree-3 Chebyshev + Cholesky `P^T A P` two-level PCG with prior-voltage initial guess, `1e-8` batch Frobenius tolerance in `<= 30` iters, and `[-0.2, 1.25]` phantom stability limits; verified boundary stress Case 12 checks only finiteness and `[0, 0.8]` bounds.

---

## 6. Final Determination
All hard gates pass with zero real defects, clean anonymity, strong authentic BME grounding, verified Harbor 0.28.0 `oracle=1.0` & `nop=0.0` receipts, and decisive discrimination against two strong baselines. Approved as **`ready_for_luna`** (`score = 97`).
