# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-253-cmame-an-agglomeration-based-multi` (Round 1)

- **Verdict**: `ready_for_luna`
- **Score**: `98 / 100`
- **Real Defects**: `0`
- **Audited Task Directory**: `/data/shared/benchmarks/bme-bench/tasks/bme-253-cmame-an-agglomeration-based-multi`
- **Audited Authoring Directory**: `/data/shared/benchmarks/bme-bench/authoring/bme-253-cmame-an-agglomeration-based-multi`

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (Iron Law) — PASS
- **`seed_spec.json`**: `pub_year = 2026` (CMAME, `https://doi.org/10.1016/j.cma.2026.119298`, arXiv `2602.16312`), `repo_url = https://github.com/fdrmrc/polydeal`, `head_sha = ac064ca8fb486882a50cbaa430ce7352bb0b5c79`.
- **Full-Text Paper Artifacts**:
  - `paper.pdf`: exists on disk (`6,484,075` bytes, valid `PDF document, version 1.7`, 41 pages).
  - `paper.txt`: exists on disk (**99,066 chars**, 3,012 lines, well above `14,000` chars).
- **Official Upstream Repository**:
  - `upstream-repo/` exists on disk and `git rev-parse HEAD` resolves to exact `ac064ca8fb486882a50cbaa430ce7352bb0b5c79`.
  - Every upstream anchor mapped in `PROVENANCE.md` (`examples/monodomain_DG2D.cc`, `examples/monodomain_DG3D.cc`, `include/utils.h`, `include/agglomerator.h`, `include/poly_utils.h`, `include/multigrid_amg.h`) exists in `upstream-repo/` and maps concretely to `§§2.1–2.3.1`, `§§3–3.1`, `§4.1 Algorithms 1–2`, `§5.1 Algorithm 3`, and `§§5.2, 6, 6.1`.
- **Substantive Critical-Path Integration**:
  - `environment/poly_utils.h` retains the upstream Boost.Geometry `Rtree_visitor` and `extract_children_of_level` (`include/poly_utils.h:145–397`) adapted to serial cell IDs; agents must complete `sheet::fill_injection_matrix` on top of unchanged `sheet::partition(n)`.
  - `environment/native.cc` preserves the upstream 2D monodomain ionic parameters (`Cm=1e-2, sigma=12e-2, kappa=19.5, epsilon=40, gamma=0.1, a=1.3e-2`) and `Iion`/`update_w_and_ion` kernel from `examples/monodomain_DG2D.cc`, compiled to `/opt/sheet.so` and invoked by `sheet.py` (`sheet.groups`, `sheet.reaction`).
  - Role B's `r1_c2_standalone_bypass` control proves bypassing Q1 bilinear injection fails with `reward = 0.0` (`8/71` checks, 10/10 failed families).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS
- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/**`):
  - Paper title: **0** matches.
  - Individual authors (`Feder`, `Africa`): **0** matches.
  - Venue (`CMAME`, `Computer Methods in Applied Mechanics`): **0** matches.
  - DOI / arXiv / bioRxiv IDs (`10.1016`, `119298`, `2602.16312`): **0** matches.
  - GitHub / GitLab URLs (`github`, `gitlab`, `fdrmrc`): **0** matches (only standard SPDX Apache-2.0 / LLVM license URLs inside `environment/LICENSE.md`).
  - *Collective Copyright Note*: `environment/poly_utils.h:2` retains the Apache-2.0 §4(c) collective copyright line (`// Copyright (C) XXXX - YYYY by the polyDEAL authors`) alongside `environment/LICENSE.md`, with zero personal author names, URLs, titles, venues, DOIs, or preprint IDs. Because the task runs 100% offline (`network_mode = "no-network"`) and the quartet optical inverse problem is a synthetic benchmark extension absent from upstream, this required license notice creates no benchmark leak.
- **Entire task directory** (`tasks/bme-253-cmame-an-agglomeration-based-multi/**`):
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, task ID slug (`bme-253`), and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0** matches.
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `network_mode = "no-network"`, `cpus = 2`, `memory_mb = 3072`, `storage_mb = 8192`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Public SHA-256 Manifest**: All 12 public files match `PUBLIC-HANDOFF.md` verbatim.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS
- **Authentic BME Physics & Numerical Methods**: Executes an end-to-end 2D SIPG Q1 discontinuous Galerkin cardiac electrophysiology monodomain PDE (`sheet.py` + `native.cc` `/opt/sheet.so`), Boost.Geometry R*-tree polytopic agglomeration (`poly_utils.h`), two-level multigrid PCG (`P^T A P` Cholesky coarse solve + symmetric degree-3 Chebyshev polynomial smoother), and a coupled multi-exposure quartet optical-mapping inverse problem under sub-cell camera shifts, spatial log-sensitivity gradients, exposure-wise affine drift, signed transient outliers, random missing pixels, 3×3 persistent occlusions, spatially varying pre-activation/refractoriness, and intermittent single-contact partial failure. Not an offline JSONL puzzle or generic `model.fit()` wrapper.
- **`environment/Dockerfile`**:
  - Authorized base image: `FROM bmebench-base-physics-robotics:arm64`.
  - Default `root` user retained.
  - Two-thread deterministic env vars (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
  - Compiles `/opt/sheet.so` offline against installed Boost 1.83 (`g++ -std=c++17 -O2 -fPIC -shared`) and freezes immutable verifier copies in `/opt/fixed/{sheet.py, transfer.cc, batch.py}`.
- **Resource & Determinism Budget**: Combined peak RSS `810.42 MiB` (`<= 3072 MiB`), verifier runtime `65.79 s` (`9.12×` margin under `600 s`), 2-thread determinism `max_diff = 0.000e+00`.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination — PASS
- **Non-Triviality & Zero Recipe Leak**: Nonconvex coupled PDE + optical inverse problem requiring joint separation of per-shot optical nuisance parameters (translation, log-gain plane, per-exposure affine drift) from intermittent single-contact partial failure within each 4-shot quartet, under model mismatch (hidden asymmetric contact shoulders). `CONTRACT.md` specifies exact coordinates, Q1 corner ordering, forward PDE and optical equations, replay preconditioner, and acceptance formulas without leaking any inverse solver recipe.
- **Oracle Integrity (`solution/solve.sh`)**: Cleanly implements Q1 bilinear prolongation in `poly_utils.h` and a principled multi-stage estimator in `estimate.py` (masked FISTA initialization, shared elliptical + 3rd-order profile parameterization, robust joint camera/contact Gauss-Newton with projected reaction Jacobian, and adaptive intact-shot coupling). Zero `/tests/` access, zero hardcoded seeds/regimes, zero forbidden syscalls.
- **Fair Oracle Headroom (`>= 15%` required across all 12 locks)**:
  - Pooled headroom: Core `+19.39%`, Spill `+22.60%`, Loss `+18.70%`, Intact `+20.67%`, Late `+19.11%`, Charge `+19.82%`.
  - Worst-regime headroom: Core `+19.46%`, Spill `+24.70%`, Loss `+23.97%`, Intact `+22.36%`, Late `+24.18%`, Charge `+24.91%`.
- **Verified Round-1 Discrimination Matrix (`b-controls/r1_summary.json`, 7 controls)**:
  - `r1_c1_nop`: `reward = 0.0` (`6/71`, 10/10 failed families).
  - `r1_c2_standalone_bypass`: `reward = 0.0` (`8/71`, 10/10 failed families).
  - `r1_c3_decoupled_static`: `reward = 0.0` (`17/71`, 9/10 failed families).
  - `r1_c4_strong_per_shot_nonlinear`: `reward = 0.0` (`18/71`, 9/10 failed families — strong per-shot 3-step nonlinear DG + shift/gain/3 planes + robust IRLS + cubic skew).
  - `r1_c5_quartet_unconstrained_amps`: `reward = 0.0` (`50/71`, 9/10 failed families — strong quartet shared geometry + optical shift/gain/planes + nonlinear DG + 4 unconstrained amplitudes; passes Core/Spill, fails Loss/Intact/Late/Charge across all 8 regimes).
  - `r1_c6_quartet_uniform_average`: `reward = 0.0` (`33/71`, 9/10 failed families — strong quartet shared geometry + uniform cross-shot amplitude shrinkage; passes Intact, fails Loss at `3.24×` cap plus Core/Spill/Late/Charge across all 8 regimes).
  - `r1_c7_r0_winner_archived`: `reward = 0.0` (`17/71`, 9/10 failed families — archived Round-0 winning `gpt-6.2-sol medium` submission fails every metric across all 8 regimes by `6×–18×`).

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks — PASS
- **Harbor `oracle` Receipt** (`synth/b-verify-jobs/bme-253-cmame-an-agglomeration-based-multi-oracle/bme-253-cmame-an-agglomeration-b__yJ4g8BP`):
  - `verifier/reward.txt` == `1.0`, `result.json` has `exception_info: null`, `task_checksum = 0940049d6699df788e548a5a9032b7f52d5558f027d8734813f7facbca2948a2`.
  - `verifier/results.json`: `71/71` PASS across all 10 families (`transfer_and_interface`, `r0`–`r7`, `pooled_accuracy`), `total_sec = 65.7921 s`, `peak_rss_mib = 810.42 MiB`, `max_iters = 5 / 30`.
- **Harbor `nop` Receipt** (`synth/b-verify-jobs/bme-253-cmame-an-agglomeration-based-multi-nop/bme-253-cmame-an-agglomeration-b__bb5JZYV`):
  - `verifier/reward.txt` == `0.0`, `result.json` has `exception_info: null`, identical `task_checksum = 0940049d6699df788e548a5a9032b7f52d5558f027d8734813f7facbca2948a2`.
  - `verifier/results.json`: `6/71` PASS, `65/71` FAIL, `total_sec = 9.9842 s`.
  - Timestamp hygiene confirmed: latest task file mtime (`2026-12-31T09:03:56.959Z`) strictly precedes both `oracle` (`09:04:07.605Z`) and `nop` (`09:05:45.736Z`).
- **Direct Ground-Truth Spot-Checks (`tests/verify.py` vs `environment/CONTRACT.md`)**:
  1. **Optical Acquisition & Shift Convention (`generate_regime`)**: Verified separable Gaussian blur `ky[i, j] * kx[l, k]` via `np.einsum("ij,fjk,lk->fil", ky, v3, kx)` with `r_j - r_i - s` sign convention, row-normalized over all sheet cells without exterior extension, plane coordinates `p_i = (1, 2*r_ix/n - 1, 2*r_iy/n - 1)`, log-gain `exp(p_i · c)`, and exposure-wise drift `p_i · d_f`. Exact match to `CONTRACT.md`.
  2. **Hidden Regime Parameter Bounds (`REGIMES`)**: Verified all 8 regimes stay strictly inside `CONTRACT.md` intervals (`dt ∈ [0.00015, 0.00026]`, `rx,ry ∈ [0.08, 0.72]`, `blur ∈ [0.58, 0.90]`, `noise ∈ [0.0065, 0.0105]`, `sites ∈ {4, 5}`, `s_max ≤ 0.64`, `c_max ≤ (0.22, 0.16, 0.16)`, `d_std ∈ [0.015, 0.026]`, `miss ∈ [0.12, 0.28]`, `occ=(3,3)`, `out_p ∈ [0.025, 0.065]`, `alpha ∈ [0.08, 0.15]`, separation `3.6 ≥ 3.5`, widths `∈ [0.60, 1.88]`).
  3. **Two-Level PCG Preconditioner, Insulation & All 6 Metrics (`replay_two_level`, `compute_metrics`, `LIMITS_REGIME`, `LIMITS_POOLED`)**: Verified exact forward/reverse Chebyshev weights `1 / (L * (0.55 + 0.45 cos(j π / 6)))` for `j=1,3,5`, Cholesky on `P^T A P`, batch Frobenius PCG (`<= 1e-8` in `<= 30` iters), insulation imbalance `|sum(M u_next - rhs)| <= 1e-5`, stability `[-0.2, 1.25]`, exact `Core`/`Spill`/`Loss`/`Intact`/`Late`/`Charge` definitions (including 4×4 origin-aligned block partition `reshape(4, 4, 4, 4, B).sum(axis=(1, 3))`), unweighted 8-regime pooled mean, and unrounded `<=` comparisons matching all 12 limits in `CONTRACT.md`.

---

## 6. Final Determination
All Iron Law, Real-BME-Systems, anonymity, fairness, Harbor 0.28.0 receipt, and Round-1 discrimination gates pass with zero real defects. Approved as **`ready_for_luna`** (`score = 98`).
