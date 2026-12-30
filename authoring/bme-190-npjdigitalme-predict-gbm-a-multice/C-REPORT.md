# Role C Independent Audit Report — `bme-190-npjdigitalme-predict-gbm-a-multice` (Round 2)

- **Task ID**: `bme-190-npjdigitalme-predict-gbm-a-multice` (`T10_TDST`, `physics-robotics`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding — PASS

- **Publication Year & Metadata**: `seed_spec.json` confirms `pub_year = 2026` (within 2025–2026), venue `npj Digital Medicine`, DOI `10.1038/s41746-026-03194-0`.
- **Full-Text Paper Verification**:
  - `authoring/bme-190-npjdigitalme-predict-gbm-a-multice/paper.pdf` resolves to a valid 17-page PDF (`PDF document, version 1.7`, 4,936,078 bytes, verified via `file -L` and `pdfinfo`).
  - `authoring/bme-190-npjdigitalme-predict-gbm-a-multice/paper.txt` exists on disk at **80,647 bytes** (`>= 14,000` chars).
- **Official Upstream Repo Verification**:
  - `authoring/bme-190-npjdigitalme-predict-gbm-a-multice/upstream-repo/` resolves via `git rev-parse HEAD` to exact commit `e845f0f70563339743600a264725391673761d39` (matching `seed_spec.json` and `PROVENANCE.md`).
  - `PROVENANCE.md` maps concrete paper sections/figures/equations (§2, §4, Fig. 2, Fig. 6, Table 2a/b, unnumbered `Coverage = |target ∩ rec| / |rec|`) directly to upstream repo source files and line ranges:
    - `predict_gbm/preprocessing/norm_ss_coregistration.py` (`read_ants_affine_pre_to_post_mm`, lines 336–361; longitudinal refinement handoff, lines 584–594)
    - `predict_gbm/evaluation/evaluate.py` (`create_standard_plan` L28, `topk_plan` L49, `generate_distance_fade_mask` L120, `evaluate_tumor_model` L178)
    - `predict_gbm/evaluation/metrics.py` (`recurrence_coverage`, `is_binary_array`)
  - Spot-checked the upstream files directly against `environment/preprocessing/norm_ss_coregistration.py`, `environment/evaluation/evaluate.py`, and `environment/evaluation/metrics.py`: the benchmark directly adapts these upstream operators (retaining the Apache-2.0 `LICENCE` with changed-unit headers) and routes execution through immutable `pipeline.evaluate`.
  - Critical-path integration is enforced via immutable SHA-256 checks + runtime module-global call hooks; Role B's `standalone-bypass` control scores `0.0` (11/45 checks, failing `F1..F7`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS

- Full recursive regex audit across `tasks/bme-190-npjdigitalme-predict-gbm-a-multice/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **0 hits** for paper title (`PREDICT-GBM`), author surnames, venue (`npj Digital Medicine`), DOI (`10.1038/s41746`), arXiv/bioRxiv IDs (`2509.13360`), GitHub/GitLab URLs (`brainlesion`, `github.com`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Only HTTP URLs in `tasks/` are standard Apache 2.0 license URLs in `environment/LICENCE`.
- `task.toml` verified: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T10_TDST"`, `verifier.timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no** `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS

- **Authentic Biomedical Engineering Computation**: Genuine 3D longitudinal glioblastoma MRI deformable registration and physical-space radiotherapy target coverage auditing. Solvers must invert coupled multi-stack MRI acquisition physics (shared opposing-sign phase susceptibility distortion `B` with local Jacobian intensity compression `1 + s D_0 B`, zero-sum 4-packet SE(3) rigid motion `R[m,k] = exp([ω[m,k]]×)` and gains, nonlinear anatomical warp composition `p = q + g*(q)` with surgical cavity expansion, smooth receive bias, axial slice attenuation/ghosts, and directional causal slice-history readout `ρ = 0.28 / 0.34`) while enforcing diffeomorphic invariants, conservative trilinear mass transport, and causal radiotherapy target freezing (`15 mm` physical margin Plan 0 + iso-volumetric top-K Plan 1 with anisotropic distance-fade fallback). Not a JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Resource Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`), and runs 100% offline deterministically on CPU.
  - Observed peak RSS in Harbor oracle verification: **138.6 MiB** (`<= 3072 MiB` budget).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate — PASS

- **Anti-Shortcut**: High-dimensional coupled nonlinear inverse problem with private hidden regimes; `CONTRACT.md` specifies exact forward acquisition physics, interfaces, and metrics without leaking any closed-form solver or optimization recipe.
- **100% Fairness**: Every tested invariant, coordinate convention (LPS mm, `(0,0,0)` origin, centred affine, pull displacement convention), Plan 0/1 rule (physical Euclidean distance, `float32(1-d/D)` global-`D` fallback, larger C-order flat index tie-breaking), Jacobian/strain/tetrahedra formula, round-trip/duality/joint-risk bound, and all 25 continuous ceilings are explicitly defined in `instruction.md` + `environment/CONTRACT.md`.
- **Oracle Headroom & Cleanliness**:
  - All 25 continuous ceilings clear with **`>= +15.22%` headroom** (`+15.22%` on `Compound:log_volume_change` up to `+48.97%` on `Compound:target_displacement`); wall-clock margin is **8.63×** (`69.50 s` vs `600 s`).
  - `solution/solve.sh` + `solution/refine.py` + `solution/interp.cpp` implement a legitimate C++17 + SciPy L-BFGS-B multiresolution solver; zero `/tests/` access, zero cheating, zero hardcoded outputs.
- **Wrong-Control Discrimination (Verified on Disk in `b-controls-r2/` & Harbor `nop`)**:
  - `nop`: `reward = 0.0` (11/45 checks, 7/8 families failed, 0/160 safeguards).
  - `standalone-bypass`: `reward = 0.0` (11/45 checks, 7/8 families failed).
  - `decoupled-static`: `reward = 0.0` (16/45 checks, 5/8 families failed `F3..F7`).
  - `strong-competent-baseline`: `reward = 0.0` (28/45 checks, 3/8 families failed `F4_regime_distortion`, `F6_regime_compound`, `F7_pooled_cohort_and_safeguards`, 15/25 ceilings failed, 14/160 safeguards failed).
  - Archived Round 1 `r1-winner`: `reward = 0.0` (16/45 checks, 5/8 families failed `F3..F7`, 25/25 ceilings failed, 160/160 safeguards failed).

---

## 5. Native Harbor 0.28.0 Receipts Verification — PASS

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Freshness & Checksum Integrity**: Latest task file mtime (`2026-12-30T10:21:09Z`) precedes both Harbor runs (`10:21:20Z` and `10:22:52Z`), and both trials record identical `task_checksum = 1653f1c9680126d924c98ce2e84d1a4828563b44f658e3935d53b477147e59e8`. All 6 workspace SHA-256 hashes in `tests/run_verifier.py` (`PRESERVED_SHA256`, `STARTER_SHA256`) match `tasks/.../environment/` byte-for-byte.
- **Oracle Receipt** (`bme-190-npjdigitalme-predict-gbm-a-multice-oracle/bme-190-npjdigitalme-predict-gbm__M7DatY2`):
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `45/45` checks passed across all 8 families (`160/160` pairs, `160/160` safeguards), `wall_sec = 69.50 s`, `peak_rss_mib = 138.6 MiB`.
- **Nop Receipt** (`bme-190-npjdigitalme-predict-gbm-a-multice-nop/bme-190-npjdigitalme-predict-gbm__6zTkipM`):
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `11/45` checks passed (7/8 families failed, `0/160` safeguards), `wall_sec = 25.11 s`, `peak_rss_mib = 120.2 MiB`.

---

## 6. Ground-Truth Mathematical Spot-Checks (`tests/` vs `CONTRACT.md`) — PASS

1. **6-Tetrahedra Strict Orientation (`tests/metrics_verifier.py:min_tetrahedron_ratio`)**: Verified all 6 axis permutations and their parity signs (`(0,1,2):+1`, `(0,2,1):-1`, `(1,0,2):-1`, `(1,2,0):+1`, `(2,0,1):+1`, `(2,1,0):-1`), mapped vertex displacements `X + u`, successive edge scalar triple product `(v1-v0)·((v2-v1)×(v3-v2)) / (sgn * prod(spacing))`, and strict positivity (`tet_min > 0.0`) across all grid cells including exterior. Exact match with `CONTRACT.md`.
2. **Jacobian & Trace-Free Green–Lagrange Strain (`tests/metrics_verifier.py:jacobian_and_strain`)**: Verified `np.gradient(..., sp[b], axis=b, edge_order=1)` matches centred interior / first-order one-sided face differences without mask-boundary adjustment, `F = I + Du`, `C = FᵀF` via `einsum("...ka,...kb->...ab", F, F)`, `S = 0.5 * (C - (tr(C)/3) I)`, and 9-entry squared Frobenius norm. Exact match with `CONTRACT.md`.
3. **Acquisition Physics, Plan 1 Tie-Breaking/Fallback & Adjoint Duality (`tests/phantom_gen.py`, `tests/metrics_verifier.py`)**:
   - Verified `q = c + t[m,k] + R[m,k](y - c + s B e)`, `p = q + g*(q)` (trilinear edge-clamped), `order=3` spline with `prefilter=True, mode="nearest"`, intensity factor `(1 + a[m,k])(1 + s D_0 B)`, and directional slice-history recurrence (`m=0` increasing axis 2 `ρ=0.28`, `m=1` decreasing axis 1 `ρ=0.34`, zero reset off support).
   - Verified Plan 1 stable ascending `argsort` on sorted `np.flatnonzero(brain)` with `[-k:]` selects the larger C-order flat index on ties, and sparse fallback computes `float32(1 - d/D)` with global grid maximum `D`.
   - Verified adjoint duality `sum(P M) == sum(H U)` and `sum(P R) == sum(H V)` holds identically to `1e-9` as exact transpose operators of clamped trilinear interpolation.

---

## 7. Final Decision

Zero defects found. All hard gates, authenticity checks, anonymity scans, ground-truth spot-checks, control discrimination, and Harbor 0.28.0 receipts are verified. **Approved: `ready_for_luna` (score: 96/100).**
