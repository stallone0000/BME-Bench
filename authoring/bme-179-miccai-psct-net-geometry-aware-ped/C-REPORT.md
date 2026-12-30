# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-179-miccai-psct-net-geometry-aware-ped`
- **Theme / Stack**: `T02_BIIP_TECH` / `imaging-gpu` (`linux/arm64`, Docker + Harbor 0.28.0)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **97 / 100**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

| Check | Evidence | Status |
|---|---|---|
| `pub_year in (2025, 2026)` | `seed_spec.json` reports `pub_year = 2026` (MICCAI 2026 Workshops / PedAItrics, arXiv:2606.19867v4). | PASS |
| `paper.pdf` valid on disk | Symlink resolves to valid `PDF document, version 1.7` (13 MiB, 11 pages). | PASS |
| `paper.txt` >= 14,000 chars | Symlink resolves to full text of **25,804 bytes** (`>= 14,000` chars). | PASS |
| `PROVENANCE.md` crosswalk | Maps §§2.1–2.5 (Eqs. 1–4, Figs. 1–3) and §§3–4 (Tables 1–3, Figs. 4–5) to exact upstream repo files (`lib/model/nets/generator/{back_pro.py,drr_projector_new.py,X2CT_BP.py,blocks.py}`, `drr_projector/{drr_projector.cpp,dp_trilinear_cuda.cu,dp_nearest_cuda.cu}`, `lib/model/multiView_CTGAN.py`, `lib/model/loss/map_loss.py`, `test.py`, `lib/utils/metrics_np.py`) and explicitly separates adapted code from phantom engineering extensions. | PASS |
| `upstream-repo/` exact `head_sha` | `git -C upstream-repo rev-parse HEAD` matches `bce99ab4ee85675ed27d4819798422311e0b61b5` verbatim. | PASS |
| Substantive source integration on critical path | `environment/rays.cu` adapts `drr_projector/dp_trilinear_cuda.cu` (per-ray CUDA launch, detector center coords, normalized ray direction, 3-axis slab clipping, trilinear interpolation weights + deterministic 64-bit fixed-point transpose); `environment/geometry.py` adapts `DRRProjector` and `DRRProject` from `drr_projector_new.py`; `environment/back_pro.py` adapts `DRRBackProject` and `Backprojector` two-view mean fusion from `back_pro.py`/`drr_projector_new.py`. Standalone bypass (`c2_bypass`) fails `0.0` (`149/175`, failing `F01`, `F02`, `R01`–`R12`, `F15`). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Automated full-tree scan** across `tasks/bme-179-miccai-psct-net-geometry-aware-ped/` (covering `instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **0 matches** for paper title, `PSCT-Net`, author names, `MICCAI`, `PedAItrics`, `2606.19867`, `dydevelop`, `arXiv`, `bioRxiv`, `GitHub`, `GitLab`, `DOI`, `Springer`, or `LNCS`.
  - **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Public manifest integrity**: All 9 agent-visible files match `PUBLIC-HANDOFF.md` SHA-256 checksums byte-for-byte.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, zero `[verifier.environment]` block, `gpus = 1`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Genuine Biomedical Imaging Physics**: Executes compiled CUDA cone-beam DRR forward/adjoint ray-marching (`rays.cu` -> `/opt/rays.so` for `sm_121`) coupled with calibrated ray-length-normalized differentiable backprojection (`DRRBackProject`, `Backprojector`) and model-based two-view cranial CT attenuation reconstruction under polychromatic beam hardening (`g p / (1 + k p)`), two-exposure motion ghosting, subpixel detector drift, readout row/column stripes, bipolar impulses, missing detector bands, thin-cortex pediatric skull partial-volume modes, and combinatorial contiguous suture deficit localization, validated on both measured views and a withheld oblique view.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, compiles `/opt/rays.so` at build time, and writes `/opt/scanner.sha256`.
  - `environment/docker-compose.yaml` matches the authorized single-GPU reservation template verbatim.
  - 100% offline and deterministic (fixed seeds, deterministic 64-bit fixed-point atomic accumulation in `rays.cu`).
  - Resource footprint verified via native Harbor oracle run: peak CUDA reserved VRAM **0.826 GiB** (`<= 2.0 GiB`), combined RSS + VRAM **2.488 GiB** (`<= 3.0 GiB`), elapsed **77.278 s** (`7.76x` margin under `600 s`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Non-triviality & Anti-Shortcut**: Jointly couples non-convex continuous subpixel shifts, discrete integer ghost translations (`max(|du1|,|dv1|) in {3,4,5}`), nonlinear beam hardening, correlated detector stripes, non-Gaussian unflagged bipolar impulses, blind detector bands, unmodeled 3D texture, and discrete combinatorial contiguous suture aperture localization across 5 regions × 5 tracks × 14 sites. Not self-fuzzable or self-certifiable convex KKT.
- **No Recipe Leakage**: `environment/CONTRACT.md` specifies exact coordinates, units, forward physics, interfaces, and metrics without leaking the solver algorithm.
- **100% Fairness & Headroom**: Every tested invariant, cutoff (`0.001 mm`), shift sign convention, metric (`R`, `E`, `L`, `A`, `B`), averaging order (`float32` per-case, `float64` within-regime and pooled), `2H` regime adjustment, and unrounded limit is stated explicitly in `instruction.md` + `environment/CONTRACT.md`. Zero host-load microbenchmarks.
  - Oracle pooled headroom: **+18.19% to +37.73%** across all 6 axes (binding: `exc` at `+18.19%`, `edg` at `+18.62%`).
  - Oracle worst-regime headroom: **+21.90% to +38.88%** across all 6 axes (binding: `R07_missing_bands` `exc+2H` at `+21.90%`).
- **Baseline Discrimination**: Verified Role B's `b-controls/final_logs/*.json` receipts:
  - `c1_nop`: `0.0` (149/175, 15/15 families failed)
  - `c2_bypass`: `0.0` (149/175, 15/15 families failed)
  - `c3_naive` (calibrated lift + L2 ridge): `0.0` (157/175, 12/12 regimes failed)
  - `c4_strong` (calibrated lift + Huber IRLS + hardening + subpixel shift + stripes + suture search, no ghosting): `0.0` (157/175, 12/12 regimes failed)
  - `c4b_ghost_decoupled` (all physics incl. ghosting, 2-stage decoupled): `0.0` (157/175, 12/12 regimes failed)
  - `c5_joint_tv` (ultra-strong joint 2-view Gauss-Newton + motion search + analytic Jacobians + robust IRLS + reweighted TV + interval projection): `0.0` (162/175, 9/12 regimes failed, 4/6 pooled axes failed)
- **Solution Integrity**: `solution/solve.sh` only copies `/solution/back_pro.py` to `/workspace`; `solution/back_pro.py` does not inspect `/tests/`, mutate inputs/camera, or cheat.

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Directly inspected Role B's native Harbor 0.28.0 trial outputs under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-179-miccai-psct-net-geometry__8sHCxPm`)**:
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/reward.txt`: `1.0`
  - `verifier/results.json`: `175/175` checks passed across `15/15` families (`F01`, `F02`, `R01`–`R12`, `F15`), `elapsed_sec = 77.278`, `peak_vram_reserved = 887,095,296 B`, `combined_bytes = 2,671,529,984 B`.
- **Nop (`bme-179-miccai-psct-net-geometry__qibXZ9s`)**:
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/reward.txt`: `0.0`
  - `verifier/results.json`: `149/175` passed, `26` failed across `15/15` families, `elapsed_sec = 26.5`.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Operator Calibration, Cutoff, VJP & Tolerance (`tests/run_verifier.py` vs `CONTRACT.md`)**:
   - Confirmed `ref_inv_weights` uses `w = cam(ones)[0]` with exact `w > 0.001` cutoff and zero otherwise; `within_op_tol` uses `2e-6 + 2e-4 * |expected|`; tests `C in {1, 2, 3}`, signed features, noncontiguous inputs/gradients, oblique poses with `W == 0` rays injected with `±6.5`, inner-product adjoint identity (`<= 2e-4`), partition-of-unity conservation, acquisition-order sensitivity, and channel independence. Exact match to `CONTRACT.md`.
2. **Bilinear Shift Sign Convention & Regime Bounds (`tests/phantom_gen.py` vs `CONTRACT.md`)**:
   - Confirmed `bilinear_shift_zero(img, du, dv)` samples `(u - du, v - dv)` with strict zero extension of out-of-bounds neighbors (no wrap, no renormalization), matching "A positive shift moves content toward larger indices" and agreeing identically with `solution/back_pro.py`'s `move`/`lerp` convention.
   - Verified all 12 `REGIMES` stay strictly inside `CONTRACT.md` bounds (`g in [0.9, 1.1]`, `k in [0, 0.04]`, `|du0|,|dv0| <= 0.75`, `max(|du1|,|dv1|) in {3,4,5}`, `w1 in [0.17, 0.49]`, `sigma_rc <= 0.6`, `sigma in [0.25, 0.5]`, `p_imp <= 0.15`, `imp_mag in [2, 6]`, `c28 ~ clip(N(0, 0.85^2), -1.85, 1.85)`, active suture lengths `6..12` with uniform `[0.52, 0.76]` amplitude, `3x3x3` zero-padded texture with `sigma=0.085` and divisor 27).
3. **Scoring Formulae, Support Mask, and Anti-Bypass (`tests/run_verifier.py` vs `CONTRACT.md`)**:
   - Confirmed `R_op`, `E_op` (unpadded forward differences along x/y/z), `L_op` (mean of 24 largest entries with multiplicity), clean `A`/`B` full-detector projections, `float32` per-case -> `float64` regime/pooled averaging, exact `2H` addition for regime excess/missing bone, exact zero support check where `atlas == 0`, and all 12 numeric thresholds match `CONTRACT.md` verbatim.
   - Confirmed `F02` anti-bypass spy on `cam.trace` and observation sensitivity (`> 0.05` on multi-suture case) is sound and fair for any compliant CUDA solver.

---

## Final Decision

All mandatory hard-reject gates pass with zero defects and strong quantitative margins. Approved for Luna evaluation (**`ready_for_luna`**).
