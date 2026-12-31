# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-256-annalsofbiom-from-case-studies-to`

**Audit Verdict**: **`ready_for_luna`**  
**Audit Score**: **96 / 100**  
**Defects**: **0**  
**Theme / Stack**: `T06_CPS` / `physics-robotics` (CPU-only, `linux/arm64`)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)
- **Paper metadata & full-text artifacts**:
  - `seed_spec.json` confirms `pub_year = 2026` (*Annals of Biomedical Engineering*, DOI `10.1007/s10439-026-04313-4`).
  - `paper.txt` exists on disk (resolved from prefetched stash): **106,794 bytes** (`>= 14,000` chars).
  - `paper.pdf` exists on disk: valid **PDF 1.5**, **26 pages**, `14.1 MB` (`pdfinfo` & `file -L` verified).
  - `PROVENANCE.md` maps concrete paper figures/sections/equations (Figs. 1–2, 4, 5; Eqs. 1–15; Image Analysis/MRA, 4D Flow, Cine-MRI, Simulation Preprocessing/Mesh Generation, Boundary Condition Definition, Simulation Framework, Results) directly to upstream source files and line ranges (`Dicoms_to_vtk.py:56–164`, `utils/utils_registered.py:65–234, 237–377, 380–390, 394–481, 483 ff.`, `Model_generation.py`, `Mesh_generation.py`), and transparently documents scope boundaries and benchmark extensions.
- **Official upstream repo & critical-path integration**:
  - `upstream-repo/` exists with exact `HEAD` commit `e0dd0c536f3b9b2f99c9e3880188ff41380934cb`, matching `seed_spec.json` and `PROVENANCE.md`.
  - Substantive upstream numerical kernels are directly integrated on the critical execution path:
    - `environment/Dicoms_to_vtk.py` executes the exact coordinate swap (`swapaxes(0,1)`), spatial flip (`flip_y=True`), component sign (`minus_w=True`), component permutation (`0<-1, 1<-2, 2<-0`), and weighted polynomial eddy-current correction from `upstream-repo/Dicoms_to_vtk.py`.
    - `environment/background.py` directly extracts `_poly_exponent_list_3d`, `_build_design_matrix`, `eddy_current_correction`, and `gaussian_smooth_velocity` from `upstream-repo/utils/utils_registered.py` (lines 237–390).
    - `environment/utils_registered.py` directly extracts `unalias_velocity_laplacian_4d` from `upstream-repo/utils/utils_registered.py` (lines 394–481), and the oracle `solution/solve.sh` genuinely invokes `unalias_velocity_laplacian_4d`, `_poly_exponent_list_3d`, and `_build_design_matrix` via `Dicoms_to_vtk.process`.
    - Role B's `standalone_bypass` control fails (`reward = 0.0`, `102/113`, failing 6/6 pooled and 5/5 worst-regime SLAs).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Full-tree regex scan** across `tasks/bme-256-annalsofbiom-from-case-studies-to/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **0 hits** for paper title, author surnames, journal/venue, DOI, arXiv/bioRxiv/medRxiv IDs, GitHub/GitLab URLs, upstream repo name/SHA, or task slug.
  - **0 hits** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Upstream inline citation comments (e.g., Ebbers et al., Loecher et al. DOI) were cleanly removed in `environment/background.py` and `environment/utils_registered.py`.
- **Metadata & digest checks**:
  - `task.toml` has `author_name = "BME-Bench"`, `category = "T06_CPS"`, `difficulty = "hard"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]`.
  - All 8 public file SHA-256 digests match `PUBLIC-HANDOFF.md` bit-for-bit, and `tests/ref_env/{Dicoms_to_vtk.py, background.py}` are byte-identical to `environment/`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Gate (PASS)
- **Authenticity**: Genuine biomedical fluid-mechanics & 4D Flow MRI reconstruction task grounded in the upstream aortic preprocessing toolkit. Solving it requires coupling dual-VENC multi-fold phase unwrapping (including high-VENC wraps and transverse wraps), robust moving-tissue & cubic time-varying eddy-current background suppression, exact separable Gaussian partial-volume PSF deconvolution with no-slip boundary conditions (`r = R`), robust outlier/dropout/correlated-artifact rejection, and incompressible divergence-free regularization. Not an offline JSONL puzzle and not a generic ML `model.fit()` wrapper.
- **Container & runtime**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, requires no GPU (`gpus = 0`), and runs 100% offline deterministically.
  - Peak verifier worker RSS is **`119.93 MiB`** (`<< 3072 MiB` / 3 GiB budget); oracle verification takes **`22.366 s`** (`26.8×` margin under the `600 s` verifier timeout).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)
- **Anti-shortcut & contract clarity**:
  - Not a self-fuzzable exact-output or self-certifiable convex KKT puzzle; `environment/CONTRACT.md` specifies exact geometry, units (`mm`, `mm/s`, `mL/s`, `Pa`, `1/s`, dimensionless OSI), separable Gaussian PSF kernel (`floor(4*sigma+0.5)`, `mode='nearest'`), hard gates, and all 6 pooled + 5 worst-regime unrounded inclusive thresholds without leaking closed-form solution recipes.
  - `solution/solve.sh` is self-contained, modifies only `/workspace/utils_registered.py`, and does not touch or read `/tests/`.
- **Fair oracle headroom**: Every single continuous SLA has **`>= 15%`** headroom (minimum `+15.47%` on Pooled Oscillation `0.00776 <= 0.00918`; worst-regime minimum `+23.51%` on `B_shear_oscillation`; others `+33.3%` to `+78.4%`). Zero flaky host-load microbenchmarks.
- **Verified wrong-control discrimination** (independently verified against `authoring/.../b-controls/logs/*/results.json` and `reward.txt` + source code inspection of `control_strong_baseline.py` and `control_strong_cg_l2.py`):
  - `nop`: `reward = 0.0` (`2/3`, fails integrity gate)
  - `tampered_driver`: `reward = 0.0` (`2/3`, fails integrity gate)
  - `standalone_bypass`: `reward = 0.0` (`102/113`, fails `6/6` pooled, `5/5` worst-regime)
  - `decoupled`: `reward = 0.0` (`102/113`, fails `6/6` pooled, `5/5` worst-regime)
  - `strong_baseline` (order-2 bg refit + 4D Laplacian unwrap + dual-VENC fusion + 3D FFT Wiener deconv): `reward = 0.0` (`102/113`, fails `6/6` pooled, `5/5` worst-regime)
  - `strong_cg_l2` (genuinely competent ultra-strong baseline: robust Huber order-2 bg + dual-VENC unwrap + exact masked adjoint CG PSF deconv + div-free + temporal regularization): `reward = 0.0` (`103/113`, fails `5/6` pooled, `5/5` worst-regime)

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS — No Redundant Re-Run)
Inspected actual Harbor 0.28.0 trial outputs under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle** (`bme-256-annalsofbiom-from-case-studies-to-oracle/bme-256-annalsofbiom-from-case-s__k8g3ix8/`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `113 / 113` checks passed across `integrity` (3), `interface` (1), all 12 hidden regimes `R01`–`R12` (96 scans), `determinism_and_resources` (2, `max_abs_diff=0.0`, `peak_rss_mib=119.93`), `pooled_accuracy` (6), and `worst_regime_accuracy` (5); `elapsed_sec = 22.366`.
- **Nop** (`bme-256-annalsofbiom-from-case-studies-to-nop/bme-256-annalsofbiom-from-case-s__MjCqxum/`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `2 / 3` passed (`utils_registered_modified` failed on untouched starter digest `4ec3dcdb...`).

---

## 6. Independent Ground-Truth & `CONTRACT.md` Spot-Checks (PASS)
Executed 5 direct mathematical/contract checks inside `bmebench-base-physics-robotics:arm64` (`--network=none`):
1. **Registration inverse**: Verified `phantom_suite._invert_registered_geometry` is the exact bitwise inverse of `Dicoms_to_vtk.registered` spatial/component remapping (`swapaxes`, `flip`, `comp_sign`, permutation).
2. **PSF kernel fidelity**: Verified `scipy.ndimage.gaussian_filter(..., mode="nearest", truncate=4.0)` matches `CONTRACT.md`'s explicit normalized Gaussian with radius `floor(4*sigma + 0.5)` and nearest-value extension to `< 1e-14` across `[0.45, 0.90]`.
3. **Full 96-scan parameter & invariant compliance**: Generated all 96 hidden scans (`12` regimes × `8` scans) and confirmed every scan stays strictly inside `CONTRACT.md` bounds (`d ∈ [1.633, 1.946]`, `h = 3.75`, `R/d ∈ [6.565, 7.367]`, `dt ∈ [0.0353, 0.0493]`, `sxy ∈ [0.635, 0.887]`, `sz ∈ [0.477, 0.744]`, `mag ∈ [0.040, 1.400]`, `venc_low ∈ [256.9, 515.4]`, `venc_hi ∈ [803.7, 2314.8]`, `max_speed(U) = 2118.9 mm/s <= 3000`), truth `U` passes all hard gates, and `score_scan(U, U)` is identically `0.0`.
4. **Jet 95th percentile & ties**: Verified `np.percentile(..., 95.0, method="linear")` matches `CONTRACT.md`'s exact linear interpolation at zero-based index `0.95 * (count - 1)` and `U_lumen_z >= p95` includes all ties.
5. **Wall shear / OSI edge case & units**: Verified dimensional consistency (`Pa`, `1/s`, `mL/s`, `mm/s`, dimensionless OSI) and `O(0) = 0.5` under `max(A(W), 1e-12)`.

---

## Final Decision
Zero real defects identified. Task `bme-256-annalsofbiom-from-case-studies-to` is **approved (`ready_for_luna`, score `96`)**.
