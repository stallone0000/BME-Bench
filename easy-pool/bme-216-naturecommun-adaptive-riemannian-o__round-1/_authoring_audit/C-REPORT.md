# Role C Independent Quality, Real-BME-Systems Authenticity & Anonymity Audit (Round 1)

**Task ID**: `bme-216-naturecommun-adaptive-riemannian-o`  
**Theme / Stack**: `T03_MIC` / `imaging-gpu`  
**Audit Verdict**: **`ready_for_luna`**  
**Audit Score**: **97 / 100** (0 blocking defects)

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repo Verification (IRON LAW)

- **Seed & Publication Year**: Verified `seed_spec.json` (`pub_year = 2026`, *Nature Communications*, DOI `10.1038/s41467-026-72508-3`, *"Adaptive Riemannian optimization for multi-scale diffeomorphic matching"*).
- **Local Full-Text Paper**:
  - `authoring/.../paper.pdf` resolves to a valid 55-page PDF (`12,831,267` bytes, PDF 1.7, `FireANTs: Adaptive Riemannian Optimization for Multi-Scale Diffeomorphic Matching`).
  - `authoring/.../paper.txt` resolves to `155,174` characters (`>= 14,000` chars requirement) containing the full extracted paper text.
- **Provenance Mapping (`PROVENANCE.md`)**: Maps concrete paper sections, equations, and algorithm steps (§4.1 Eq. 1 / Alg. 1, §4.1.1 Eq. 2, §4.4 Eqs. 7–8, §4.4.1, §4.5, §4.4.2, §4.3.1 Eqs. 3–5, Appendix E Eqs. 12–16, §§2.3–2.4) to 10 verified upstream files (`fireants/registration/greedy.py`, `fireants/interpolator/grid_sample.py`, `fireants/losses/cc.py`, `fireants/losses/lite_lncc_backend.py`, `fireants/registration/optimizers/adam.py`, `fireants/registration/deformation/compositive.py`, `fireants/utils/imageutils.py`, `fireants/utils/warputils.py`, `fireants/registration/deformation/svf.py`, `LICENSE`), and explicitly separates Round-1 synthetic acquisition additions (bead tracks, detector offsets) from the paper's experiments.
- **Upstream Repo & Critical-Path Code Integration**:
  - `authoring/.../upstream-repo/` exists at exact commit `HEAD = 9bd0b322f23a7aa8007f01530003367fcacaef38`, matching `seed_spec.json` and `PROVENANCE.md`.
  - `environment/registration.py` directly integrates upstream `LiteLNCCLoss` and `_ScaleGrad` from `fireants/losses/lite_lncc_backend.py` (preserving `environment/LICENSE` Apache-2.0 and marking modifications on line 1), backed by native GPU `sensor.fused_lncc_loss`.
  - Prefix digest (`3521` bytes, `c71bce64043c1314b42767a417da7d883d500dedc253e0c7b29b99ad68017737`), `sensor.py` digest (`d0e8a8103a7934a1cb3cd9e29e17dbacde4eea8e3aa474d52bbbd51d311ac139`), fixed-method integrity, dynamic loss/gradient equivalence, and positive CUDA event duration are enforced at runtime (`ctrl2_bypass` = `0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Automated Leak Scan**: Full case-insensitive scan across the entire `tasks/bme-216-naturecommun-adaptive-riemannian-o/` tree returned **0 matches** for paper title/method (`fireant`), authors (`rohit`, `jena`, `pratik`, `chaudhari`, `james gee`), affiliations (`penn`, `upenn`), venue/DOI/arXiv/bioRxiv (`nature commun`, `s41467`, `10.1038`, `2404.01249`, `arxiv`, `biorxiv`), repository URLs (`github`, `gitlab`, `rohitrango`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, clean resource settings (`cpus = 2`, `memory_mb = 4096`, `gpus = 1`, `verifier.timeout_sec = 600.0`).
- **Public Manifest Match**: All 9 SHA-256 digests in `PUBLIC-HANDOFF.md` match the files on disk in `tasks/.../` bit-for-bit.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic Biomedical Engineering Computation**: Executes genuine 3D GPU multi-resolution diffeomorphic fluorescence microscopy registration on `cuda:0` through `LiteLNCCLoss` + `sensor.py`, coupling:
  1. Multi-level slice-wise detector drift/chromatic-runout/abrupt-slip rectification (`rectify`) from corrupted sparse 2-channel bead tracks (separating smooth boundary-clamped 3D tissue deformation from common stage wander, chromatic offsets, jitter, dim-region outlier bursts, and coherent false associations);
  2. Multi-scale LNCC-driven 3D diffeomorphic registration (`advance`, `scales = [4, 2, 1]`, `counts = [14, 16, 22]`, `kernel_sizes = [3, 5, 5]`, `smooth_dr = 0.0006`) under anisotropic voxel pitches, uneven staining/attenuation, and mismatched optical PSF blur;
  3. High-precision two-way diffeomorphic inversion (`inverse`) satisfying discrete 8-corner Jacobian volume preservation (`[0.05, 6.0]`) and physical Green-Lagrange strain fidelity.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, keeps default `root` user intact, and runs 100% offline deterministically.
  - `environment/docker-compose.yaml` reserves 1 NVIDIA GPU cleanly.
  - Oracle peak RSS = `1.857 GiB` (`<= 3.0 GiB`), peak PyTorch CUDA allocation = `0.168 GiB` (`<= 2.0 GiB`), wall time = `19.77 s` (`<= 480 s` suite / `600 s` verifier).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **No Algorithm Recipe Leak**: `instruction.md` and `environment/CONTRACT.md` specify only coordinate conventions, acquisition protocol, hard invariants, exact metric definitions, and acceptance thresholds — zero closed-form algorithm hints.
- **Solution Hygiene**: `solution/solve.sh` only appends `solution/extension` below `# Editable extension` in `/workspace/registration.py`; zero `/tests/` access, zero runtime cheating.
- **Discrimination Controls (verified directly from `authoring/.../b-controls/r1/frozen_*/results.json`)**:
  - `frozen_ctrl1_nop`: `reward = 0.0` (`77/107`, fails 30/36 SLAs)
  - `frozen_ctrl2_bypass`: `reward = 0.0` (`5/8`, rejected at integrity/loss-equivalence/CUDA gates)
  - `frozen_ctrl3_naive_decoupled`: `reward = 0.0` (`77/107`, fails 30/36 SLAs)
  - `frozen_ctrl4_strong_competent_baseline` (inspected source: genuine multi-res Adam + Gaussian smoothing + Huber-IRLS Tikhonov per-slice rectification + 10-step fixed-point inverse): `reward = 0.0` (`71/107`, passes all 71 non-SLA checks, fails **36/36** SLAs; Pooled `A=0.04366`, `B=0.06648`, `C=0.05065`, `D=0.09749`, `E=0.00253`, `F=0.02769`)
  - `frozen_r0_winner` (archived Round-0 `gpt-6.2-sol medium` winner): `reward = 0.0` (`71/107`, fails **36/36** SLAs; Pooled `A=0.10227`, `B=0.17451`, `C=0.05901`, `D=0.10957`, `E=0.00236`, `F=0.12188`)
- **Fair Oracle Headroom**: All 36 SLA cells pass with `min_headroom = +17.99%` (`>= 15%` fair headroom rule), `max_headroom = +75.29%` (Pooled: `A +22.4%`, `B +21.7%`, `C +24.2%`, `D +30.0%`, `E +72.9%`, `F +41.2%`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected Role B's native Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (executed at `15:38:39–15:40:27 +0800`, strictly after the last task file edit at `15:35:05 +0800`, sharing identical `task_checksum = 4e3f7fcae6c38b992f135fad58a41b06607b6ded2e809ef2d9b5497abd1577f3`):

| Run | Trial ID | `reward.txt` | `exception_info` | `reward_valid` | Verifier Cases | Wall (s) | CUDA (ms) | Peak RSS (GiB) | Peak VRAM (GiB) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| `oracle` | `bme-216-naturecommun-adaptive-ri__3joo9bQ` | **1.0** | `null` | `true` | **107 / 107** | 19.77 | 5211.6 | 1.857 | 0.168 |
| `nop` | `bme-216-naturecommun-adaptive-ri__Rv9VRn5` | **0.0** | `null` | `true` | **77 / 107** | 51.94 | 503.5 | 1.772 | 0.168 |

All 9 hidden families (`integrity_and_anti_bypass`, `block1`–`block5`, `hard_invariants_and_diffeomorphism`, `regime_and_pooled_slas`, `boundary_stability_determinism_and_resources`) executed completely.

---

## 6. Ground-Truth Spot-Check (`tests/hidden_grader.py` vs `environment/CONTRACT.md`)

1. **Metric B (95th-percentile raw localization & `R(c, q, b)`) + Forward/Rectify Sign Consistency**: Verified `eval_table_R_f64` clamps `q_z` to `[0, D-1]`, linearly interpolates adjacent rows, leaves `x, y` unbounded, uses `a_list[-1]` over both channels and `floor(n/8)`-cropped centers, and linearly interpolates at zero-based rank `0.95*(M-1)`. Verified physical sign consistency across `generate_pair_data` (`raw_mov` sampled at `x - b_x, y - b_y`), `ref_rectify_scan` (`raw_mov` sampled at `q + a`), `ref_observe`, and bead tracks `r = R(c, p + t(p), b)`. **Exact match.**
2. **Metrics C & D (Physical Jacobian & Green-Lagrange Strain)**: Verified `physical_jacobian_f64` computes centered differences `(2 * pitch)` in interior and one-sided differences on outer faces in `float64` **before** cropping `floor(n/8)` per end, clamps `det J(u)` at `1e-10` for `C`, and computes `||E(u) - E(t)||_F` over all 9 entries for `D`. **Exact match.**
3. **Discrete 8-Corner Elementary-Cell Volume Ratios**: Verified `check_discrete_volume_ratios` evaluates all 8 corners `(cz, cy, cx) in {0, 1}^3` of every elementary cell with `high - low` incident edges in `(x, y, z)` column order and enforces `[0.05, 6.0]` on both final forward (`u`) and reverse (`v`) maps. **Exact match.**
4. **Acceptance Table & Regime Scopes**: Verified all 36 SLA limits in `LIMITS` and all 6 block groupings in `REGIME_BLOCKS` match `CONTRACT.md` verbatim, alongside Metric E (two-way clamped `float64` trilinear RMS over all native centers) and Metric F (equal-weighted mean over all 3 pyramid levels, 2 channels, and `D` native slices). **Exact match.**

---

## 7. Final Decision

Zero blocking defects across provenance, anonymity, real-BME-systems authenticity, fairness, discrimination, and native Harbor 0.28.0 verification receipts. Approved as **`ready_for_luna`** with score **97 / 100**.
