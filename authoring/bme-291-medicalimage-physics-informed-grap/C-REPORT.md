# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-291-medicalimage-physics-informed-grap`

- **Task ID**: `bme-291-medicalimage-physics-informed-grap`
- **Theme / Stack**: `T06_CPS` / `physics-robotics` (`bmebench-base-physics-robotics:arm64`)
- **Audit Verdict**: **`ready_for_luna`**
- **Quality Score**: **96 / 100** (0 real defects)

---

## 1. Strict 2025–2026 Full-Text Paper + Official Repo Verification (PASS)

- **Seed Spec & Publication Year**: `authoring/bme-291-medicalimage-physics-informed-grap/seed_spec.json` specifies `pub_year: 2026` (*Medical Image Analysis*, Vol. 110, 2026, `103974`, DOI `10.1016/j.media.2026.103974`, arXiv `2408.07110v2`).
- **Full-Text Paper Artifacts**:
  - `paper.pdf`: exists on disk, verified valid `PDF document, version 1.7, 15 page(s)` (`%PDF-` header).
  - `paper.txt`: exists on disk, `67,613` bytes (`>= 14,000` chars requirement met by 4.8×), matching the 2026 full-text manuscript.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation/figure mapping linking Paper §3.1, §3.2.1–§3.2.4 (Fig. 2–3, Eqs. 1–4), §3.3, §4.1.3–§4.1.5, §4.2, and §5 to exact upstream repository files (`datasets.py`, `transforms/fem.py`, `transforms/skeleton.py`, `main.py`, `utils.py`, `models/pointnet.py`, `models/se_pointnet.py`).
- **Upstream Repository & Critical-Path Integration**:
  - `authoring/bme-291-medicalimage-physics-informed-grap/upstream-repo/` exists on disk with git `HEAD == 901ba3eeacb3feaffa43fe5d15c970a23a80bb2d`, exactly matching `seed_spec.json` `head_sha`.
  - Direct source-code verification confirms `environment/transforms/fem.py` (`compute_jacobian`, `compute_laplacian`, `scatter`) and `environment/main.py` (`rho = 1060`, `mu = 0.004`, `compute_wss`, `project_onto_plane`, `compute_continuity_residual`, `compute_momentum_residual`) are faithful CPU NumPy ports of `upstream-repo/transforms/fem.py` and `upstream-repo/main.py` (lines 463–488), embedded directly on the critical execution path (`estimate -> background -> reconstruct -> diagnostics`), with immutable prefix SHA-256 and runtime bytecode checks preventing bypass (`ctrl2_standalone_bypass == 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

Ran recursive case-insensitive pattern audits across `/data/shared/benchmarks/bme-bench/tasks/bme-291-medicalimage-physics-informed-grap/`:
- **Paper/Repo/Institution Identifiers**: Zero matches for paper title, author surnames, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, universities, or upstream model names (`pointnet`, `segnn`, `a100`, `hdf5`, `http://`, `https://`).
- **Infrastructure/User/Mirror Identifiers**: Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: Verified `author_name = "BME-Bench"`, `category = "T06_CPS"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and zero `[verifier.environment]` section. No task-root `README.md` exists.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic BME Physics & Computation**: Genuine 3D peak-systolic carotid hemodynamic velocity reconstruction from dual-VENC phase-contrast MRI observations with 2nd-order stationary-tissue background phase drift, wrapped low-VENC Channel 0, sparse noisy Channel 1, near-wall signal attenuation, gross vector outliers, and contiguous 3D dropout gaps, evaluated with mesh-free 13-NN graph differential operators (`J_i`, `L_i`, continuity residual `C_i`, steady Navier–Stokes momentum residual `M_i`, and projected tangential wall shear traction `T_i`). Not a JSONL stdin/stdout puzzle and not a black-box `model.fit()` wrapper.
- **Dockerfile & Offline Determinism**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1` and `CUDA_VISIBLE_DEVICES=""`, and installs no runtime network dependencies.
  - Runs 100% offline, single-threaded BLAS/OpenMP/Torch, and bit-deterministically (`determinism_order_independence: max_diff = 0.000e+00`).
  - Peak RSS measured at `103.8 MiB` (`<< 3072 MiB` 3 GiB limit).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)

- **No Algorithm Leakage / Non-Triviality**: `instruction.md` and `environment/CONTRACT.md` specify data schemas, coordinate transforms, acquisition physics, diagnostic definitions, physical invariants, and SLA tables without leaking closed-form solver designs (e.g., pullback flux coordinates, banded Cholesky continuity coupling, or IRLS schedules).
- **100% Fairness & Headroom**: Every requirement, unit (m, m², m/s, m³/s, kg/m³, Pa·s), coordinate convention (`v @ axes`), diagnostic tolerance (`1e-8 + 1e-9 * |ref|`), physical constraint (`max ||u|| <= 2.5`, `max ||u_wall|| <= 1e-9`, `|Q_k/Q - 1| <= 1e-5`), and 65-cell SLA table is explicitly stated in `CONTRACT.md`. Verified minimum oracle headroom across all 65 continuous metrics is **24.54%** (`R08_Field`: `0.028005` vs `0.037112`), well above the `>= 15%` threshold; runtime margin is **9.44×** (`63.55s` vs `600s` verifier timeout).
- **Clean Oracle Solution**: `solution/solve.sh` only strips after `# --- implementation ---`, appends `background.py` and `reconstruct.py`, and executes `python3 -B smoke.py`; zero `/tests/` access or cheating.
- **Wrong-Control & Strong-Baseline Discrimination**: Role B's `B-REPORT.md` and inspected `b-controls/` verify 5 wrong controls score `0.0`, including `ctrl1_nop` (`0.0`), `ctrl2_standalone_bypass` (`0.0`), `ctrl3_naive_decoupled` (`0.0`), and two genuinely competent, bug-free 3D baselines (`ctrl4_strong_competent_baseline` and `ctrl4b_strong_slope_decoupled` — robust quadratic Tukey-IRLS background, 3D decoupled Chebyshev-polynomial reconstruction, iterative dual-VENC unwrapping, Tukey-IRLS outlier rejection, exact no-slip wall and per-section flux projection, plus geometric `slope * u_z` prior in `ctrl4b`) that both score **`0.0`** by failing 26/65 SLAs across all 12 regimes + Pooled (12/12 + Pooled on Continuity, 11/12 + Pooled on Field, and `R12_Momentum`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS — No Redundant Re-Run)

Directly inspected Role B's native Harbor 0.28.0 trial outputs under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

| Run | Trial Directory | `reward.txt` | `exception_info` | Checks (`pass/total`) | Elapsed | Peak RSS |
|---|---|---:|---|---:|---:|---:|
| **Oracle** | `bme-291-medicalimage-physics-informed-grap-oracle/bme-291-medicalimage-physics-inf__P7mwYmh` | **`1.0`** | `null` | `81 / 81` (all 12 regimes × 32 = 384 cases + Pooled + integrity/anti-bypass/physical/resources) | `63.547 s` | `103.8 MiB` |
| **Nop** | `bme-291-medicalimage-physics-informed-grap-nop/bme-291-medicalimage-physics-inf__9TVPGiE` | **`0.0`** | `null` | `13 / 26` (`13` failed; `NotImplementedError` on `R01[0]`) | `0.018 s` | `67.89 MiB` |

---

## 6. Ground-Truth Verifier Spot-Check Against `CONTRACT.md` (PASS)

1. **Workspace SHA-256 & Prefix Integrity (`tests/test.sh`)**: Independently recomputed SHA-256 digests of `smoke.py`, `CONTRACT.md`, `transforms/__init__.py`, and exact pre-marker byte prefixes of `main.py` (`1744` bytes) and `transforms/fem.py` (`1266` bytes); all 5 hashes and byte offsets match `tests/test.sh` identically.
2. **Post-Noise Dual-VENC Wrapping & 3D Incompressible Flow Construction (`tests/run_verifier.py`)**: Verified `y0` adds Gaussian noise and gross vector outliers *before* `wrap_venc(y0, venc)` mapping `[−venc, venc)` with `+venc -> -venc` exactly as specified in `CONTRACT.md`. Verified the analytical pullback construction (`uz = (F0 - div_W) / R²`, `q = (∂_z W + curl ψ) / R`, `u_local = [slope * uz + q, uz]`) satisfies exact analytical 3D divergence-free incompressibility (`∇ · u = 0`), exact no-slip wall (`u_wall = 0`), and exact per-section discrete flux `Q` (`RAD_ALPHA` quadrature cancellation).
3. **Independent Diagnostics, Metrics & 65 SLA Limits (`tests/run_verifier.py`)**: Verified `ref_jacobian`, `ref_laplacian`, `ref_diagnostics`, `diag_close` (`1e-8 + 1e-9 * |ref|`), `check_physical`, and all 5 dimensionless per-case metric formulas (`Field`, `Secondary` with `1/U_i²` inside the mean, `Wall`, `Continuity`, `Momentum`) plus all 13 rows × 5 columns in `CONTRACT_LIMITS` match `CONTRACT.md` without a single discrepancy.

---

## Final Decision

All mandatory hard-reject gates pass with **0 defects** and strong engineering rigor. Approved as **`ready_for_luna`** with score **96 / 100**.
