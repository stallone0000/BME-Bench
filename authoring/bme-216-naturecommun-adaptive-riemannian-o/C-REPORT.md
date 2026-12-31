# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-216-naturecommun-adaptive-riemannian-o` (Round 2)

- **Task ID**: `bme-216-naturecommun-adaptive-riemannian-o`
- **Theme / Stack**: `T03_MIC` / `imaging-gpu` (`bmebench-base-imaging-gpu:arm64`)
- **Audit Round**: Round 2
- **Final Verdict**: **`ready_for_luna`** (**Score: 96 / 100**, **0 defects**)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification — PASS

| Check | Evidence | Status |
|---|---|---|
| Publication year in `{2025, 2026}` | `seed_spec.json`: `pub_year = 2026` (*Nature Communications*, DOI `10.1038/s41467-026-72508-3`; full-text arXiv v5 March 2026). | PASS |
| `paper.txt` exists & `>= 14,000` chars | Linked to prefetched full text: **157,105 bytes** (verified full paper text starting with title/authors/abstract). | PASS |
| `paper.pdf` exists & valid PDF | Linked to prefetched file: `PDF document, version 1.7, 15 page(s)`. | PASS |
| `PROVENANCE.md` section/equation → repo mapping | Maps §4.1 (1) & Alg. 1, §4.1.1 (2), §4.4 (7–8), §4.4.1, §4.5, §4.4.2, §4.3.1 (3–5), Appendix E (12–16), and §§2.3–2.4 to concrete `fireants/` files (`registration/greedy.py`, `interpolator/grid_sample.py`, `losses/cc.py`, `losses/lite_lncc_backend.py`, `registration/optimizers/adam.py`, `registration/deformation/compositive.py`, `utils/imageutils.py`, `utils/warputils.py`, `registration/deformation/svf.py`, `scripts/evaluate_metrics.py`), with explicit Round 1 & Round 2 benchmark extension notes. | PASS |
| `upstream-repo/` exists at exact `head_sha` | `git rev-parse HEAD` = `9bd0b322f23a7aa8007f01530003367fcacaef38`, matching `seed_spec.json` and `PROVENANCE.md` verbatim. | PASS |
| Substantive source-code integration on critical path | `environment/registration.py` directly vendors and adapts `fireants/losses/lite_lncc_backend.py` (`LiteLNCCLoss`, `_ScaleGrad`, `_SUPPORTED_KERNEL_SIZES`, multi-scale hooks `set_scales`/`set_iterations`/`set_current_scale_and_iterations`, `get_image_padding`, gradient routing & `pred.numel() / kernel_size**3` backward scaling), preserving Apache-2.0 `environment/LICENSE` and replacing the optional external CUDA extension with a native PyTorch GPU kernel in `environment/sensor.py`. Anti-bypass control (`ctrl2_bypass`) fails immediately (`reward = 0.0`). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS

- **Exhaustive grep across entire `tasks/bme-216-naturecommun-adaptive-riemannian-o/`**:
  - Checked all agent-visible files (`instruction.md`, `environment/**`, `task.toml`) as well as `solution/**` and `tests/**` for paper title/phrases, authors, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, repo names (`fireants`, `rohitrango`), task IDs (`bme-216`, `bme26`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Result**: `CLEAN_ZERO_MATCHES` (0 leaks).
- **Public handoff digest integrity**: All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 hashes byte-for-byte.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T03_MIC"`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 1`, and **no `[verifier.environment]`**.

---

## 3. Real-BME-Systems Authenticity Gate — PASS

- **Authentic Biomedical Engineering Computation**: Genuine 3D two-color fluorescence/expansion microscopy GPU volumetric diffeomorphic registration coupled with depth-dependent lateral affine scanner calibration (`R(c, q, b)`), gel-matrix relative slip decoupling (`h(p)`), physical Green-Lagrange strain tensor fidelity (`E(w) = (J^T J - I)/2`), discrete 8-corner Jacobian diffeomorphism enforcement (`det(J) in [0.05, 6.0]`), two-way curvature-normalized cycle consistency, and bead-link contamination posterior calibration (Brier score). Executed on CUDA with PyTorch 3D `grid_sample`, Gaussian pyramids, and multi-scale 3D LNCC differentials via the upstream `LiteLNCCLoss`. Neither a JSONL stdin/stdout puzzle nor a black-box `model.fit()` wrapper.
- **Container & GPU Compliance**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user intact, and pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
  - `environment/docker-compose.yaml` reserves 1 NVIDIA GPU and preserves default root user.
  - 100% offline deterministic execution (verified by reverse-order fresh-instance replay within `<= 1e-5` max abs diff).
  - Resource footprint well within bounds: Oracle peak RSS = `1.81 GiB` (`<= 3.0 GiB`), peak PyTorch CUDA = `0.19 GiB` (`<= 2.0 GiB`), wall time = `71.03 s` (`<= 480 s` suite cap, `600 s` Harbor timeout = 8.45x headroom).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate — PASS

- **Anti-Shortcut & Anti-Leak**:
  - Images, true tissue deformation `t`, matrix slip `h`, true scanner table `b`, and genuine-link binary labels remain private to the host service; candidates interact only through the strict 3-level progressive acquisition schedule (`s in {4, 2, 1}`, prefixes `8D, 12D, 16D`). Not a self-fuzzable or self-certifiable convex KKT problem.
  - `environment/CONTRACT.md` specifies interface, geometry, physics, hard checks, exact float64 metric definitions, and all 42 inclusive ceilings with **zero** leaked closed-form algorithm recipes.
  - `solution/solve.sh` + `solution/extension` preserve the exact `registration.py` prefix up to `    # Editable extension`, never touch `/tests/`, and implement genuine GPU IRLS affine calibration, Dirichlet-sine bead anchoring, material-coordinate slip projection, adaptive compositional LNCC updates, density-weighted symmetric pullback inverse refinement, and residual-based contamination posterior modeling.
- **Wrong-Control Discrimination (verified directly in `b-controls/r2/`)**:
  - `ctrl1_nop`: `reward = 0.0` (`79 / 114`, fails `35 / 42` SLAs).
  - `ctrl2_bypass` (standalone bypass): `reward = 0.0` (`5 / 10`, blocked immediately by integrity & anti-bypass suite).
  - `ctrl3_decoupled_naive`: `reward = 0.0` (`9 / 72`, fails identical-frame and all `60 / 60` discrete Jacobian checks).
  - `ctrl4_strong_competent` (genuinely competent classical baseline — passes all 60 hard checks, identical-frame, reverse-order replay, resources, AND passes metrics `C` and `F` across all 7 scopes): `reward = 0.0` (`86 / 114`, fails `28 / 42` SLAs across all 7 scopes on `A, B, D, E`).
  - `ctrl5_r1_winner` (Round 1 `gpt-6.2-sol medium` winning strategy): `reward = 0.0` (`72 / 114`, passes all hard/integrity/replay/resource checks, fails `42 / 42` SLAs across all 7 scopes and all 6 metrics).
- **Oracle Headroom**: Verified directly from Harbor `oracle` `verifier/results.json`: all **42 / 42** regime & pooled SLAs pass with headroom ranging from **+15.25%** (`Mild attenuation / C`: `0.089064 <= 0.105093`) to **+36.7%** (`Strong attenuation / C`), exceeding the `>= 15%` fairness requirement with zero flaky host-load microbenchmarks.

---

## 5. Ground-Truth Spot-Check (`tests/hidden_grader.py` vs `environment/CONTRACT.md`) — PASS

Spot-checked all tricky hidden assertions directly against `CONTRACT.md`:
1. **All 42 Regime & Pooled Ceilings**: Programmatically parsed the 7×6 Markdown table in `CONTRACT.md` and compared against `CEILINGS` in `tests/hidden_grader.py` — **100% exact match** across all 42 entries and all 7 regime-to-block mappings (`REGIME_BLOCKS`).
2. **Physical Green-Lagrange Strain (`Metric D`) & Cropping Order**: Verified `compute_green_lagrange_strain_f64` computes centered interior differences `(w[p+e_i] - w[p-e_i]) / (2 * s_i)` and one-sided outer-face differences BEFORE applying the `floor(n/8)` per-end crop (`sl`), computes `E(w) = 0.5 * (J^T J - I)` in `float64`, and averages the full 9-entry Frobenius norm `||E(u) - E(t)||_F` — exact match to `CONTRACT.md`.
3. **8-Corner Elementary-Cell Discrete Jacobian Determinant**: Verified `check_discrete_jacobian_f64` constructs mapped index endpoints `phi = p + w` in `float64`, takes high-minus-low incident edges `(cx, cy, cz)` at all 8 corners `(dz, dy, dx) in {0, 1}^3` of every elementary cell, computes `det([cx, cy, cz]) = cx . (cy x cz)`, and enforces `[0.05, 6.0]` on both final maps `u` and `v` — exact match to `CONTRACT.md`.
4. **Curvature-Normalized Two-Way Cycle Consistency (`Metric E`) & Scanner Lookup (`Metric B`, `Metric F`)**: Verified `apply_scanner_R_f64` clamps `z` only for table lookup while leaving `x, y` unbounded, `Metric B` computes linear interpolation at rank `0.95 * (M - 1)` over both channels and cropped centers combined, `Metric E` evaluates both `(u, v)` and `(v, u)` over all native centers via clamped `float64` trilinear interpolation normalized by `max(1e-8, K)` where `K = sqrt(sum_i mean ||S(t[p+e_i] - 2t[p] + t[p-e_i])||_2^2)`, and `Metric F` averages the `6D` slice RMS values equally across all 3 levels, 2 channels, and `D` slices — exact match to `CONTRACT.md`.
5. **Prefix & Sensor Digests**: Recomputed `sensor.py` SHA-256 (`56199d6a...`) and `registration.py` prefix SHA-256 through `    # Editable extension` (`c71bce64...`); both match constants in `tests/hidden_grader.py`.

---

## 6. Verified Native Harbor 0.28.0 Receipts — PASS

Inspected Role B's native Harbor 0.28.0 job directories directly (no redundant `harbor run` needed; all task file mtimes strictly precede the Harbor runs):

- **Oracle** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-216-naturecommun-adaptive-riemannian-o-oracle/bme-216-naturecommun-adaptive-ri__7bWsS7V`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `n_errors: 0`
  - `verifier/results.json`: `status: "pass"`, **`114 / 114`** passed across all 10 families (`integrity_and_anti_bypass: 6`, `identical_frame_boundary: 1`, `block_expansion: 12`, `block_chromatic: 12`, `block_axial: 12`, `block_blur: 12`, `block_combined: 12`, `reverse_order_determinism: 2`, `regime_and_pooled_slas: 42`, `resource_and_runtime_budget: 3`), `wall_sec = 71.025 s`, `aggregate_cuda_ms = 16071.986 ms`, `peak_rss_gib = 1.8105`, `peak_cuda_gib = 0.1869`.
- **Nop** (`/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-216-naturecommun-adaptive-riemannian-o-nop/bme-216-naturecommun-adaptive-ri__Uumx4qS`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`, `n_errors: 0`
  - `verifier/results.json`: `status: "fail"`, **`79 / 114`** passed (`35 / 42` regime/pooled SLAs failed).

---

## Summary & Decision

All hard gates pass with zero defects: 2026 full-text paper & exact upstream `fireants` commit grounding, complete Day-1 anonymity, authentic GPU 3D microscopy registration & calibration physics, exact contract-to-verifier alignment, `>= 15.25%` oracle headroom across all 42 SLAs, proven failure of both a strong classical baseline and the Round 1 `gpt-6.2-sol medium` winner, and clean native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts.

**Decision**: Approve **`ready_for_luna`** (Score: **96 / 100**).
