# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-216-naturecommun-adaptive-riemannian-o`

- **Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100**
- **Real Defects**: **0**
- **Task Theme / Stack**: `T03_MIC` / `imaging-gpu` (`bmebench-base-imaging-gpu:arm64`, single NVIDIA GPU)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)
- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2026`, *Adaptive Riemannian optimization for multi-scale diffeomorphic matching*, Nature Communications (`DOI: 10.1038/s41467-026-72508-3`).
- **Full-Text Paper Artifacts on Disk**:
  - `authoring/bme-216-naturecommun-adaptive-riemannian-o/paper.txt`: **157,105 bytes** (`>= 14,000` chars).
  - `authoring/bme-216-naturecommun-adaptive-riemannian-o/paper.pdf`: valid **PDF 1.7**, **55 pages**, **12,831,267 bytes** (`pdfinfo` verified).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation/algorithm mapping from paper (§4.1 (1), Algorithm 1 lines 10–24, §4.1.1 (2), §4.3.1 (3–5), §4.4 (7–8), §4.4.1–4.4.2, §4.5, §§2.3–2.4, Appendices B.2–B.3 & E) to upstream repository files (`fireants/losses/lite_lncc_backend.py`, `registration/greedy.py`, `interpolator/grid_sample.py`, `registration/optimizers/adam.py`, `registration/deformation/compositive.py`, `utils/warputils.py`, `utils/imageutils.py`).
- **Upstream Repo & Critical-Path Source Integration**:
  - `upstream-repo/` verified on disk with exact `HEAD == 9bd0b322f23a7aa8007f01530003367fcacaef38`.
  - `environment/registration.py` directly integrates upstream `fireants/losses/lite_lncc_backend.py` (`_ScaleGrad`, `LiteLNCCLoss`, multi-scale hooks `set_scales` / `set_iterations` / `set_current_scale_and_iterations` / `get_image_padding`, and `forward()` routing + gradient scaling) under preserved Apache-2.0 (`environment/LICENSE`), backed by native PyTorch GPU `sensor.fused_lncc_loss` on `cuda:0`.
  - Critical-path enforcement verified: `F01_integrity_and_contract` checks exact SHA-256 of `sensor.py` (`e7299f16...`) and the 3,521-byte fixed prefix of `registration.py` (`c71bce64...`), plus numerical forward/autograd agreement against an independent reference; `ctrl2_standalone_bypass` fails `F01` with `reward = 0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- **Full Task Directory Scan** (`tasks/bme-216-naturecommun-adaptive-riemannian-o/`): **0 matches** across all agent-visible and task files (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for:
  - Paper title, authors (`Rohit`, `Jena`, `Pratik`, `Chaudhari`, `James C. Gee`), venue (`Nature Communications`), DOI (`10.1038`, `s41467`), arXiv/bioRxiv IDs (`2404.01249`), repo identifiers (`fireants`, `rohitrango`), or GitHub/GitLab URLs.
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **License & Metadata Hygiene**:
  - `environment/LICENSE` is clean Apache-2.0 boilerplate with generic `[yyyy] [name of copyright owner]` placeholder (zero author leak).
  - `task.toml` has `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T03_MIC"`, `timeout_sec = 600.0`, `gpus = 1`, `memory_mb = 4096`, and no `[verifier.environment]`.
  - Zero symlinks or leftover files inside `tasks/bme-216-naturecommun-adaptive-riemannian-o/`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Authentic GPU Biomedical Imaging Computation**: Executes genuine 3D two-channel fluorescence expansion-microscopy multi-scale diffeomorphic registration directly on `cuda:0` through `LiteLNCCLoss` + `sensor.py` (`F.grid_sample`, `F.avg_pool3d`, separable Gaussian pyramids, autograd differentials) over 48 hidden 3D volume pairs (`4,224` iterative forward updates + `48` inverse solves, `3,483.35 ms` verified CUDA kernel time). Not an offline JSONL puzzle and not a generic `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-imaging-gpu:arm64`, keeps default `root` user, pins CPU threads (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline.
  - `environment/docker-compose.yaml` matches the standard single-GPU NVIDIA reservation template.
  - Measured Oracle resource footprint is well under limits: `269.62 MiB` peak CUDA allocated (`<= 2048 MiB`), `1,842.29 MiB` peak RSS (`<= 3072 MiB`), `38.86 s` verifier elapsed (`<= 480 s` suite / `600 s` Harbor budget).
  - Determinism verified bitwise (`max_du = 0.0`, `max_dv = 0.0` on reversed-order fresh-engine replay).

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)
- **Anti-Shortcut & Recipe Secrecy**: Dense 3D inverse problem with hidden continuous RK4-integrated diffeomorphism ground truth; not self-fuzzable or self-certifiable. `environment/CONTRACT.md` specifies geometry, coordinate axes, observation operator, schedule, hard invariants, exact float64 metrics, and acceptance limits without leaking optimizer, smoothing kernel, or inversion recipes.
- **Solution Integrity**: `solution/solve.sh` cleanly appends `solution/extension` after `# Editable extension` in `registration.py`. `solution/extension` (58 lines) implements pure PyTorch GPU Dirichlet-filtered adaptive compositional updates + fixed-point inverse with residual refinement; zero cheating and zero `/tests/` access.
- **Direct Code-vs-Contract Spot-Check (`tests/verify_bme216.py` vs `environment/CONTRACT.md`)**:
  1. *Discrete 8-Corner Local Volume Ratio (`cell_volume_ratios_minmax`, lines 318–344)*: Computes all 8 corner edge triples `(ex, ey, ez)` in index coordinates `(x, y, z)` for every elementary cell `(D-1)×(H-1)×(W-1)` and evaluates `dx · (dy × dz)` in `[0.05, 6.0]` for both `u` and `v`. Exact algebraic match to `CONTRACT.md` (scaling each edge column `i` by `S/s_i` preserves the determinant identically).
  2. *Physical Jacobian `J(w)`, Green-Lagrange Strain `E(w)`, and Metrics `A`–`E` (lines 369–441)*: Computes centered interior / one-sided boundary finite differences in float64 BEFORE cropping `floor(n/8)` at both ends of each axis; exact linear interpolation at `0.95*(N-1)` for `B`; `ln(max(det J, 1e-10))` for `C`; Frobenius norm of `(J^T J - I)/2` difference for `D`; two-way clamped float64 trilinear round-trip RMS across all native centers for `E`; pooled and per-regime limits match `CONTRACT.md` verbatim.
  3. *Edge Stability Check (`F02_edge_stability_and_readonly`, lines 971–988)*: Verified across Oracle (`max_u = 0.0014`) and all 7 controls (`max_u in [0.0000, 0.0336]`), all safely below `0.15` voxels — strictly tests `0/0` stability and read-only tensor preservation without false failures.
- **Headroom & Baseline Discrimination**:
  - **Oracle Headroom**: Pooled headroom is `+41.4%` (`A`), `+41.2%` (`B`), `+49.7%` (`C`), `+54.3%` (`D`), `+60.8%` (`E`); minimum per-regime headroom is `+25.4%` (`R12` `B`), comfortably exceeding `>= 15%` with zero flaky timing microbenchmarks.
  - **Wrong Controls (7/7 fail `0.0` in `authoring/.../b-controls/ctrl_runs/`)**: Confirmed directly from control logs:
    - `ctrl1_nop`: `0.0` (`20/33`, 13 failed families)
    - `ctrl2_standalone_bypass`: `0.0` (`19/33`, 14 failed families including `F01`)
    - `ctrl3_decoupled_naive`: `0.0` (`20/33`, 13 failed families)
    - `ctrl4_strong_euclidean_adam`: `0.0` (`20/33`, 13 failed families)
    - `ctrl5_strong_compositional_gd`: `0.0` (`28/33`, 5 failed families: `R04, R05, R06, R12, F05`)
    - `ctrl7_strong_comp_momentum_gd`: `0.0` (`24/33`, 9 failed families: `R04..R09, R11, R12, F05`)
    - `ctrl6_strong_voxel_comp_adam_no_spacing`: `0.0` (`32/33`, fails `R03`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS — No Re-Run Required)
Both Harbor 0.28.0 jobs exist under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`, share identical `task_checksum = c76e0e2557aca4ba7234fd0b9bdd959ec55b42cd60334373e5f2fc2dcee6174c`, and ran after the latest task file modification (`verify_bme216.py` mtime `18:14:48 +08:00` vs Harbor `oracle` start `10:14:56Z = 18:14:56 +08:00`):
- **Oracle** (`bme-216-naturecommun-adaptive-ri__isMvKpC`): `verifier/reward.txt = 1.0`, `exception_info = null`, `reward_valid = true`, `verifier/results.json = 33/33 passed` across all 17 families, `elapsed_sec = 38.86 s`.
- **Nop** (`bme-216-naturecommun-adaptive-ri__UUEkoVs`): `verifier/reward.txt = 0.0`, `exception_info = null`, `reward_valid = true`, `verifier/results.json = 20/33 passed` (`13` failed: `R01..R12` regime SLA + `F05_pooled_sla`).
