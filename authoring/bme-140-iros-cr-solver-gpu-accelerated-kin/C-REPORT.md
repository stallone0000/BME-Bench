# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-140-iros-cr-solver-gpu-accelerated-kin`

**Verdict: `ready_for_luna` — Score: `96 / 100` — Defects: `0`**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Upstream Repo Verification

- **Seed & Publication Year**: `seed_spec.json` records `pub_year = 2026` (valid in `{2025, 2026}`), venue `IROS`, subdomain `T09_BRB`, stack `physics-robotics`, upstream repo `https://github.com/noietch/cr-solver`, exact commit `1fca0a5a0402afa187d53be678a2cd9349cb72f0`.
- **Full-Text Paper Grounding**:
  - `authoring/bme-140-iros-cr-solver-gpu-accelerated-kin/paper.txt` exists (`44,976` bytes, `>= 14,000` chars) with full text of `arXiv:2607.11340v2` (*CR-Solver: GPU-Accelerated Kinematics Solver for Tendon-driven Continuum Robots*).
  - `authoring/bme-140-iros-cr-solver-gpu-accelerated-kin/paper.pdf` exists and is a valid 8-page PDF (`PDF document, version 1.4, 8 page(s)`, magic `%PDF-1.4`).
- **Upstream Repo & Source Integration**:
  - `authoring/bme-140-iros-cr-solver-gpu-accelerated-kin/upstream-repo/` exists at exact `git rev-parse HEAD == 1fca0a5a0402afa187d53be678a2cd9349cb72f0`.
  - `PROVENANCE.md` maps concrete paper sections and equations (III-A (1)–(3), III-B (4)–(5), IV-A (6)–(16), IV-B Fig. 3 / (17) / Algorithms 1–2, V-B–D, VI) to 11 verified upstream files (`cr_solver/robots/cc_robot.py`, `cr_solver/robots/tdcr_robot.py`, `cr_solver/costs/cc_costs.py`, `cr_solver/costs/tdcr_costs.py`, `cr_solver/geom/collision_cc_robot.py`, `cr_solver/solver/traj_optimizer.py`, `cr_solver/solver/ik_solver.py`, `cr_solver/solver/motion_planner/prm.py`, `benchmark/...`, `configs/robots/cc_con_tdcr.json`).
  - Substantive source code from `cr_solver/robots/cc_robot.py` (`CCRobot.build_transform`, `CCRobot.forward_kinematics`), `cr_solver/robots/tdcr_robot.py` (`TDCRRobot.calculate_tendon_length_single_section`, `calculate_tendon_lengths`), and `cr_solver/solver/traj_optimizer.py` (`TrajOptimizer.optimize_tip_traj_follow`) is directly ported to batched NumPy on the critical execution path in `environment/arm/`.
  - `tests/grade.py` enforces byte-exact SHA-256 integrity on `arm/cc_robot.py` and `arm/__init__.py` and stages only regular `.py` files under `/workspace/arm/`, causing `standalone-bypass` to fail `0.0` (`0/19`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**:
  - Case-insensitive grep across all agent-visible files for paper title, author names (`Heqing`, `Yang Yi`, `Linqing`, `Linjiang`, `Si Liu`), venue (`IROS`), arXiv/bioRxiv IDs (`2607.11340`), DOIs, `cr-solver`/`cr_solver`, `noietch`, GitHub/GitLab URLs, and `GPU-accelerated` returned **0 matches**.
  - `environment/LICENSE` retains the standard Apache 2.0 text and original `Copyright 2026 CoLab` notice as required by Apache 2.0 §4(c).
- **Full Task Tree (`tasks/bme-140-iros-cr-solver-gpu-accelerated-kin/**`)**:
  - Grep for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches**.
  - `task.toml` has `author_name = "BME-Bench"`, no `[verifier.environment]`, and clean resource bounds (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
  - No task-root `README.md`, stray archives, symlinks, or control artifacts exist in the task tree.

---

## 3. Real-BME-Systems Authenticity & Infrastructure Gate

- **Authentic Biomedical Robotics Computation**: Genuine 4-section piecewise constant-curvature tendon-driven continuum robot kinematics (`CCRobot`, `TDCRRobot`) and constrained 6-DOF offline trajectory optimization (`TrajOptimizer`) under 3-scenario drive calibration (`lag`, `gain`, `bias`), routed prefix cable kinematics (velocity, acceleration, jerk), and simultaneous piecewise-linear continuous swept-sphere obstacle and self-collision avoidance.
- **Container & Execution Discipline**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), and runs 100% offline deterministically.
  - CPU-only (`gpus = 0`), worker bounded by `RLIMIT_AS = 2500 MiB` (`<= 3 GiB`) and `510 s` timeout (oracle finishes in `8.37 s` worker / `10.51 s` total verifier, `57.1×` inside the `600 s` Harbor timeout).
  - `solution/solve.sh`, `solution/traj_optimizer.py`, and `solution/tracking.py` implement a clean, self-contained multi-start Gauss–Newton/damped-LM continuation solver with local passage geometry estimation; they never read `/tests/` or tamper with fixed files.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **Non-Triviality & Anti-Recipe**: Non-convex constrained multi-scenario trajectory optimization through moving airtight annular apertures, deep retroflexed self-proximity hooks, extreme lag boundaries, cross-axis gain shear, and between-knot crossing sweeps. `CONTRACT.md` specifies exact frames, physics, tolerances, and thresholds without leaking any planning recipe.
- **Fairness & Oracle Headroom**:
  - Every tested requirement, unit convention, hard invariant, order-p scoring formula, and inclusive float64 threshold in `tests/grade.py` and `tests/physics.py` is explicitly specified in `instruction.md` and `environment/CONTRACT.md`.
  - Independent check of all 18 continuous SLAs from Harbor oracle `verifier/results.json` confirms minimum oracle headroom is **15.72%** (`realized`: `1.5002 <= 1.78`), with `command` `17.35%`, `selfgap` `19.62%`, `obstacle` `21.99%`, `speed` `23.43%`, and pooled SLAs `36.51%–60.35%` — all `>= 15%`. Zero host-load microbenchmarks.
- **Wrong-Control Discrimination (verified directly on disk in `b-controls/r1-controls/`)**:
  - `nop`: `0/19`, `0.0`
  - `standalone-bypass`: `0/19`, `0.0`
  - `decoupled-static`: `0/19`, `0.0`
  - `decoupled-knotonly`: `7/19`, `0.0` (fails 5 families + pooled)
  - `decoupled-nominal`: `10/19`, `0.0` (fails 4 families + pooled)
  - `round0-winner` (Round 0 winning Gauss–Newton solver): `12/19`, `0.0` (fails `straight_departure`, `lag_boundary`, `moving_aperture`, `self_proximity`, `pooled`)
  - `strong-competent-baseline` (bug-free full-horizon damped LM from linear ramp with exact multi-scenario Jacobians, swept obstacle & self-clearance in `lmcore.py`): `10/19`, `0.0` (fails `straight_departure`, `lag_boundary`, `moving_aperture`, `self_proximity`, `pooled`)
  - `tamper-probe`: `0/19`, `0.0` (rejected by SHA-256 integrity gate before worker launch)

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

| Run | Trial Path | `reward.txt` | `exception_info` | `reward_valid` | `counts` | `worker.elapsed_sec` | `task_checksum` |
|---|---|---:|---|---|---|---:|---|
| `oracle` | `synth/b-verify-jobs/bme-140-iros-cr-solver-gpu-accelerated-kin-oracle/bme-140-iros-cr-solver-gpu-accel__SSa5q2w` | **1.0** | `null` | `true` | `19/19` pass, `0` fail | `8.368 s` | `5f05e8c87f...985b` |
| `nop` | `synth/b-verify-jobs/bme-140-iros-cr-solver-gpu-accelerated-kin-nop/bme-140-iros-cr-solver-gpu-accel__E6RmQYz` | **0.0** | `null` | `true` | `0/19` pass, `19` fail | `0.120 s` | `5f05e8c87f...985b` |

- `sha256sum -c b-controls/frozen.round1.sha256` passed `OK` for all 5 hidden verifier files (`tests/test.sh`, `tests/grade.py`, `tests/worker.py`, `tests/physics.py`, `tests/fixtures.py`).
- `oracle-rep1` (`9.58 s`) and `oracle-rep2` (`9.59 s`) confirm deterministic `19/19` (`1.0`) replay.

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

Executed directly inside `bmebench-base-physics-robotics:arm64` (`--network=none`) against `environment/arm/` and `tests/{physics,fixtures}.py`:

1. **Kinematics & Tendon Routing Parity (including straight `theta = 0` and near-zero `1e-10` bends)**:
   - `CCRobot.forward_kinematics(q)` vs independent Lie-algebra `tests/physics.py:poses(q)`: max abs diff `4.26e-14` (`<< 1e-8` interface tolerance), shape `(3, N, 37, 4, 4)`.
   - `TDCRRobot.calculate_tendon_lengths(u)` vs independent `tests/physics.py:lengths(u)`: max abs diff `1.42e-14` (`<< 1e-8`), shape `(N, 4, 3)`.
2. **Drive Response Boundary at `k = 0`, Swept Distance, and Principal Rotation Angle**:
   - `t = 0` response uses `U[0]` as predecessor (`gain[:, 0] @ U[0] + bias[:, 0]`): max abs diff `2.78e-17`.
   - `tests/physics.py:swept` verified exact (`< 1e-15`) on mid-interval crossing (`0.0`), coincident relative endpoints (`2.0`), and endpoint-minimized (`sqrt(2)`) cases.
   - `tests/physics.py:rot_angle` verified exact at `0.0°`, `90.0°`, and `180.0°`.
3. **Hidden Fixture Contract Compliance & Pooled Formula**:
   - All 18 generated hidden fixtures satisfy `N = 33`, `6 <= M <= 10`, `radii > 0`, `lag in [0, 0.5]`, and have verified feasible witnesses passing every contract ceiling and floor.
   - Because all 18 scans share identical `N = 33`, `np.mean(arr_p, axis=0) ** (1 / ORDERS)` in `tests/grade.py` is mathematically exact for the contract's pooled order-p mean over all scalar entries across all scans.

---

## Final Score & Decision

- **Score**: **96 / 100**
- **Decision**: **`ready_for_luna`** (zero real defects; immediately approved for preflight & evaluation).
