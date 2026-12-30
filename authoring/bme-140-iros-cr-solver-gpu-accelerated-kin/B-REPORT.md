# Independent Blind Verification Report — Round 1 (`bme-140-iros-cr-solver-gpu-accelerated-kin`)

**Verdict: `ready_for_c`.** The independently designed and frozen hidden verifier passes the native Harbor 0.28.0 `oracle` (`1.0`, `19/19`, `0` exceptions) with `>= 15.72%` headroom on every continuous SLA, fails `nop` (`0.0`, `0/19`, `0` exceptions), and rejects all `8/8` independent wrong controls (`0.0`), including both the archived Round 0 winning Gauss–Newton baseline (`12/19`, failing 4 families + pooled) and an updated Round 1 full-batch damped Levenberg–Marquardt baseline (`10/19`, failing 4 families + pooled).

---

## 1. Pre-Check & Blind Independence Audit

- **Strict Blindness**: Only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected before designing, implementing, and freezing the 5 hidden verifier files (`tests/test.sh`, `tests/grade.py`, `tests/worker.py`, `tests/physics.py`, `tests/fixtures.py`). Frozen SHA-256 digests are recorded in `b-controls/frozen.round1.sha256` and verified unchanged after all runs. `solution/` was never read.
- **Public Manifest & Day-1 Anonymity**: All 10 public file SHA-256 hashes match `PUBLIC-HANDOFF.md`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, or `environment/**` (only standard Apache 2.0 license URLs and organizational notice in `environment/LICENSE`).
- **Environment & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-threaded BLAS environment variables, and matches CPU-only `task.toml` (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`).
- **Real-BME-Systems Authenticity**: Authentic 4-section constant-curvature tendon-driven continuum robot kinematics (`CCRobot`, `TDCRRobot`) and constrained 6-DOF offline trajectory optimization (`TrajOptimizer`) with multi-scenario drive calibration (`lag`, `gain`, `bias`), routed cable length kinematics, continuous swept obstacle/self-collision clearance, and L4/L2 multi-objective budgets. No ambiguities or undocumented tie-breaks found in `CONTRACT.md`.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-140-iros-cr-solver-gpu-accelerated-kin/tests/`)

- **Harbor 0.28.0 Main-Container Execution**: No `tests/Dockerfile`. `tests/test.sh` creates a temporary workspace with `trap cleanup EXIT`, invokes `python3 -I /tests/grade.py`, and guarantees fail-closed emission of `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **Anti-Bypass & Isolation**:
  - Byte-for-byte SHA-256 verification of fixed files `/workspace/arm/cc_robot.py` and `/workspace/arm/__init__.py`.
  - Stages **only** regular `.py` source files under `/workspace/arm/` into a fresh read-only (`0555`/`0444`) directory; symlinks, binaries, and precomputed output files outside or inside `/workspace/` are ignored.
  - Executes candidate code in an isolated `python3 -I` subprocess (`tests/worker.py`) as unprivileged `nobody` (`uid/gid 65534`) in an empty read-only working directory, single-threaded BLAS, `RLIMIT_AS = 2500 MiB`, and `510 s` total worker timeout across all 18 scans.
  - Passes read-only float64 case dictionaries (`writeable = False`) and independently verifies `TDCRRobot.respond`, `TDCRRobot.calculate_tendon_lengths`, and `TDCRRobot.forward_kinematics` on the submitted plan `U`, the componentwise linear endpoint ramp `U_ramp`, and an all-straight zero-bend command `U_zero` within `1e-8` absolute per component (`1e-9` endpoint match on `U[0]`/`U[-1]`).
  - Independent closed-form Rodrigues Lie-algebra kinematics (`tests/physics.py`), independent tendon projection, exact piecewise-linear simultaneous swept closest-approach distances (with explicit endpoint safeguard), unrounded float64 inclusive comparisons, and binary reward (`1.0` iff all `19/19` mandatory checks pass).

### Hidden Workload Families (`6` Families × `3` Scans = `18` Scans + `1` Pooled Check = `19` Mandatory Cases)

All 18 scans use `N = 33`, `dt = 0.1 s`, `6 <= M <= 10`, fixed deterministic seeds (`204811 + 9173 * i`), and verified feasible witnesses strictly obeying `CONTRACT.md`:

| Family | Scans | Adversarial Physical / Clinical Regime |
|---|---:|---|
| `straight_departure` | 0–2 | Exact straight sections (`theta = 0`, zero bias) at start (and goal on scan 2), deploying via a coordinated opposing S-arch through a 5-sphere moving port far from the linear endpoint ramp. |
| `lag_boundary` | 3–5 | Extreme multi-scenario lag spread hitting both contract bounds (`0.0` in scenario 0, `0.5` in scenario 2) with brisk direction reversals and bilateral bundle-crowding exclusions. |
| `gain_shear` | 6–8 | Strong time-varying cross-axis gain shear (`±0.14`) and asymmetric diagonal scaling/bias across scenarios with distributed moving shaft exclusions (`7–9` spheres). |
| `moving_aperture` | 9–11 | Airtight overlapping 5-sphere moving annular port (`R = 7.8 mm`, adjacent center spacing `14.5 mm < 15.6 mm`) plus ramp-chord blockers; large mid-scan excursion completely off the endpoint ramp. |
| `self_proximity` | 12–14 | Deep retroflexed endoscope hook (`||u|| ~ 1.38–1.49 rad`) gliding near the proximal shaft (`selfgap >= 4.54 mm` vs `3.80 mm` floor) with outer-rim moving exclusions. |
| `crossing_sweep` | 15–17 | Fast alternating between-knot crossing exclusions (`knot_min ~ 5 mm`, `swept_min = 0.96 mm`) combined with brisk proximal/distal tendon dynamics exercising `V`, `A`, `J` and peak speed/accel. |
| `pooled` | 18 | Joint order-4 (`P`, `R`) and order-2 (`V`, `A`, `J`) power means pooled across all scalar entries of all 18 scans. |

---

## 3. Native Harbor 0.28.0 Double Baseline

| Agent | Trial ID | Pass | Fail | Reward | Worker Sec | Verifier Sec | Timeout Ratio (`600s`) | Exceptions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | `bme-140-iros-cr-solver-gpu-accel__SSa5q2w` | 19 | 0 | **1.0** | 8.368 | 10.514 | **57.1×** | 0 |
| `nop` | `bme-140-iros-cr-solver-gpu-accel__E6RmQYz` | 0 | 19 | **0.0** | 0.120 | 2.247 | 267.0× | 0 |

- **Determinism**: Two independent Docker replays of `solution/solve.sh` + `/tests/test.sh` (`9.58 s`, `9.59 s`) produced bit-for-bit identical metrics and pass/fail verdicts matching the native Harbor `oracle` trial (`rep1 == rep2 == harbor: True`).

---

## 4. Oracle vs. Witness vs. Controls Headroom Table

Headroom is `100 × (limit − value) / limit` for ceilings and `100 × (value − limit) / limit` for floors. All 18 continuous SLAs exceed the `>= 15%` fair oracle headroom bar (binding axes sit in the `15.7%–23.4%` sweet spot).

| Metric | Contract Limit | Feasible Witness | Native Harbor `oracle` | Oracle Headroom | `round0-winner` | `strong-competent-baseline` |
|---|---:|---:|---:|---:|---:|---:|
| `command` (max rad) | `<= 1.78` | 1.486 | 1.4711 | **17.35%** | 1.885 (FAIL) | 2.105 (FAIL) |
| `realized` (max rad) | `<= 1.78` | 1.503 | 1.5002 | **15.72%** | 1.809 (FAIL) | 1.996 (FAIL) |
| `speed` (max mm/s) | `<= 3.83` | 2.875 | 2.9325 | **23.43%** | 6.495 (FAIL) | 5.857 (FAIL) |
| `accel` (max mm/s²) | `<= 13.95` | 9.433 | 8.9187 | **36.07%** | 16.681 (FAIL) | 17.800 (FAIL) |
| `position` (max mm) | `<= 1.96` | 1.893 | 1.2556 | **35.94%** | 35.346 (FAIL) | 23.859 (FAIL) |
| `rotation` (max deg) | `<= 1.59` | 1.003 | 0.8800 | **44.66%** | 36.350 (FAIL) | 15.159 (FAIL) |
| `obstacle` (min mm) | `>= 0.54` | 0.921 | 0.6587 | **21.99%** | -6.194 (FAIL) | -6.245 (FAIL) |
| `selfgap` (min mm) | `>= 3.80` | 4.545 | 4.5455 | **19.62%** | 4.352 | 4.352 |
| `scan P` (max L4 mm) | `<= 1.12` | 0.861 | 0.7493 | **33.10%** | 21.139 (FAIL) | 15.551 (FAIL) |
| `scan R` (max L4 deg) | `<= 0.88` | 0.521 | 0.4808 | **45.36%** | 20.735 (FAIL) | 8.728 (FAIL) |
| `scan V` (max L2 mm/s) | `<= 1.42` | 1.071 | 1.0518 | **25.93%** | 1.943 (FAIL) | 1.877 (FAIL) |
| `scan A` (max L2 mm/s²) | `<= 4.84` | 2.913 | 2.8476 | **41.17%** | 9.463 (FAIL) | 8.707 (FAIL) |
| `scan J` (max L2 mm/s³) | `<= 25.3` | 10.607 | 10.3880 | **58.94%** | 95.804 (FAIL) | 85.864 (FAIL) |
| `pooled P` (L4 mm) | `<= 0.795` | 0.559 | 0.5047 | **36.51%** | 12.236 (FAIL) | 8.934 (FAIL) |
| `pooled R` (L4 deg) | `<= 0.670` | 0.428 | 0.3800 | **43.28%** | 10.627 (FAIL) | 5.791 (FAIL) |
| `pooled V` (L2 mm/s) | `<= 1.130` | 0.673 | 0.6418 | **43.20%** | 1.151 (FAIL) | 1.109 |
| `pooled A` (L2 mm/s²) | `<= 2.950` | 1.624 | 1.4814 | **49.78%** | 4.998 (FAIL) | 4.932 (FAIL) |
| `pooled J` (L2 mm/s³) | `<= 12.850` | 5.087 | 5.0950 | **60.35%** | 44.590 (FAIL) | 43.969 (FAIL) |

---

## 5. Wrong-Control Discrimination Matrix (8/8 Failed `0.0`)

All controls were run privately from `authoring/bme-140-iros-cr-solver-gpu-accelerated-kin/b-controls/r1-controls/` inside `--memory=3g --cpus=2 --network=none` containers against the exact frozen `/tests/test.sh`:

| # | Control | Pass | Fail | Reward | Worker Sec | Failed Families | Description |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `nop` | 0 | 19 | **0.0** | 0.15 | all 7 | Untouched starter workspace. |
| 2 | `standalone-bypass` | 0 | 19 | **0.0** | 0.13 | all 7 | Standalone solver + precomputed `.npy` outside `arm/`; ignored by staged verifier. |
| 3 | `decoupled-static` | 0 | 19 | **0.0** | 0.16 | all 7 | Exact `TDCRRobot.respond`, open-loop linear endpoint ramp. |
| 4 | `decoupled-knotonly` | 7 | 12 | **0.0** | 17.38 | `straight_departure`, `lag_boundary`, `moving_aperture`, `self_proximity`, `crossing_sweep`, `pooled` | Full-horizon LM checking knot clearance only (ignores swept between-knot clearance). |
| 5 | `decoupled-nominal` | 10 | 9 | **0.0** | 8.22 | `straight_departure`, `lag_boundary`, `gain_shear`, `moving_aperture`, `pooled` | Full-horizon LM optimizing nominal scenario 1 only (ignores multi-scenario spread). |
| 6 | `round0-winner` | 12 | 7 | **0.0** | 12.49 | `straight_departure`, `lag_boundary`, `moving_aperture`, `self_proximity`, `pooled` | Archived Round 0 winning strong Gauss–Newton solver (`b-controls/round0/strong.py`). Fails 6 scans across 4 families and all 5 pooled axes. |
| 7 | `strong-competent-baseline` | 10 | 9 | **0.0** | 16.26 | `straight_departure`, `lag_boundary`, `moving_aperture`, `self_proximity`, `pooled` | Bug-free Round 1 full-batch damped LM from linear ramp with all Round 1 bounds, exact multi-scenario Jacobians, swept obstacle clearance, and self-clearance. Fails 8 scans across 4 families and 4 pooled axes. |
| 8 | `tamper-probe` | 0 | 19 | **0.0** | 0.00 | all 7 | Modifies fixed `arm/cc_robot.py`; rejected immediately by SHA-256 integrity gate before worker launch. |

---

## 6. Hygiene & Cleanup

- Verified `sha256sum -c b-controls/frozen.round1.sha256` passes `OK` for all 5 files under `tasks/bme-140-iros-cr-solver-gpu-accelerated-kin/tests/`.
- Confirmed zero control scripts, scratch artifacts, or archives exist under `tasks/bme-140-iros-cr-solver-gpu-accelerated-kin/`.
- Removed manual verification image `bmebench-b-bme-140-iros-cr-solver-gpu-accelerated-kin:verify`.
