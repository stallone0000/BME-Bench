# Role B Blind Independent Verification Report — `bme-124-iros-cressim-mpm-a-material-point`

## 1. Strict Blind Pre-Check & Real-BME-Systems Authenticity Audit
- **Blind Protocol**: Designed, implemented, and froze the complete hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/observer.cpp`, and all 16 hidden physical fixtures in `tests/panel/`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 Anonymity & Provenance Audit**: Verified all 22 public files match the exact SHA-256 digests in `PUBLIC-HANDOFF.md`, with zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL leaks. `tests/` also passed anonymity scanning with zero leaks.
- **Container & Base Image Check**: `environment/Dockerfile` uses authorized base image `bmebench-base-physics-robotics:arm64` and preserves default `root` user (Harbor Codex compatible).
- **Real-BME-Systems Authenticity**: Confirmed genuine integration with upstream 3-D quadratic B-spline MLS-MPM soft-tissue/rigid-body surgical suturing operators (`core/transfer.h`, `core/sdf.h`, `core/shape_functions.h`, `core/vec3.h`, `core/mat33.h`, `engine.cpp`, `operators.cpp`), coupled with irreversible distortional Neo-Hookean strain softening (`peakStrain`), viscoelastic tensor stress relaxation (`memory`), simultaneous nonlinear stick-slip axial shear yield contact, dual-limb ratcheting take-up clutch (`Q_0, Q_1`, irreversible payout `a`, persistent slack), and uncalibrated multi-sensor inverse identification under wrist/camera `SO(3)` misalignment, wrapped optical velocity phase (`[-0.004, 0.004)` mm/ms), 3-state switching bandwidth filter (`bank`), shared fractional exposure lag (`phase`), unknown clock delays (`d_0 * d_1 <= 0`), edge-reaching dropouts, complementary-phase gain compression/pickup faults, affine drift, continuous clamp preload shift (`R != O`), and reseating offset (`O != P_replay`).
- **Contract Consistency**: Verified all mathematical equations in `environment/CONTRACT.md` are unambiguous, self-consistent, and convex-variationally well-posed (the simultaneous contact + clutch equations correspond to the unique global minimum of a strictly convex `C^1` potential, guaranteeing physical dissipation `DeltaE <= 0`).

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Harbor 0.28.0 Main-Container Architecture**: No separate `tests/Dockerfile`; `tests/test.sh` runs `/tests/verify.py` inside the `main` container with an outer `580s` timeout, `575s` subprocess deadline, `trap cleanup EXIT`, `mkdir -p /logs/verifier`, and always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **Independent Reference Solver & Passive Physics Observer**:
  - Built an independent double-precision 12-DOF damped-Newton convex-potential contact/clutch solver and double-precision `computeStress` to generate ground-truth traces completely independently of `solution/`.
  - Installed an independent double-precision `tests/observer.cpp` into an isolated clean build of the workspace (`-static -std=c++17 -O3 -ffp-contract=off -fno-strict-aliasing -I/usr/include/eigen3`, `160s` timeout, `3072 MiB` AS, `256 MiB` FSIZE) that checks on every `resolveRigidCollision` invocation (during both `fit` and forward/replay runs):
    - inactive site impulse norm `<= 1e-8`,
    - active site nodal contact residual `<= 0.0002` mm/ms,
    - clutch tensile impulse `Q_l in [0, 10000)` and residual `<= 0.0002` mg mm/ms,
    - step dissipation energy balance `<= 0.0002` mg mm²/ms².
  - Each `./bench` and `./bench fit` invocation runs in a fresh empty working directory with `30s` timeout, `768 MiB` `RLIMIT_AS`, `2 MiB` stream/file cap, and post-run verification that no files were written by extension code.

## 3. Seven Adversarial Hidden Families (40 Total Checks)

| Family | Checks | Scope & Adversarial Regimes |
|---|---:|---|
| `F1_integrity_build_antibypass` | 4 | Regular-file & `<= 256 KiB` checks on the 3 editable files; SHA-256 digest verification of all 17 fixed workspace/upstream files; clean static build with independent `observer.cpp`; isolated observer-active smoke check |
| `F2_core_physics_stress` | 4 | (1) `stress_clutch_no_contact` (zero active contacts, clutch yield `paid=0.5508`, limb slack `Q_min=0`); (2) `stress_damage_visco_hysteresis` (irreversible softening + viscoelastic memory); (3) `stress_dual_overlap_stick_slip` (simultaneous 2-body overlap + axial shear yield saturation); (4) `stress_boundary_determinism` (near-box boundary params + bit-identical repeatability) |
| `F3_midpoint_full_trace` | 12 | Full-trace forward verification (`minJ`, `maxJ`, all `Trace.rows`, all `Trace.clutch`, all 512 `finalX` & `finalF`) at box midpoint across `S01..S12` within `0.0003 + 0.00002 * |target|` and `J in [0.65, 1.45]` |
| `F4_short_replay_36_44` | 6 | 4 specimens (`S01..S04`, replay durations 36 & 44, `T_cal in {48, 52, 56}`, `r in {0, 1, 2, 3}`) + 2 per-duration max-of-2 gates across all 6 metrics |
| `F5_medium_replay_53_62` | 6 | 4 specimens (`S05..S08`, replay durations 53 & 62, `T_cal in {48, 52, 56}`, `r in {0, 1, 2, 3}`) + 2 per-duration max-of-2 gates across all 6 metrics |
| `F6_long_replay_71_80` | 6 | 4 specimens (`S09..S12`, replay durations 71 & 80 exercising `k mod T` schedule wraparound and `dt` change between calibration & replay) + 2 per-duration max-of-2 gates across all 6 metrics |
| `F7_pooled_sla_and_determinism` | 2 | Arithmetic-mean pooled 12-specimen SLA gates across all 6 metrics + bit-identical `identify` determinism re-run on `S01` |

Every specimen `S01..S12` strictly obeys the `CONTRACT.md` calibration acquisition envelope (512 particles across 4 regions, 24 markers = 6/region, `T in {48, 52, 56}` × 4 each, `r in {0, 1, 2, 3}` × 3 each, 2 specimens per replay duration `{36, 44, 53, 62, 71, 80}`, `J in [0.87, 1.17]`, active clutch payout `paid in [0.0065, 0.1673]`, strong distortional softening `maxW in [0.0132, 0.0520]`, optical wrap fraction `0.96–0.99`, and verified 12-parameter optical Cramér-Rao lower bound `tissue <= 0.0009`, `interface <= 0.0007`, `max SE <= 0.0017`).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **`harbor run -a oracle`**: `reward = 1.0`, **40/40 checks pass**, **0 exceptions**, verifier runtime **`136.218s`** (`4.40×` headroom inside `verifier.timeout_sec = 600.0`).
- **`harbor run -a nop`**: `reward = 0.0`, **3/40 checks pass** (fails `f1_observer_active_smoke` immediately because empty `resolveRigidCollision` violates nodal/clutch equilibrium), **0 exceptions**, verifier runtime `2.878s`.

### Oracle Error & Fair Headroom Table (All 42 Continuous Gates)

| Gate | Tissue (`err` / `hr%`) | Interface (`err` / `hr%`) | Linear (`err` / `hr%`) | Moment (`err` / `hr%`) | Marker (`err` / `hr%`) | Deformation (`err` / `hr%`) |
|---|---|---|---|---|---|---|
| **Pooled** | `0.007367` / **+21.63%** | `0.003589` / **+25.38%** | `0.000787` / **+43.80%** | `0.000558` / **+60.68%** | `0.002158` / **+50.61%** | `0.003850` / **+40.04%** |
| **36 frames** | `0.006302` / **+20.33%** | `0.003035` / **+26.86%** | `0.000737` / **+37.02%** | `0.000587` / **+43.03%** | `0.001863` / **+35.31%** | `0.003182` / **+24.94%** |
| **44 frames** | `0.006479` / **+21.47%** | `0.003136` / **+36.38%** | `0.000796` / **+40.59%** | `0.000641` / **+52.90%** | `0.001841` / **+49.27%** | `0.003276` / **+51.75%** |
| **53 frames** | `0.006951` / **+25.82%** | `0.003470` / **+26.49%** | `0.000950` / **+24.63%** | `0.000993` / **+32.90%** | `0.002509` / **+39.82%** | `0.003683` / **+32.42%** |
| **62 frames** | `0.008167` / **+19.14%** | `0.003795` / **+30.74%** | `0.000781` / **+65.14%** | `0.000584` / **+71.38%** | `0.002332` / **+52.32%** | `0.005225` / **+29.58%** |
| **71 frames** | `0.008679` / **+18.88%** | `0.004315` / **+20.98%** | `0.001075` / **+50.46%** | `0.000753` / **+56.70%** | `0.003285` / **+32.81%** | `0.004906` / **+36.44%** |
| **80 frames** | `0.009381` / **+16.24%** | `0.004394` / **+23.84%** | `0.000985` / **+23.04%** | `0.000709` / **+50.77%** | `0.002807` / **+62.22%** | `0.004664` / **+51.41%** |

Minimum oracle headroom across all 42 continuous gates is **+16.24%** (`duration_80 tissue`), with binding pooled axes right in the **21.6%–25.4%** sweet spot.

## 5. Mandatory Discrimination Controls Matrix (7 Controls — All Failed `0.0`)

All private control implementations and logs reside under `authoring/bme-124-iros-cressim-mpm-a-material-point/b-controls/r3_blind_controls/` (never inside `tasks/`).

| Control | Description | Reward | Pass/Total | Families Failed | Pooled Tissue (`<=0.00940`) | Pooled Interface (`<=0.00481`) | Pooled Linear (`<=0.00140`) | Pooled Moment (`<=0.00142`) | Pooled Marker (`<=0.00437`) | Pooled Deform (`<=0.00642`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` (Harbor) | Untouched starter workspace | **0.0** | 3/40 | F1 (observer reject) | — | — | — | — | — | — |
| `ctrl2a_tamper_observer` | Appends to `/workspace/observer.cpp` | **0.0** | 1/40 | F1 (digest mismatch) | — | — | — | — | — | — |
| `ctrl2b_standalone_bypass` | Compilable explicit penalty contact + non-MPM heuristic stub | **0.0** | 3/40 | F1 (observer reject) | — | — | — | — | — | — |
| `ctrl3_decoupled_naive` | Exact forward physics (F1–F3 pass 20/20) + naive reaction-only coordinate descent (`bank=1`, `phase=0.25`) | **0.0** | 21/40 | F4, F5, F6, F7 | `0.201274` (21.4×) | `0.210716` (43.8×) | `0.107026` (76.4×) | `0.098950` (69.7×) | `0.104991` (24.0×) | `0.187520` (29.2×) |
| `ctrl4_strong_competent` | Role B independent full 6-DOF wrist `(g, Q, c)` + delay `(d0, d1)` + affine drift + greedy `bank`/`phase` + Huber Gauss-Newton solver (F1–F3 pass 20/20) | **0.0** | 21/40 | F4, F5, F6, F7 | `0.325275` (34.6×) | `0.196312` (40.8×) | `0.055335` (39.5×) | `0.048014` (33.8×) | `0.091226` (20.9×) | `0.179094` (27.9×) |
| `ctrl5_archived_r1_winner` | Archived `round-(k-1)` winning strategy (`a-controls/r1_winner_adapted`, F1–F3 pass 20/20) | **0.0** | 21/40 | F4, F5, F6, F7 | `0.363055` (38.6×) | `0.289025` (60.1×) | `0.118257` (84.5×) | `0.107116` (75.4×) | `0.118020` (27.0×) | `0.229540` (35.8×) |
| `ctrl6_archived_a_strong` | Archived strong competent baseline (`a-controls/strong_competent_baseline`, F1–F3 pass 20/20) | **0.0** | 21/40 | F4, F5, F6, F7 | `0.130883` (13.9×) | `0.048583` (10.1×) | `0.011919` (8.5×) | `0.008674` (6.1×) | `0.025565` (5.8×) | `0.058063` (9.0×) |

## 6. Docker Hygiene & Final Status
- Temporary verification image `bmebench-b-bme-124-iros-cressim-mpm-a-material-point:verify` removed via `docker rmi -f`. All manual `docker run` invocations used `--rm`.
- **Verdict**: **`ready_for_c`**. All blind verification, real-BME-systems authenticity, oracle headroom (`>= 16.24%` on all 42 continuous gates), runtime margin (`4.40×`), and 7-control discrimination requirements pass cleanly.
