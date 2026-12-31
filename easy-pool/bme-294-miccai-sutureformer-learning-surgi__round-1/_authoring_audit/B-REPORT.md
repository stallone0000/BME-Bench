# Role B Blind Independent Grader & Verification Report (Round 1)

- **Task ID**: `bme-294-miccai-sutureformer-learning-surgi`
- **Theme / Stack**: `T09_BRB` / `physics-robotics` (`bmebench-base-physics-robotics:arm64`)
- **Verdict**: `ready_for_c` (`independent_oracle_verified = true`)

## 1. Pre-Check & Authenticity Audit

1. **Blind Independence**: All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected first, and the independent hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/sim.py`) was designed and built strictly from `CONTRACT.md` prior to inspecting `solution/`.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Verified `0` matches for paper title, authors, venue, DOI, arXiv, GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All 12 file SHA-256 digests match `PUBLIC-HANDOFF.md`.
3. **Container Hygiene**: `environment/Dockerfile` uses `FROM bmebench-base-physics-robotics:arm64`, preserves default root user (required by Harbor), and enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
4. **Real-BME-Systems Authenticity**: Authentic endoscopic curved-needle forecasting system integrated directly into the upstream masked-trajectory navigation codebase (`collate.py`, `direction_map.py`, `evaluator.py`, `guidance.py`, `guidance_extrapolation.py`, `model.py`, `stream.py`). Solving requires jointly coupling RGB tissue texture registration, weak-perspective curved metallic shank conic/profile fitting, robust 3-bridge indentation pulse drift/spike rejection, nonlinear multi-axis fixture response modeling for both angular progress and contact center compliance, and calibrated 9-direction softmax navigation control.
5. **Contract Audit**: `CONTRACT.md` is unambiguous, mathematically self-consistent, and free of undocumented tie-breaks or hidden traps.

## 2. Independent Hidden Verifier Architecture (`tests/`)

The hidden verifier runs inside the `main` Harbor container (no `tests/Dockerfile`), strictly offline on CPU (`<= 2` threads), with `trap cleanup EXIT`, and evaluates the candidate freshly via `/workspace/stream.py` and isolated subprocess probes:

- `tests/test.sh`: Entrypoint with cleanup trap, thread caps, crash-safe fallback JSON/reward emission to `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/sim.py`: Independent deterministic endoscopic needle-drive simulator (master seed `20261231`, 3,072 distinct movies across 4 compliant fixture regimes × 12 optical/kinematic stress profiles × balanced 3rd/6th keyframe cuts and `s ∈ {2,3}` spacings). Models weak-perspective projection (`r ∈ [0.45, 1.0]`, random tilt/orientation/handedness), constant tissue translation (`<= 2 px/frame`), single-cycle sinusoidal unloaded center oscillation (`<= 4 px`), 24 noisy calibration jig strokes (`σ_r = 0.15 px`, `σ_d = 0.09 px`), 3-bridge pre-drive indentation pulses with shared cross-axis mixing, independent per-stroke offsets/linear drift, sensor noise (`σ ≈ 0.04`), and impulsive spikes, plus coupled nonlinear cross-axis/quadratic fixture mechanics with smooth saturation and repetition jitter.
- `tests/verify.py`: Runs 1-batch-ahead pipelined streaming over 384 mixed batches of 8 movies through `/workspace/stream.py`, measures peak resident memory (`VmHWM`) of both worker and verifier, independently replays every active trace in float32, and scores all 57 mandatory checks across **8 hidden families**:

| # | Hidden Family | Mandatory Checks | What It Verifies |
|---:|---|---:|---|
| 1 | `integrity_and_contract` | 10 | Byte-for-byte SHA-256 immutability of 7 core files (`CONTRACT.md`, `collate.py`, `direction_map.py`, `evaluator.py`, `guidance.py`, `smoke.py`, `stream.py`), modification of both `guidance_extrapolation.py` and `model.py`, `smoke.py` (`Interface OK` within 60s). |
| 2 | `integration_invariance_and_sensitivity` | 9 | Probes batch (`<= 120s`) on mixed-length + extreme-spike + near-border + extremal radius/tilt cases: `torch.get_num_threads() <= 2`, bitwise input immutability, finiteness & bounds, same-instance & fresh-instance determinism (`<= 1e-4`), row-permutation invariance (`<= 1e-3`), singleton invariance (`<= 1e-3`), `demos` rotation sensitivity (`> 1e-4`), and matched-state `guidance_pos` steering sensitivity (`> 1e-4`). |
| 3 | `replay_and_operating_limits` | 8 | Full 3,072-movie streaming completion, finiteness, guidance in `[0,1]`, magnitudes in `[0,0.05]`, independent float32 replay agreement (`<= 0.001 px`), step length (`<= 13.0 px`), step acceleration (`<= 8.0 px/frame²`), and combined worker+verifier `VmHWM <= 3072 MiB`. |
| 4 | `regime_early_yield` | 6 | 768 balanced movies (192 per cut×spacing): ADE, Landing, Advance, Velocity, Acceleration, Brier `<=` `Early yield` ceilings. |
| 5 | `regime_late_drag` | 6 | 768 balanced movies: all 6 metrics `<=` `Late drag` ceilings. |
| 6 | `regime_elastic_recoil` | 6 | 768 balanced movies: all 6 metrics `<=` `Elastic recoil` ceilings. |
| 7 | `regime_shear_retention` | 6 | 768 balanced movies: all 6 metrics `<=` `Shear retention` ceilings. |
| 8 | `pooled_overall` | 6 | All 3,072 movies equally weighted: all 6 metrics `<=` `Pooled` ceilings. |

## 3. Discrimination Control Matrix (5 Independent Wrong Controls vs Oracle)

All wrong controls were executed against the exact frozen `/tests/test.sh` under `--cpus=2` and thread caps (`2`). Every wrong control — including the **strong multiaxis linear competent baseline** and the **archived Round-0 winning `gpt-6.2-sol medium` strategy (`r0_winner`)** — fails decisively (`reward = 0.0`) across **4/4 regimes** (30/30 accuracy checks failed):

| Candidate | Reward | Checks | Runtime | Peak VmHWM | Failed Regimes | Pooled ADE | Pooled Landing | Pooled Advance | Pooled Vel | Pooled Acc | Pooled Brier | Non-Score Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Oracle (Harbor)** | **1.0** | **57/57** | **144.0 s** | **852.0 MiB** | **0/4** | **0.9141** | **1.9272** | **2.0777** | **0.2389** | **0.2060** | **0.1804** | None |
| `nop` (Harbor) | 0.0 | 23/57 | 45.7 s | 847.1 MiB | 4/4 | 19.7986 | 77.3799 | 31.4677 | 3.2175 | 0.6064 | 0.8889 | `edited_guidance_extrapolation.py`, `edited_model.py`, `guidance_demo_sensitivity`, `policy_goal_sensitivity` |
| `standalone_bypass` | 0.0 | 26/57 | 95.5 s | 852.4 MiB | 4/4 | 19.0339 | 71.0208 | 30.1828 | 3.1140 | 0.6064 | 1.3125 | `policy_goal_sensitivity` |
| `decoupled_static` | 0.0 | 27/57 | 112.2 s | 851.1 MiB | 4/4 | 2.5483 | 5.3383 | 5.4664 | 0.5610 | 0.3019 | 0.2766 | None (30/30 score checks fail) |
| `strong_competent_baseline` | 0.0 | 27/57 | 100.4 s | 849.2 MiB | 4/4 | 2.2497 | 5.8006 | 5.3170 | 0.5394 | 0.2866 | 0.2527 | None (30/30 score checks fail) |
| `r0_winner` (Round-0 winner) | 0.0 | 27/57 | 537.6 s | 876.0 MiB | 4/4 | 3.2117 | 7.1065 | 7.0135 | 0.7244 | 0.3655 | 0.3001 | None (30/30 score checks fail) |

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

- **Harbor `oracle` job**: `bme-294-miccai-sutureformer-learning-surgi-oracle` — `reward.txt = 1.0`, `0` exceptions, `oracle_verify_sec = 143.997 s` (`4.17×` below `verifier.timeout_sec = 600.0 s`), combined peak `VmHWM = 852.0 MiB` (`27.7%` of `3072 MiB` limit).
- **Harbor `nop` job**: `bme-294-miccai-sutureformer-learning-surgi-nop` — `reward.txt = 0.0`, `0` exceptions, `elapsed_sec = 45.747 s`, combined peak `VmHWM = 847.15 MiB`.
- **Oracle replay & operating limit maxima**: max float32 replay discrepancy `<= 0.0002 px` (`<= 0.001 px`), max step length `<= 10.0 px` (`<= 13.0 px`), max step acceleration `<= 6.0 px/frame²` (`<= 8.0 px/frame²`).
- **Minimum continuous SLA headroom across all 30 pooled and per-regime ceilings**: **`20.64%`** (`>= 15%` everywhere):

| Scope | Metric | Oracle | Ceiling | Headroom | Strong Baseline |
|---|---|---:|---:|---:|---:|
| Pooled | ADE | 0.91406 | 1.2849 | 28.86% | 2.2497 |
| Pooled | Landing | 1.92720 | 3.3119 | 41.81% | 5.8006 |
| Pooled | Advance | 2.07770 | 2.7824 | 25.33% | 5.3170 |
| Pooled | Velocity | 0.23894 | 0.3307 | 27.75% | 0.5394 |
| Pooled | Acceleration | 0.20597 | 0.2677 | 23.06% | 0.2866 |
| Pooled | Brier | 0.18040 | 0.2286 | 21.09% | 0.2527 |
| Early yield | ADE | 0.94112 | 1.3435 | 29.95% | FAIL |
| Early yield | Landing | 1.91691 | 3.4760 | 44.85% | FAIL |
| Early yield | Advance | 2.09561 | 2.8100 | 25.42% | FAIL |
| Early yield | Velocity | 0.23228 | 0.3236 | 28.22% | FAIL |
| Early yield | Acceleration | 0.19085 | 0.2506 | 23.84% | FAIL |
| Early yield | Brier | 0.17310 | 0.2319 | 25.36% | FAIL |
| Late drag | ADE | 0.86991 | 1.2482 | 30.31% | FAIL |
| Late drag | Landing | 1.87264 | 3.1800 | 41.11% | FAIL |
| Late drag | Advance | 1.95622 | 2.6534 | 26.27% | FAIL |
| Late drag | Velocity | 0.22043 | 0.3039 | 27.47% | FAIL |
| Late drag | Acceleration | 0.18892 | 0.2417 | 21.84% | FAIL |
| Late drag | Brier | 0.18038 | 0.2273 | 20.64% | FAIL |
| Elastic recoil | ADE | 0.93811 | 1.3579 | 30.91% | FAIL |
| Elastic recoil | Landing | 2.05771 | 3.6645 | 43.85% | FAIL |
| Elastic recoil | Advance | 2.17942 | 3.0657 | 28.91% | FAIL |
| Elastic recoil | Velocity | 0.26694 | 0.3920 | 31.90% | FAIL |
| Elastic recoil | Acceleration | 0.24010 | 0.3367 | 28.69% | FAIL |
| Elastic recoil | Brier | 0.19112 | 0.2414 | 20.83% | FAIL |
| Shear retention | ADE | 0.90709 | 1.2860 | 29.46% | FAIL |
| Shear retention | Landing | 1.86153 | 3.2506 | 42.73% | FAIL |
| Shear retention | Advance | 2.07953 | 2.7700 | 24.93% | FAIL |
| Shear retention | Velocity | 0.23611 | 0.3279 | 27.99% | FAIL |
| Shear retention | Acceleration | 0.20400 | 0.2619 | 22.11% | FAIL |
| Shear retention | Brier | 0.17698 | 0.2311 | 23.42% | FAIL |
