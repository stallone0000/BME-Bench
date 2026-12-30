# Role B Independent Blind Grader & Verification Report (Round 1)

- **Task ID**: `bme-191-miccai-wavedit-distribution-aware` (`T03_MIC`, stack: `imaging-gpu`)
- **Platform**: DGX Spark (`linux/arm64`, Docker + Harbor `0.28.0`, CPU-only 2-core verifier `gpus = 0`, `memory_mb = 4096`)
- **Status**: `ready_for_c` (`harbor_oracle_reward = 1.0`, `harbor_nop_reward = 0.0`, `0` Harbor exceptions)

---

## 1. Pre-Check: Blind Independence, Day-1 Anonymity & BME Systems Authenticity

1. **Strict Blind Design**: The complete hidden verifier (`tests/{test.sh, grader_main.py, hidden_physics.py, dense_reference.py, worker_runner.py}`) was designed and implemented solely from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` prior to inspecting `solution/` or `a-controls/`. Existing `tests/LICENSE` was preserved untouched.
2. **Day-1 Anonymity & Provenance Hygiene**:
   - Verified SHA-256 checksums of all public files match `PUBLIC-HANDOFF.md` exactly.
   - Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, or internal paths in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
   - `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64`, keeps default `root` user, and enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
3. **Real-BME-Systems Authenticity**:
   - Executes directly through the real 3D Haar wavelet volume driver (`flow.VolumeFlow.sample`, `haar.dwt_3d`, `haar.idwt_3d`), `objective.weighted_velocity_loss`, and `sampling.integrate_ode` on registered 3D synthetic T1 brain MRI phantoms across 6 progressive Cartesian phase-encode acquisition regimes (36 online commits).
   - `CONTRACT.md` has zero ambiguities, contradictions, or undocumented tie-breaks.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Harbor `0.28.0` copies `tasks/.../tests/` into `/tests/` inside the `main` container after the agent exits and executes `/tests/test.sh`:

- **Process-Isolated Service / Worker Architecture**:
  - `grader_main.py` (service parent) owns all hidden 3D phantoms, ground-truth acquisitions, private state-dependent two-mode partial-volume flow weights, standalone orthonormal 3D Haar transform, and the 384-eval dense float64 reference solver (`dense_reference.py`). It never imports candidate code.
  - `worker_runner.py` (isolated child process) imports `/workspace/{flow,haar,sampling,objective}.py` under `torch.no_grad()`, `torch.float64`, and 2 compute threads, communicates with the service over a private Unix domain socket (immediately unlinked after connect), captures candidate `stdout` to verify zero output, instruments `VolumeFlow` hooks (`dwt_3d`, `idwt_3d`, `integrate_ode`, `weighted_velocity_loss`) for anti-bypass verification, and checks input tensor immutability.
- **Dense 384-Evaluation Float64 Reference (`dense_reference.py`)**:
  - Uses exactly `32 + 64 = 96` coupled ETD-RK4 steps (`384` field evaluations per preview) in warped log-time `s = -ln((0.004 + 1 - t)/1.004)` with exact quadratic exponential-integrator weights in `q = -ln((1.006 - t)/1.006)` for `H(t)`, hitting `t = 0.9` exactly on a grid boundary.
  - Verified self-convergence against a 1536-eval (`128 + 256` step) reference across all 6 regimes: discretization error is `0.02%–1.09%` of every `CONTRACT.md` ceiling:
    - `standard`: Int `0.05%`, Det `0.06%`, Mon `0.04%`, Mem `0.17%`
    - `cortical`: Int `0.02%`, Det `0.05%`, Mon `0.02%`, Mem `0.61%`
    - `focal`: Int `0.05%`, Det `0.09%`, Mon `0.05%`, Mem `0.12%`
    - `thick`: Int `0.03%`, Det `0.07%`, Mon `0.03%`, Mem `0.14%`
    - `noisy`: Int `0.12%`, Det `0.23%`, Mon `0.15%`, Mem `0.18%`
    - `multiscale`: Int `0.09%`, Det `0.09%`, Mon `0.06%`, Mem `1.09%`
- **10 Hidden Test Families (`82` Mandatory Checks)**:
  1. `integrity_and_anti_bypass` (6 cases): regular-file checks, byte-for-byte SHA-256 verification of `flow.py` and `haar.py`, non-starter verification of `sampling.py` and `objective.py`, clean import with zero stdout, and authentic `VolumeFlow.sample` -> `dwt_3d`/`idwt_3d`/`integrate_ode`/`weighted_velocity_loss`/`probe` call-path accounting (`1 <= calls <= 32`).
  2. `objective_unit_checks` (6 cases): dense standard, strided noncontiguous views, boundary `s = +10.0`, boundary `s = -10.0`, equal velocities (`v_pred == v_target`), and full-shape `log_vars_map`, asserting `|got - expected| <= 1e-10 * (1 + |expected|)` and input immutability.
  3. `contract_invariants_and_determinism` (5 cases): noncontiguous strided input tensors on anisotropic `(1,1,8,12,16)` volume, strict per-call probe argument validation (`t in [0,1]` non-bool, `|x| <= 32`, `|history| <= 4`, CPU strided float64 finite), interleaved repeat determinism (`max_diff <= 1e-14`), read-only input immutability, non-zero dynamic `history` coupling usage, and zero candidate stdout.
  4–9. `regime_standard`, `regime_cortical`, `regime_focal`, `regime_thick`, `regime_noisy`, `regime_multiscale` (10 cases each = 60 cases): 2 independent studies × 3 online progressive commits (quadrant `0` followed by 2 distinct quadrants from `{1, 2, 3}`), with independent candidate vs reference conditioning streams (`mu_next = p + 0.8*(1 - mem_prev)*(W(J_prev) - p)`), strict commit constraints (`|A - ((1-t)Z + tB)| <= 1e-9` acquired, `|(A - t b)/r - Z| <= 2.15` free at `t = 0.9` and `t = 1.0`, `0 <= memory <= 1`), and all 4 regime-max SLA locks.
  10. `pooled_accuracy_and_resources` (5 cases): all 4 pooled 36-preview arithmetic-mean SLA locks + combined peak RSS (`service + worker <= 3072 MiB`).

---

## 3. Discrimination Control Matrix (`7/7` Wrong Controls Failed `0.0`)

All controls were executed inside Docker against the frozen `/tests/test.sh` (scripts and JSON outputs stored privately under `authoring/.../b-controls/r1_*`):

| Control | Description | Reward | Cases Passed | Failed Families | Key Failure Modes |
|---|---|---:|---:|---:|---|
| `r1_control1_nop` | Untouched starter workspace | `0.0` | `6 / 82` | `10 / 10` | Unmodified files, scalar loss crash (`ValueError: Expected a spatial loss field`) |
| `r1_control2_standalone_bypass` | Closed-form linear endpoint ignoring `probe` | `0.0` | `52 / 82` | `9 / 10` | Fails `authentic_driver_and_probe_path` (`0` probe calls), `dynamic_history_coupling_used`, and all 28/28 accuracy locks (`1800x–182000x`) |
| `r1_control3_decoupled_static_history` | High-order oracle integrator passing static zero `history=0` | `0.0` | `53 / 82` | `8 / 10` | Fails `dynamic_history_coupling_used` and all 28/28 accuracy locks (`228x–2178x`) |
| `r1_control4_strong_baseline_etd_abm4` | Competent bug-free 4th-order Exponential Adams PC in log-time `u` with exact monitor node | `0.0` | `72 / 82` | `7 / 10` | Fails **10/28** locks across **all 6 regimes + pooled**: `pooled_detail (1.16x)`, `pooled_memory (6.60x)`, `standard_memory (2.46x)`, `cortical_detail (2.12x)`, `cortical_memory (8.86x)`, `focal_memory (1.50x)`, `thick_memory (1.41x)`, `noisy_detail (1.10x)`, `multiscale_detail (2.26x)`, `multiscale_memory (13.71x)` |
| `r1_control5_strong_baseline_warped_etd_rk4` | Competent 8-step coupled ETD-RK4 in warped log-time (`32` evals) | `0.0` | `54 / 82` | `7 / 10` | Fails **28/28** accuracy locks across all 6 regimes + pooled (`4.9x–368x`) |
| `r1_control6_r0_winner_raw` | Archived Round 0 winning strategy unmodified | `0.0` | `15 / 82` | `9 / 10` | Fails acquired data-consistency commit checks (`acq_end_err ~ 3e-5 > 1e-9`) across every study |
| `r1_control7_r0_winner_adapted` | Archived Round 0 winner adapted to `Q`, acquired pinning, and 2nd-order ETD trapezoid | `0.0` | `54 / 82` | `7 / 10` | Fails **28/28** accuracy locks across all 6 regimes + pooled (`8.1x–1317x`) |

---

## 4. Native Harbor `0.28.0` Double Baseline (`oracle = 1.0`, `nop = 0.0`)

- **Harbor `oracle`**: `reward = 1.0` (`82 / 82` checks passed, `0` exceptions), verifier elapsed **`22.83s`** (total Harbor job `38s`; timeout `600s` = **`26.3x`** oracle verify time `>= 4x`), combined peak RSS **`1010.26 MiB`** (`505.56 MiB` service + `504.70 MiB` worker `<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0` (`6 / 82` checks passed, `76` failed, `0` exceptions), verifier elapsed **`4.0s`** (total Harbor job `18s`).

### Oracle Accuracy & Fair Headroom Table (All 28 Continuous SLA Locks)

| Lock | Intensity (val / ceil / headroom) | Detail (val / ceil / headroom) | Monitor (val / ceil / headroom) | Memory (val / ceil / headroom) |
|---|---|---|---|---|
| **Pooled mean** | `4.21e-7 / 3.28e-6` (`+87.2%`) | `9.29e-6 / 4.90e-5` (`+81.0%`) | `4.40e-6 / 2.05e-5` (`+78.5%`) | `4.23e-7 / 1.31e-6` (`+67.7%`) |
| **Standard** | `1.31e-7 / 2.30e-6` (`+94.3%`) | `5.61e-6 / 5.91e-5` (`+90.5%`) | `2.88e-6 / 1.79e-5` (`+83.9%`) | `1.01e-7 / 1.51e-6` (`+93.3%`) |
| **Cortical** | `1.04e-7 / 1.86e-6` (`+94.4%`) | `2.23e-5 / 9.64e-5` (`+76.9%`) | `1.29e-6 / 1.41e-5` (`+90.9%`) | `2.72e-6 / 5.59e-6` (`+51.4%`) |
| **Focal** | `1.65e-7 / 2.99e-6` (`+94.5%`) | `5.29e-6 / 4.50e-5` (`+88.3%`) | `3.75e-6 / 1.97e-5` (`+81.0%`) | `8.21e-8 / 1.57e-6` (`+94.8%`) |
| **Thick** | `1.17e-7 / 2.65e-6` (`+95.6%`) | `4.41e-6 / 4.05e-5` (`+89.1%`) | `3.21e-6 / 2.19e-5` (`+85.3%`) | `3.21e-8 / 9.04e-7` (`+96.5%`) |
| **Noisy** | `1.36e-6 / 8.27e-6` (`+83.5%`) | `1.91e-5 / 3.63e-5` (`+47.4%`) | `1.60e-5 / 4.51e-5` (`+64.5%`) | `2.38e-7 / 1.21e-6` (`+80.3%`) |
| **Multiscale** | `1.23e-6 / 4.59e-6` (`+73.2%`) | `1.34e-5 / 5.18e-5` (`+74.2%`) | `6.38e-6 / 2.75e-5` (`+76.8%`) | `1.39e-6 / 1.78e-6` (`+22.1%`) |

- **Minimum oracle headroom across all 28 locks**: **`+22.1%`** (`multiscale_max_memory`), right inside the `15%–24%` sweet spot on the binding continuous axis.
- **Docker cleanup**: Temporary image `bmebench-b-bme-191-miccai-wavedit-distribution-aware:verify` removed; zero orphaned containers remain.
