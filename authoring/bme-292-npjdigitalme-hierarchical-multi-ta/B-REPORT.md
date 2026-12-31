# Role B Blind Independent Verifier Report — `bme-292-npjdigitalme-hierarchical-multi-ta`

## 1. Blind Pre-Check & Authenticity Audit
- **Agent-visible files audited**: `instruction.md`, `task.toml`, `environment/{CONTRACT.md,Dockerfile,LICENSE,NOTICE,model.py,normalization.py,losses.py,smoke.py,weights.f32}`, and `PUBLIC-HANDOFF.md`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Passed. Zero paper title, individual author, venue, DOI, arXiv, GitHub/GitLab URL, local username, hostname, group, shared path, or mirror leaks found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OMP/Torch caps, and pins pristine `/opt/frozen/{normalization.py,losses.py}`.
- **Real-BME-Systems Authenticity**: Verified. The task executes real 4-site wearable IMU gait signal recovery (`FoldStandardizer.restore`) coupled to the frozen 10-output MMoE multi-task gait assessment network (`MMoEMTL` + `weights.f32`) and hierarchical clinical probability reconciliation (`HierarchyConsistencyLoss.reconcile`).
- **Contract Consistency**: `CONTRACT.md` is unambiguous and complete across signal conventions, gravity norm constraints, windowing, reconciliation tolerances, metric definitions (`L, W, G, D, H`), and pooled/per-condition limits.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
The blind verifier was designed and implemented strictly from `CONTRACT.md` before inspecting `solution/`:
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), enforces 2-thread CPU caps, `timeout 550`, `trap cleanup EXIT`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/gait_synth.py`: Independent 12-condition × 24-subject (`288` total) 4-site wearable IMU gait generator with exact rigid-body kinematics (`||G|| = 9.81` to `< 1e-14`, `dG/dt = -W × G` analytically exact via SO(3) Rodrigues + right Jacobian, stride-conservative zero-mean linear accelerations, heel-strike/toe-off impact pulses, stride rates in `[0.56, 1.54] Hz`, and time-varying mounting rotations `< 0.76 rad`).
- `tests/worker_runner.py`: Isolated candidate subprocess launched in a fresh temp working directory outside `/workspace`, communicating strictly via magic-framed binary stdin/stdout transport (`BME292OK`) to detect stray stdout pollution and instantiate fresh `FoldStandardizer` / `HierarchyConsistencyLoss` objects per subject.
- `tests/verify.py`: Evaluates all 7 hidden families (28 mandatory checks), uses pristine `/opt/frozen/{normalization.py,losses.py}` and SHA-256-verified `/workspace/{model.py,weights.f32}`, interleaves subjects across conditions deterministically to prevent condition-order inference, and enforces all physical, probabilistic, determinism, quantitative, memory (`<= 3072 MiB`), and runtime (`<= 550 s`) gates.

### Hidden Verification Families (7 Families, 28 Checks)
1. **`integrity_and_interface`** (6 checks): Byte-for-byte SHA-256 pins on `model.py`, `weights.f32`, `/opt/frozen/normalization.py`, `/opt/frozen/losses.py`; isolated worker startup in non-`/workspace` CWD; upstream class interface preservation (`FoldStandardizer.fit/transform/fit_transform/state_dict/load_state_dict/scope` and `HierarchyConsistencyLoss.forward/FINE_TO_COARSE/COARSE_TO_BINARY`).
2. **`physical_and_probability_invariants`** (2 checks across all 288 subjects): Floating ndarray `(600, 36)`, finite, `|x| <= 200`, `max | ||A-L|| - 9.81 | <= 1e-4`; 3-tuple of floating ndarrays `(5,2), (5,3), (5,8)`, finite in `[0,1]`, row sums within `1e-7`, tree marginal sums within `1e-7`, and pristine `HierarchyConsistencyLoss(1.).double()` on `log(p + 1e-12) <= 1e-7`.
3. **`determinism_and_isolation`** (1 check): Re-evaluates 6 cross-condition probe subjects in reversed order inside the same worker and inside a second fresh worker; enforces `max |diff| <= 1e-12`.
4. **`mount_and_sensor_regimes`** (5 conditions × 24 subjects = 120): `C01_static_mount_noise`, `C02_slow_strap_drift`, `C03_abrupt_strap_slips`, `C04_differential_bias`, `C05_transient_artifacts`.
5. **`packet_loss_and_boundary_regimes`** (3 conditions × 24 subjects = 72): `C06_triad_packet_loss`, `C07_whole_site_dropout`, `C08_endpoint_dropouts`.
6. **`biomechanical_nonstationarity_and_compound`** (4 conditions × 24 subjects = 96): `C09_nonstationary_pace`, `C10_asymmetry_impact_shift`, `C11_tremor_modulation`, `C12_compound_adversarial`.
7. **`pooled_sla_and_resources`** (7 checks): Pooled `L <= 0.191`, `W <= 0.062`, `G <= 0.056`, `D <= 0.076`, `H <= 0.0338`, total peak RSS `<= 3072 MiB`, total verify runtime `<= 550 s`.

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`)

| Run | Reward | Exceptions | Passed Checks | Verify Time | Peak Memory |
|---|---:|---:|---:|---:|---:|
| Harbor `oracle` | **1.0** | 0 | **28 / 28** | **102.67 s** (`5.84×` below 600 s timeout) | 1152.3 MiB (`<= 3072 MiB`) |
| Harbor `nop` | **0.0** | 0 | 8 / 24 | 9.35 s | 1133.8 MiB |

### Oracle Pooled Metrics & Headroom

| Metric | Oracle Pooled | Contract Pooled Limit | Headroom | Max Oracle Condition | Contract Condition Limit |
|---|---:|---:|---:|---:|---:|
| **L** (m/s²) | 0.087755 | 0.1910 | +54.06% | 0.14126 (`C12`) | 0.2380 |
| **W** (rad/s) | 0.025805 | 0.0620 | +58.38% | 0.04597 (`C12`) | 0.0765 |
| **G** (m/s²) | 0.030152 | 0.0560 | +46.16% | 0.04894 (`C10`) | 0.0694 |
| **D** (m/s²) | 0.029789 | 0.0760 | +60.80% | 0.05708 (`C10`) | 0.1030 |
| **H** | 0.028029 | 0.0338 | **+17.07%** | 0.03380 (`C04`) | 0.03865 |

### Oracle Per-Condition Breakdown (All 12 Conditions PASS)

| Condition | L | W | G | D | H | Status |
|---|---:|---:|---:|---:|---:|---|
| `C01_static_mount_noise` | 0.07751 | 0.02379 | 0.02521 | 0.02734 | 0.02488 | PASS |
| `C02_slow_strap_drift` | 0.06371 | 0.01760 | 0.02259 | 0.02111 | 0.02888 | PASS |
| `C03_abrupt_strap_slips` | 0.06598 | 0.02005 | 0.02376 | 0.02210 | 0.02692 | PASS |
| `C04_differential_bias` | 0.10718 | 0.02830 | 0.02810 | 0.02347 | 0.03380 | PASS |
| `C05_transient_artifacts` | 0.06646 | 0.01992 | 0.02559 | 0.02329 | 0.02550 | PASS |
| `C06_triad_packet_loss` | 0.07092 | 0.02020 | 0.02444 | 0.02309 | 0.02422 | PASS |
| `C07_whole_site_dropout` | 0.06661 | 0.02044 | 0.02462 | 0.02222 | 0.02840 | PASS |
| `C08_endpoint_dropouts` | 0.07195 | 0.02043 | 0.02563 | 0.02333 | 0.02780 | PASS |
| `C09_nonstationary_pace` | 0.07849 | 0.02404 | 0.03819 | 0.02470 | 0.02307 | PASS |
| `C10_asymmetry_impact_shift` | 0.13671 | 0.03271 | 0.04894 | 0.05708 | 0.03136 | PASS |
| `C11_tremor_modulation` | 0.10628 | 0.03620 | 0.03138 | 0.03621 | 0.02950 | PASS |
| `C12_compound_adversarial` | 0.14126 | 0.04597 | 0.04338 | 0.05352 | 0.03202 | PASS |

## 4. Discrimination Control Matrix (4 Independent Wrong Controls in `b-controls/`)

All 4 private wrong controls were executed inside the task container with `--rm --cpus=2` and 2-thread caps; all 4 failed with `reward = 0.0`:

| Control | Description | Reward | Checks Passed | Pooled L | Pooled W | Pooled G | Pooled D | Pooled H | Failing Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter (`NotImplementedError`) | **0.0** | 8 / 24 | — | — | — | — | — | Invariants, Determinism, All 4 Quant Families |
| `ctrl2_standalone_bypass` | Breaks upstream `FoldStandardizer` & `HierarchyConsistencyLoss` interfaces + gravity-projected passthrough | **0.0** | 10 / 28 | 0.8306 | 0.3623 | 1.6095 | 0.2407 | 0.2934 | Integrity/Interface (anti-bypass) + All 4 Quant Families |
| `ctrl3_decoupled_static` | Static mean-gravity rotation + linear NaN fill + bottom-up `fine` reconciliation | **0.0** | 11 / 28 | 0.4032 | 0.2038 | 0.3522 | 0.1852 | 0.1325 | All 4 Quant Families (fails 5/5 pooled metrics, 12/12 conditions) |
| `ctrl4_strong_competent` | Clean classical baseline: PCHIP gap fill + cadence/phase search + sliding-window Kabsch SO(3) + SavGol smoothing + gravity norm projection + blended reconciliation | **0.0** | 11 / 28 | **0.3357** | **0.1558** | **0.4324** | **0.0831** | **0.0823** | All 4 Quant Families (passes integrity 6/6, invariants 2/2, determinism 1/1; fails **5/5** pooled metrics & **12/12** conditions) |

## 5. Verdict
All blind-independence, authenticity, anti-bypass, discrimination (`4/4` wrong controls fail `0.0`, including `ctrl4_strong_competent` failing all 5 pooled axes and all 12 conditions), and Harbor native double-baseline (`oracle = 1.0`, `nop = 0.0`, `0` exceptions, `5.84×` timeout margin, `17.07%` binding `H` headroom) requirements are satisfied. Status: **`ready_for_c`**.
