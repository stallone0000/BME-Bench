# Role B Blind Independent Verifier Report (`bme-231-naturecomput-a-computational-appro`)

## 1. Strict Blind Pre-Check & Authenticity Audit
- **Blind Protocol**: Designed, calibrated, implemented, and froze the complete hidden verifier (`tests/test.sh`, `tests/verify_blind.py`, `tests/worker_runner.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Scanned `instruction.md`, `task.toml`, `environment/**`, and `tests/**` for publication titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, and mirror URLs. Result: **0 leaks (`ANONYMITY_SCAN_CLEAN`)**. No archive headers or symlinks exist under `tests/`.
- **Container & Base Image**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and keeps the default root user required by Harbor Codex.
- **Real-BME-Systems Authenticity**: Verified authentic computational systems biology / whole-brain cortical column modeling (AdEx mean-field transfer function `get_fluct_regime_vars`, `threshold_func`, `estimate_firing_rate`, `TF`, `advance` with `E`, `I`, `W_e` states) coupling two non-trivial biomedical tasks:
  1. Hierarchical spatial Bayesian nonlinear inverse calibration (`column.identify`) across 68 brain regions with low-rank+nugget spatial covariance, sensor mixing, anisotropic colored noise, per-sweep Gaussian intercept/slope baseline drift, 5.5% heavy-tailed (`10σ`) outlier innovations, and isolated/block missing frames.
  2. Delayed-tract whole-brain connected perturbation replay (`network.replay`) comparing paired `sham` vs focal-stimulation `probe` arms over 120 steps (300 ms) with exact history indexing and physical consistency tolerance `2e-7 + 2e-7 * |recon|`.
- **Contract Consistency**: `environment/CONTRACT.md` has zero contradictions, unambiguous axis/indexing definitions, and self-consistent numeric SLA thresholds.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Files**:
  - `tasks/bme-231-naturecomput-a-computational-appro/tests/test.sh` (Harbor 0.28.0 main-container entrypoint; sets 2-thread BLAS/OMP/Torch caps, temporary workspace with `trap cleanup EXIT`, fallback `0.0` writing on crash)
  - `tasks/bme-231-naturecomput-a-computational-appro/tests/verify_blind.py` (independent reference physics engine, deterministic hidden workload generators, isolated execution orchestrator, consistency + 12-condition + pooled SLA grader)
  - `tasks/bme-231-naturecomput-a-computational-appro/tests/worker_runner.py` (unprivileged `nobody` subprocess runner; strips `/tests` and `/workspace` from `sys.path`, copies only `column.py` and `network.py` to read-only staging dir, marks all batch arrays and `theta` read-only with SHA-256 mutation checks, instruments `column.advance` before importing `network`, verifies empty stdout, and measures wall time and peak RSS)
- **No Ground-Truth Exposure**: Ground-truth parameters `theta_true` and trajectories `out_true` remain strictly in parent-process memory (never written to disk or visible to the unprivileged worker).

### Hidden Verification Families (91 Mandatory Checks across 11 Families)
| Family | Cases | Coverage |
|---|---:|---|
| `F0_integrity` | 3 | Regular file (non-symlink), `<= 524288` B size limit on `column.py` & `network.py`, exact 2660-byte canonical `column.py` prefix SHA-256 match through end of `advance` |
| `F0_antibypass` | 3 | Counterfactual `column.advance` drive-shift probe (`+0.08 Hz`): verifies call counts (`identify >= 1`, `replay >= L`), `identify` output responds (`max |Δθ| > 5e-3`), and `replay` exactly matches perturbed `advance` (catches dummy-call and inline-copy bypasses) |
| `F0_edge_determinism` | 4 | Repeated fresh-process determinism (`max diff <= 1e-12`), `lag=1` & `lag=30 > L`, disconnected zero-weight node, `sham == probe` exact arm symmetry, 100%-missing sweep, negative `drive + tonic` rectification, extreme drift (`0.08` & `4.0`), replay consistency |
| `F0_main_contract_physics` | 3 | Main `B=216` batch contract (plain finite `float64` ndarrays, `mean ± spread ± 1e-12` bounds, `out >= 0`, empty stdout, read-only integrity), `<= 540s` wall time & `< 3072 MiB` total RSS, and full `(216, 68, 2, 120, 3)` independent connected-replay physical consistency (`<= 2e-7 + 2e-7 * |recon|`) |
| `F1_wake` | 12 | Conditions `C00_wake_base` & `C01_wake_arousal` (6 per-condition SLAs each) |
| `F2_nrem_adaptation` | 12 | Conditions `C02_nrem_mod` & `C03_nrem_deep` (elevated `b_e` slow-wave adaptation regimes) |
| `F3_anesthesia_gaba` | 12 | Conditions `C04_anesth_gaba` & `C05_anesth_drift` (prolonged `tau_i` inhibitory decay + drift) |
| `F4_artifact_sensor_missing` | 12 | Conditions `C06_heavy_missing` (28% isolated+block dropouts) & `C07_aniso_sensor` (high sensor skew, correlated & heterogeneous regional noise) |
| `F5_drift_contrast` | 12 | Conditions `C08_high_drift` (`drift=1.75`) & `C09_low_drift` (`drift=0.22`) — jointly penalizes both ignoring drift and blind hard-detrending |
| `F6_kinetics_connectome` | 12 | Conditions `C10_fast_ampa` (`lag ∈ [1,14]`) & `C11_slow_ampa` (two-pulse early+late focal stimulation) |
| `F7_pooled_sla` | 6 | Unweighted pooled mean across all 12 conditions against `CONTRACT.md` limits (`0.103, 0.077, 0.129, 0.0845, 1.18, 0.833`) |

---

## 3. Discrimination Control Matrix (Private Controls in `b-controls/`)
All controls were executed inside the task container (`--cpus=2`, 2-thread BLAS/OMP/Torch caps) against the frozen `/tests/test.sh`:

| Control | Description | Reward | Pass/Total | Pooled (`τ_e, τ_i, b_e, tonic, pop, evoked`) | Failing Families |
|---|---|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter stubs | `0.0` | `4 / 91` | N/A (NotImplementedError) | 10 / 11 families |
| `ctrl2_standalone_bypass` | Inline copy of `TF`/`advance` + dummy dead `column.advance` calls | `0.0` | `12 / 91` | `0.452, 0.448, 0.469, 0.435, 2.280, 1.842` | `F0_antibypass` (1/3) + all 7 accuracy families |
| `ctrl3_decoupled_l2` | Per-region L2 Gauss-Newton (no spatial pooling, no drift, no mixture) + exact replay | `0.0` | `26 / 91` | `0.301, 0.244, 0.367, 0.329, 1.405, 1.257` | All 6 condition families + `F7_pooled_sla` (0/6) |
| `ctrl4_strong_2step_spatial` | Strong baseline: per-region exact drift+mixture EM + 2-step post-hoc Wiener spatial shrinkage + exact replay | `0.0` | `53 / 91` | `0.132, 0.101, 0.143, 0.126, 1.097, 1.008` | All 6 condition families + `F7_pooled_sla` (1/6) |
| `ctrl5_strong_hard_detrend` | Strong baseline: joint 68-region spatial MAP + exact mixture EM + hard linear detrending + exact replay | `0.0` | `65 / 91` | `0.126, 0.090, 0.140, 0.154, 0.897, 0.889` | All 6 condition families + `F7_pooled_sla` (1/6) |
| `ctrl6_strong_huber_irls` | Strong baseline: joint 68-region spatial MAP + exact Gaussian drift prior + Huber IRLS + exact replay | `0.0` | `89 / 91` | `0.084, 0.061, 0.099, 0.082, 0.648, 0.649` | `F1_wake` (`tonic=0.1056 > 0.0985`) & `F5_drift_contrast` |
| `ctrl0_blind_independent_solver` | Blind independent joint 68-region spatial MAP + exact drift prior + exact 2-comp mixture EM + exact replay | `1.0` | `91 / 91` | `0.077, 0.052, 0.089, 0.069, 0.599, 0.614` | None (`14.30s`, `1118.4 MiB` total RSS) |

All **6** independent wrong controls scored `0.0`, including all three strong competent baselines (`ctrl4`, `ctrl5`, `ctrl6`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt == 1.0`, `91 / 91` checks passed, `0` exceptions, total verifier time `21.68s` (`identify = 15.37s`, `replay = 1.49s`, `child_rss = 338.4 MiB`, `total_rss = 712.9 MiB < 3072 MiB`). `verifier.timeout_sec = 600.0` is `27.7×` oracle verify time (exceeds `>= 4×`).
- **Harbor `nop`**: `reward.txt == 0.0`, `4 / 91` checks passed (`87` failed), `0` exceptions, total verifier time `1.94s`.

### Harbor Oracle Quantitative SLA & Headroom Table
| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst-Cond Oracle | Cond Limit | Cond Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Excitatory decay (`tau_e`) | `0.07379` | `0.1030` | `+28.4%` | `0.08537` | `0.1280` | `+33.3%` |
| Inhibitory decay (`tau_i`) | `0.04894` | `0.0770` | `+36.4%` | `0.05775` | `0.0910` | `+36.5%` |
| Adaptation increment (`b_e`) | `0.08804` | `0.1290` | `+31.8%` | `0.09714` | `0.1620` | `+40.0%` |
| Tonic input (`tonic`) | `0.06450` | `0.0845` | `+23.7%` | `0.07394` | `0.0985` | `+24.9%` |
| Population rates (`pop`) | `0.57434` | `1.1800` | `+51.3%` | `0.79168` | `1.4060` | `+43.7%` |
| Evoked response (`evoked`) | `0.58267` | `0.8330` | `+30.1%` | `0.83711` | `1.3000` | `+35.6%` |

Every continuous SLA satisfies `>= 15%` fair oracle headroom on both pooled and worst-condition metrics (`+23.7%` minimum headroom), while all six wrong controls fail `0.0`. Temporary Docker verification image `bmebench-b-bme-231-naturecomput-a-computational-appro:verify` has been removed.

**Verdict**: `ready_for_c`.
