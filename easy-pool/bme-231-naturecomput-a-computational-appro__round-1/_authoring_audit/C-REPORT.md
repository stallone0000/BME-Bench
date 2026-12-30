# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit

- **Task ID**: `bme-231-naturecomput-a-computational-appro`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`gpus = 0`, 2 CPUs, 4096 MiB RAM)
- **Round**: Round 1
- **Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Real Defects**: `0`

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **Seed metadata**: `seed_spec.json` confirms `pub_year = 2025` (*Nature Computational Science*, DOI `10.1038/s43588-025-00796-8`).
- **Full-text artifacts on disk**:
  - `authoring/.../paper.pdf`: present, `2,004,941` bytes, valid `%PDF-1.7`, SHA-256 `e0ebb2b9542b2311d50c335824d95e04dfcd8e18d5c93ddef2df65d2b57cf54a` (matches `PROVENANCE.md`).
  - `authoring/.../paper.txt`: present, `64,947` chars (`>= 14,000` threshold), SHA-256 `8a4479ac4eeea0b4a6ab26fc6056e34d46292690322570fe2384a9e5f0140651` (matches `PROVENANCE.md`).
- **Upstream repository verification**:
  - `authoring/.../upstream-repo/` exists and resolves to exact `HEAD = acdaf8c738c51c176aa576615b49b2c1a527ddc0`, matching both `seed_spec.json` and `PROVENANCE.md`.
  - All 10 upstream source paths cited in `PROVENANCE.md` (`Zerlaut.py`, `parameter_M_Berlin_new.py`, `connectivity_68.zip`, `MF_script_with_OS.py`, `functions.py`, `single_cell_sim.py`, `adex_simulation_network.py`, `Tf_calc/cell_library.py`, `Dyn_Analysis/calculate_b_crit.py`, `TVB/pci_v2.py`) were verified present on disk.
- **Substantive upstream integration on the critical execution path**:
  - `environment/column.py` directly integrates the conductance-moment, quadratic threshold, `erfc` firing-rate transfer function, and fitted `P_e`/`P_i` coefficients from `Zerlaut.py` and `parameter_M_Berlin_new.py`, enforced via an exact 2660-byte immutable prefix (`SHA-256 = ebb4092bf32b395bcdbeea97120934685784ad2771216d79c3592e112fcd53f6`).
  - `tests/weights.txt` and `tests/tract_lengths.txt` were independently parsed against `weights.txt.bz2` and `tract_lengths.txt.bz2` inside `upstream-repo/TVB/tvb_model_reference/data/connectivity/connectivity_68.zip`: exact `68x68` match (`max_abs_diff = 0.0` for both).
  - Live counterfactual shift (`+0.08 Hz` inside `column.advance`) confirms the upstream biophysical kernel sits on the critical execution path of both `identify` and `replay` (`ctrl2_standalone_bypass` fails `0.0`).

---

## 2. Day-1 Anonymity & Hygiene Check (PASS)

- Ran an exhaustive case-insensitive regex audit across all 16 files under `tasks/bme-231-naturecomput-a-computational-appro/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) covering:
  - Paper title, authors (`sacha`, `tesler`, `cofre`, `destexhe`), venue, DOIs (`10.1038`, `10.21203`, `43588`, `40437139`), ResearchSquare/arXiv/bioRxiv/GitHub/GitLab URLs, upstream identifiers (`zerlaut`, `tvb`, `adex`, `berlin`, `paper_pipeline_hub`, `tsodyks`, `markram`), and task IDs (`bme-231`, `bme25-`).
  - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **Result**: **0 hits across all 16 files (100% clean)**.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Biophysical authenticity**: Genuine multiscale cortical-column mean-field inverse problem and delayed 68-region structural-connectome replay incorporating:
  - Conductance-based adaptive exponential mean-field transfer dynamics (`advance`),
  - Three-pool conserved synaptic depression `(X, Y, D)` with recurrent loss `-0.12 (1 - X) E` and exact conservation (`|X + Y + D - 1| <= 1e-12`),
  - Cross-epoch and reconnection `0.82 / 0.18` adaptation carryover,
  - Paired time-varying spatial leakage, nonsingular sensor/color matrices, correlated linear baseline drift, heavy-tailed (`94.5% / 5.5%`) outlier innovations, missing sweeps, and unreturned latent source gain `g_n`,
  - Spatially correlated 5-field Gaussian prior over `N = 68` regions, and paired sham vs. repeated focal stimulation evoked response prediction across 4 cortical regimes.
- **Container & runtime hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64` and keeps the default `root` user (no `docker-compose.yaml` needed since `gpus = 0`).
  - 100% offline, deterministic (`det_th = 0.0`, `det_out = 0.0`), and well within resource limits (oracle combined peak RSS `1157.2 MiB` / child `537.0 MiB` vs. `3072 MiB` cap; main worker `30.61 s` vs. `540 s` cap).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)

- **Anti-shortcut**: Non-convex, coupled 68-region dynamical inverse problem with latent nuisance gain `g_n`, non-invertible time-varying spatial mixing, linear drift, heavy-tailed outliers, and missing epochs. `CONTRACT.md` defines the exact generative model, dynamics, probes, and ceilings without leaking any solver recipe.
- **100% contract fairness & oracle headroom**:
  - All 25 unrounded ceilings in `tests/verify_blind.py` match `environment/CONTRACT.md` identically.
  - Verified oracle headroom across all 25 continuous SLA axes: **`18.54%` min** (`inhibitory_decay`) to **`24.20%` max** (`adaptation_adaptation`) — comfortably above the `>= 15%` fairness requirement with zero flaky microbenchmarks.
- **Solution integrity**: Audited `solution/solve.sh`, `solution/inverse.py`, and `solution/connect.py`. Clean offline joint Gauss-Newton/IRLS MAP solver with Woodbury/Schur-complement elimination and exact delayed replay; zero `/tests/` access, zero cheating, zero external I/O.
- **Wrong-control & Round 0 regression discrimination (verified directly from `b-controls/r1/results_ctrl*`)**:
  - `ctrl1_nop`: `0.0` (`4/39`)
  - `ctrl2_standalone_bypass`: `0.0` (`12/39`, caught by `F0_antibypass` + `0/25` SLA)
  - `ctrl3_decoupled_static_naive`: `0.0` (`14/39`, `0/25` SLA)
  - `ctrl4_strong_per_pair_huber_2step`: `0.0` (`14/39`, `0/25` SLA)
  - `ctrl5_strong_joint_fixed_gain`: `0.0` (`14/39`, `0/25` SLA — proves latent gain `g_n` coupling is binding)
  - `ctrl6_archived_r0_winner`: `0.0` (`10/39` — verbatim Round 0 winning submission fails replay + all 25 SLA)
  - `ctrl7_r0_reconnected`: `0.0` (`14/39` — Round 0 estimator paired with exact Round 1 replay fails all 25 SLA)
  - `ctrl8_strong_5field_per_pair_2step`: `0.0` (`14/39` — competent 5-field per-pair GLS+EM+2-step Wiener spatial shrinkage fails all 25 SLA: pooled `0.986 / 1.112 / 0.995 / 1.522 / 1.696` vs. caps `0.720 / 0.805 / 0.715 / 1.225 / 1.555`)

---

## 5. Native Harbor 0.28.0 Receipt Audit & Ground-Truth Spot-Checks (PASS)

### Verified Harbor 0.28.0 Receipts (`synth/b-verify-jobs/`)
- **Timestamp ordering**: Latest task file (`tests/test.sh`) modified `2026-12-30 20:12:23`; both Harbor runs completed strictly after (`oracle` at `20:13:42`, `nop` at `20:14:05`).
- **`oracle`** (`bme-231-naturecomput-a-computational-appro-oracle/bme-231-naturecomput-a-computati__3bjoB8Y`):
  - `verifier/reward.txt == 1.0`, `result.json` `exception_info == null`, `verifier_result.rewards.reward == 1.0`.
  - `verifier/results.json`: **`39/39` passed across all 9 families**, verifier duration `35.93 s`, main worker `30.605 s` (`identify = 26.877 s`, `replay = 3.291 s`), `total_rss_mib = 1157.2`.
- **`nop`** (`bme-231-naturecomput-a-computational-appro-nop/bme-231-naturecomput-a-computati__7gLQ7ic`):
  - `verifier/reward.txt == 0.0`, `result.json` `exception_info == null`, `verifier_result.rewards.reward == 0.0`.
  - `verifier/results.json`: **`4/39` passed (35 failed with `NotImplementedError`)**.

### Tricky Hidden Assertion Spot-Checks (`tests/phantom.py` & `tests/verify_blind.py` vs. `CONTRACT.md`)
1. **Cross-epoch & reconnection boundary carryover**: `phantom.py` initializes `(X, Y, D) = (1, 0, 0)` at epoch 0, applies `w = 0.82 * w + 0.18 * w_init` at `ep > 0` and once at reconnection (`start`), leaving `(X, Y, D)` unchanged — exact match to `CONTRACT.md`.
2. **Pre-step simultaneous update & resource conservation**: `phantom.py` evaluates `net_drive = drive - 0.12*(1 - x)*e + perturb_drive` and `_step_resource(e, x, y, d_res, ...)` using pre-step values before updating `(e, i, w)` and `(x, y, d_res)`, asserting `max|X + Y + D - 1| <= 1e-12` — exact match to `CONTRACT.md`.
3. **Delayed emission semantics**: `phantom.py` stores `xe_hist[k] = e * x` before tick `k` (so tick 0 is the reconnection boundary state), indexes `emit_t = max(0, k - lag)`, sums `weight * X_s(t) * E_s(t)` over sources, and records `out[..., k, :]` after tick `k` — exact match to `CONTRACT.md`.
4. **Recording law & error model**: `phantom.py` applies `partner = arange(n) ^ 1`, `mixed = (1 - leak) * s_n + leak * s_p`, `t_grid = linspace(-1, 1, m)` (`= 2m/(M-1) - 1`), intercept/slope Gaussian drift (`1.6 * drift`, `0.95 * drift`), `5.5%` 10× outlier innovations, and row-indexed `sensor`/`color` matrix multiplication — exact match to `CONTRACT.md`.
5. **Counterfactual anti-bypass probe**: `worker_runner.py` wraps `column.advance` after importing `column` and before importing `network`, injects `+0.08 Hz` into `drive` in both stages, verifies `column.advance is wrapped_advance`, and `verify_blind.py` checks `max|theta_pert - theta_base| > 5e-3`, shifted replay tolerance `<= 2e-7 * (1 + |ref|)`, and `max|out_pert - recon_unpert| > 1e-3` — exact match to `CONTRACT.md`.

---

## 6. Final Decision

All mandatory authenticity, upstream grounding, anonymity, fairness, Harbor receipt, and non-trivial baseline discrimination gates pass with **0 defects** and score **96 / 100**. Approved as **`ready_for_luna`**.
