# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 2)

- **Task ID**: `bme-191-miccai-wavedit-distribution-aware`
- **Theme / Stack**: `T03_MIC` / `imaging-gpu` (`bmebench-base-imaging-gpu:arm64`, deterministic 2-thread CPU `float64`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

| Check | Verification Evidence | Result |
|---|---|---|
| Publication year | `seed_spec.json`: `pub_year = 2026` (MICCAI 2026, `arXiv:2606.08670v2`) | **PASS** |
| Full-text paper on disk | `paper.txt` = `30,923` bytes (`>= 14,000` chars); `paper.pdf` = valid `PDF document, version 1.7` | **PASS** |
| `PROVENANCE.md` mapping | Maps Paper §§2.1–4, Eq. (1), Fig. 1, Tables 1–3 directly to upstream files (`wavedit/wavelets/haar.py`, `wavelet_flow_matching.py`, `uncertainty.py`, `backbone.py`, `hdit/transformer.py`, `sampling.py`) and clearly documents Round 2 benchmark extensions | **PASS** |
| Upstream repo + exact `head_sha` | `upstream-repo/` exists locally; `git rev-parse HEAD` = `7d53f580cb98cbbbc52d8b3e2d1f92817c7ca196` (exact match to `seed_spec.json`) | **PASS** |
| Critical-path source integration | `environment/haar.py` (3D Haar DWT/IDWT autograd & band matrices), `environment/flow.py` (`VolumeFlow`, `_augment_with_energy`, `_split_wavelet_coeffs`, `sample`), `environment/objective.py` (`weighted_velocity_loss`), and `environment/sampling.py` (`integrate_ode`) directly derive from `upstream-repo/wavedit/` and are enforced on the critical execution path via SHA-256 locks, forward hooks, and call counters in `tests/candidate_worker.py` (`standalone-bypass` fails `0.0`, `8/83`) | **PASS** |

---

## 2. Day-1 Anonymity & Zero Provenance / Internal Leak Check

- **Agent-visible files (`instruction.md`, `task.toml`, `environment/**`)**: Case-insensitive regex audit across paper title, author surnames, venue, arXiv/bioRxiv ID, DOI, GitHub/GitLab URLs, upstream org/acknowledgement handles (`wavedit`, `danese`, `lombardi`, `fasano`, `attimonelli`, `di noia`, `miccai`, `2606.08670`, `arxiv`, `sisinflab`, `pfriedri`, `crowsonkb`) returned **0 matches** (`CLEAN_AGENT_VISIBLE`).
- **Entire task directory (`tasks/bme-191-miccai-wavedit-distribution-aware/`)**: Regex audit for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 matches** (`CLEAN_ALL_TASK`).
- **License isolation**: `tests/LICENSE` preserves the upstream collective MIT notice (`Copyright (c) 2026 The WaveDiT Authors`, no personal names) strictly outside the agent Docker build context (`environment/Dockerfile` copies only `*.py CONTRACT.md /workspace/`).
- **`task.toml` metadata**: Confirmed `author_name = "BME-Bench"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `timeout_sec = 600.0`, and **no** `[verifier.environment]` section.
- **Public SHA-256 integrity & hygiene**: All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim; zero `__pycache__`, `.pyc`, or leftover build files exist under `tasks/`.

---

## 3. Real-BME-Systems Authenticity & Resource Hygiene Gate

- **Authentic Biomedical Engineering Computation**: Implements progressive 3-shot 3D brain T1 MRI synthesis in the 8-band 3D orthonormal Haar wavelet domain with shot-varying Cartesian Fourier-parity receive-sensitivity encoding matrices, singular conditional Gaussian bridge geometry (`K`, `m`, `S`, `P`, `R(t)`), distribution-aware heteroscedastic signed velocity score fields (`objective.py`), coupled fast/slow through-plane confidence dynamics (`H`, `L`, `E(H)`), and irreversible closed-loop conditioning updates across synthetic anatomical regimes (standard, fine cortical folds, focal contrast lesions, anisotropic thick slices, noisy, multiscale). Not a stdin/stdout JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Dockerfile & Runtime Hygiene**:
  - Uses authorized base image `bmebench-base-imaging-gpu:arm64`.
  - Retains default `root` user for Harbor compatibility.
  - Runs 100% offline deterministically on 2 CPU threads (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`), float64, `no_grad`.
  - Combined service + worker peak RSS measured in Harbor oracle run is **`1076.58 MiB`**, well within both the contract limit (`1350 MiB`) and the `<= 3 GiB` benchmark cap.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Anti-Shortcut & Non-Triviality**:
  - Cannot be self-fuzzed or solved by a self-certifiable convex KKT check: the private velocity and log-variance service is isolated in a separate OS process over dedicated binary pipes (`tests/ipc_wire.py`) and is strictly budgeted to 32 evaluations per preview across 3 irreversible commits.
  - `environment/CONTRACT.md` defines the exact coordinate system, operators, coupled ODE, invariants, metrics, and SLA ceilings without leaking closed-form solver recipes (no RBF interpolation kernel, no delayed centered stencil, no mesh spacing, no confidence re-integration pass).
  - `solution/solve.sh` is clean and self-contained: it modifies only `/workspace/objective.py` and `/workspace/sampling.py`, never touches `/tests/`, and contains zero hardcoded cases or cheats.
- **Wrong-Control Discrimination (Round 2)**:
  - Verified all 8 Round 2 controls in `b-controls/r2_summary.json` and individual result files fail with **`reward = 0.0`**:
    1. `r2_control1_nop`: `0 / 2` (starter unmodified)
    2. `r2_control2_standalone_bypass`: `8 / 83` (stdout leak, 0 probe calls, commit failure)
    3. `r2_control3_decoupled_static_history`: `48 / 83` (fails all 35/35 SLA locks across all 6 regimes + pooled)
    4. `r2_control4_strong_baseline_etdrk4`: `48 / 83` (32-eval Cox-Matthews ETD-RK4 fails 35/35 SLA locks)
    5. `r2_control5_strong_baseline_struct_trap`: `48 / 83` (32-eval structured trapezoidal fails 35/35 SLA locks)
    6. `r2_control6_r1_winner_raw`: `9 / 83` (archived Round 1 `gpt-6.2-sol medium` winner fails shot-dependent encoding commit constraints)
    7. `r2_control7_r1_winner_adapted`: `49 / 83` (Round 1 winner ported to Round 2 conditional bridge + coupled risk fails 34/35 SLA locks across all 6 regimes + pooled)
    8. `r2_control8_strong_a_baseline`: `74 / 83` (strong Round 2 baseline fails 9/35 SLA locks across all 6 regimes + pooled)
- **Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)**:
  1. **Block operators, `R(t)^+`, and velocity equivalence (`tests/math_ops.py`)**: Verified `to_blocks`/`from_blocks` match index `2u+v` for half-FOV cells; `A S = 0` so `S = U (U^T S U) U^T` and orthonormal eigenvectors `V = U Q` satisfy `R(t) = V diag(sqrt((1-t)^2 + t^2 lam)) V^T`, matching both the velocity law and `du/dt` identically (including repeated eigenvalues). Also verified `R(0.9)^+` and `R(1)^+` depend only on shared `(A, sigma)`, making `op_ref` exact for `Detail` and `Monitor`.
  2. **All 5 error metrics, commit invariants, and 35 SLA ceilings (`tests/math_ops.py`, `tests/run_grader.py`)**: Verified every formula (`Intensity` weighted `2`/`1` on `V > 0.12`, `Detail` over channels `1..7`, `Monitor` over all 8 channels at `t=0.9`, `Memory` mean abs error, `Axial` non-wrapping adjacent slice diff), commit checks (`<= 1e-9` data consistency, `<= 2.7` null-space radius via `||u(t)-u0||_2`, `memory in [0,1]`), conditioning update `T^-1(p + 0.8(1 - memory_prev)(T(J_prev) - p))`, and all 35 inclusive ceilings match `CONTRACT.md` verbatim.
  3. **Objective unit checks & hidden service bounds (`tests/candidate_worker.py`, `tests/hidden_studies.py`, `tests/dense_solver.py`)**: Verified `logs` stay strictly in `(-9.5, 9.5) ⊂ [-10, 10]` (and unit tests use `[-10, 10]` inclusive, so clamping vs non-clamping both satisfy `<= 1e-10 (1 + |expected|)`), `|Delta| < 1.24 <= 1.27`, `g_q in [0.42, 1.58] ⊂ [0.4, 1.6]`, `sigma in [0.002, 0.20]`, and `solve_dense_reference` executes exactly `312` DOP853 evaluations hitting `t = 0.9` and `t = 1.0` cleanly.
  4. **Fair Oracle Headroom**: Recomputed directly from Harbor oracle `verifier/results.json` across all 35 continuous SLA locks:
     - **Minimum headroom**: **`22.64%`** (`regime_standard / lock_Memory`, ratio `0.7736`, well above the `>= 15%` floor)
     - **2nd / 3rd lowest**: `25.56%` (`regime_thick / lock_Memory`), `30.03%` (`regime_focal / lock_Monitor`)
     - **Maximum headroom**: `81.17%` (`regime_standard / lock_Detail`)

---

## 5. Verification of Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Directly inspected Role B's Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-191-miccai-wavedit-distribution-aware-oracle/bme-191-miccai-wavedit-distribut__iter7GM`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: **`83 / 83` passed**, `0` failed across all 10 hidden families (`submission_integrity_and_antibypass`, `objective_score_field_unit`, `interface_bounds_and_statelessness`, 6 regime families, `pooled_sla_locks`)
  - `verifier/test-stdout.txt`: `Verifier complete: pass=83/83 fail=0 reward=1.0`
  - Runtime & RSS: `64.86 s` (`9.25x` under `600 s` timeout / `8.33x` under `540 s` watchdog), combined peak RSS `1076.58 MiB` (`<= 1350 MiB`)
- **Nop (`bme-191-miccai-wavedit-distribution-aware-nop/bme-191-miccai-wavedit-distribut__P8XnRE4`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `0 / 2` passed (`files_and_hashes` cleanly caught unmodified starter `sampling.py` and `objective.py`, early abort as specified)
  - `verifier/test-stdout.txt`: `Verifier complete: pass=0/2 fail=2 reward=0.0`

---

## 6. Final Verdict

All hard-reject gates (2026 full-text paper & official repo grounding, Day-1 anonymity, real-BME-systems authenticity, anti-shortcut & fairness, ground-truth alignment, Round 1 winner & strong-baseline discrimination, and native Harbor 0.28.0 receipts) pass with **0 defects** and **score 96 / 100**. Approved as **`ready_for_luna`**.
