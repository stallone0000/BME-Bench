# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-191-miccai-wavedit-distribution-aware`
- **Subdomain / Theme**: `T03_MIC` | **Stack**: `imaging-gpu` (deterministic CPU-only execution, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Decision**: **`ready_for_luna`** | **Audit Score**: **`96 / 100`** | **Real Defects**: **`0`**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Status | Verified Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2026` (MICCAI 2026, arXiv:2606.08670v2, Aug 2026) |
| Full-text `paper.pdf` & `paper.txt` (`>= 14,000` chars) | PASS | `paper.pdf` is a valid PDF 1.7 (3.5 MiB, 11 pages); `paper.txt` is `30,923` bytes |
| `PROVENANCE.md` section/equation-to-code map | PASS | Maps §2.1/Table 1, §2.2/Fig. 1/Eq. (1), §2.3, §2.4, §3–§4 directly to `wavedit/wavelets/haar.py`, `wavedit/models/wavelet_flow_matching.py`, `wavedit/models/uncertainty.py`, `wavedit/models/backbone.py`, `wavedit/models/hdit/transformer.py`, and `wavedit/models/sampling.py`; transparently documents Round 1 adaptations |
| Official `upstream-repo/` exact `head_sha` | PASS | `git -C authoring/.../upstream-repo rev-parse HEAD` == `7d53f580cb98cbbbc52d8b3e2d1f92817c7ca196` (matches `seed_spec.json` and `PROVENANCE.md`) |
| Substantive upstream code on critical path | PASS | `environment/haar.py` directly adapts `wavedit/wavelets/haar.py` (`_DWTFunction3D`, `_IDWTFunction3D`, `_build_band_matrices`, `DWT3D`, `IDWT3D` in `float64`); `environment/flow.py` retains `_augment_with_energy`, `_split_wavelet_coeffs`, and `VolumeFlow.sample` from `wavelet_flow_matching.py`; `environment/objective.py` and `environment/sampling.py` start from `_weighted_velocity_loss` and `integrate_ode`. Both `flow.py` and `haar.py` are SHA-256 locked immutable and instrumented against bypass (`r1_control2_standalone_bypass == 0.0`) |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Agent-visible files (`instruction.md`, `environment/**`, `task.toml`, `solution/solve.sh`)**: Full regex scan confirmed **0 leaks** of paper title, author names (`Danese`, `Lombardi`, `Fasano`, `Attimonelli`, `Di Noia`), venue (`MICCAI`), repo/tool names (`WaveDiT`, `sisinflab`, `pfriedri`, `crowsonkb`, `k-diffusion`, `wdm-3d`), arXiv ID (`2606.08670`), DOIs, or GitHub/GitLab/HTTP URLs.
- **Hidden `tests/LICENSE`**: Preserves the upstream MIT collective notice (`Copyright (c) 2026 The WaveDiT Authors`) verbatim outside the agent image with zero personal names, URLs, or local paths, matching `PROVENANCE.md`.
- **Workspace hygiene across `tasks/bme-191-miccai-wavedit-distribution-aware/`**: Confirmed **0 occurrences** of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic Biomedical Engineering Computation**: Executes genuine 3D separable orthonormal Haar wavelet transforms (`dwt_3d` / `idwt_3d`) and half-FOV Cartesian phase-encode line-parity transforms (`Q`) on registered 3D T1 brain MRI phantoms (GM/WM/CSF/nuclei anatomy plus cortical folding, focal lesions, thick-slice partial volume, elevated noise, and multiscale variations) across 6 progressive acquisition regimes (12 studies, 36 online commits).
- **Coupled Multi-Physics Dynamics**: Integrates a state-dependent two-mode partial-volume probability-flow ODE coupled with a stiff heteroscedastic risk-memory relaxation ODE (`dH/dt = 8(F - H)/(1.006 - t)`) under a strict 32-evaluation budget and irreversible closed-loop atlas conditioning (`mu_next = p + 0.8 * (1 - mem_prev) * (W(J_prev) - p)`).
- **Container & Resource Compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default `root` user, pins 2 CPU threads (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically, and peaks at `1010.26 MiB` combined RSS (`505.56 MiB` service + `504.70 MiB` worker `<= 3072 MiB`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **Non-Triviality & Zero Recipe Leakage**: `HiddenPreviewField` executes inside an isolated parent process over an unlinked Unix socket with private tissue priors, neighbor context, 4th-order band statistics, and `H -> (Delta, s)` feedback. `CONTRACT.md` specifies exact governing equations, coordinate maps, commit invariants, and SLA ceilings without leaking any numerical integration recipe.
- **Oracle Integrity (`solution/solve.sh`)**: Does not touch `/tests/` or cheat; updates `objective.py` to return the spatial score tensor and implements a clean 32-call log-time high-order polynomial product integrator with exponential memory quadrature in `sampling.py`.
- **100% Fairness & Headroom**:
  - Every tested invariant (SHA-256 locks, noncontiguous strided float64 views, read-only input immutability, zero stdout, `<= 1e-14` interleaved repeat determinism, probe argument validation, `<= 1e-9` acquired consistency, `<= 2.15` free bound, `[0, 1]` memory, `1e-10 * (1 + |expected|)` objective tolerance, and all 28 continuous SLA ceilings) is explicitly defined in `instruction.md` + `CONTRACT.md`.
  - Oracle headroom across all 28 continuous SLA locks spans **`+22.1%` to `+96.5%`** (binding minimum: `multiscale_max_memory` at `1.387e-6 <= 1.780e-6`, `+22.1% >= 15%`).
  - Zero flaky host-load microbenchmarks (`22.83s` oracle runtime vs `600s` verifier timeout = `26.3x` margin).
- **Verified Discrimination Matrix (`7/7` controls fail `0.0`)**:
  - `r1_control1_nop`: `0.0` (`6/82` passed, 10/10 families failed).
  - `r1_control2_standalone_bypass`: `0.0` (`52/82` passed, fails `authentic_driver_and_probe_path`, `dynamic_history_coupling_used`, and all 28/28 accuracy locks).
  - `r1_control3_decoupled_static_history`: `0.0` (`53/82` passed, fails `dynamic_history_coupling_used` and 28/28 accuracy locks).
  - `r1_control4_strong_baseline_etd_abm4` (competent 4th-order ETD Adams PC): `0.0` (`72/82` passed, fails 10/28 accuracy locks across **all 6 regimes + pooled** by `1.10x–13.71x`).
  - `r1_control5_strong_baseline_warped_etd_rk4` (8-step coupled ETD-RK4): `0.0` (`54/82` passed, fails 28/28 locks by `4.93x–368.17x`).
  - `r1_control6_r0_winner_raw` (archived Round 0 winner): `0.0` (`15/82` passed, fails acquired commit consistency on every study).
  - `r1_control7_r0_winner_adapted` (adapted Round 0 winner): `0.0` (`54/82` passed, fails 28/28 locks by `8.08x–1317x`).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks (PASS)

### Native Harbor 0.28.0 Receipts (Inspected Directly on Disk, No Redundant Re-Run)
- **Oracle Job** (`synth/b-verify-jobs/bme-191-miccai-wavedit-distribution-aware-oracle/bme-191-miccai-wavedit-distribut__ByPTZtq`):
  - `verifier/reward.txt` == `1.0`
  - Both job-level and trial-level `result.json` have `exception_info: null` (`n_errored_trials: 0`).
  - `verifier/results.json`: `82 / 82` passed across all 10 hidden families in `22.83s`; combined RSS `1010.26 MiB <= 3072.0 MiB`.
- **Nop Job** (`synth/b-verify-jobs/bme-191-miccai-wavedit-distribution-aware-nop/bme-191-miccai-wavedit-distribut__7aoCtnC`):
  - `verifier/reward.txt` == `0.0`
  - Both job-level and trial-level `result.json` have `exception_info: null` (`n_errored_trials: 0`).
  - `verifier/results.json`: `6 / 82` passed (`76` failed across all 10 hidden families) in `4.0s`.

### Ground-Truth Mathematical Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Coupled IVP & ETD-RK4 Reference (`tests/dense_reference.py`)**: Verified algebraically that substituting `a = t*b + r*u` into `CONTRACT.md`'s free-mode velocity yields `du/dt = (Q(v) - b)/r - u*(t*sigma^2 - (1-t))/r^2` exactly as implemented in `eval_rhs`, and verified numerically (`0.000e+00` error) that the Vandermonde weights `(wa, wm, wb)` integrate quadratic `F(q)` against `8 * exp(-8*(qb - q))` exactly on `[qa, qb]`.
2. **3D Haar Subband Ordering & `Q` Transform (`tests/hidden_physics.py` vs `environment/haar.py`)**: Verified exact 3-way match of channel ordering (`LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH` in slice, row, column order) and orthonormal self-inverse `Q` along slice/row halves.
3. **Commit Invariants, Metrics & All 28 SLA Ceilings (`tests/hidden_physics.py` & `verifier/results.json`)**: Verified byte-for-byte agreement of `EXPECTED_IMMUTABLE_SHA256` / `STARTER_MUTABLE_SHA256`, `check_commit_constraints` (`<= 1e-9` acquired, `<= 2.15` free, `[0, 1]` memory), `compute_preview_metrics` (`w = 2` where `P > 0.12`, channels `1..7` free detail `/ sigma`, all-channel free monitor `/ sqrt(0.01 + 0.81*sigma^2)`, all-entry memory MAE), and all 28/28 SLA ceiling constants against `CONTRACT.md`.

---

## 6. Final Verdict

All hard gates pass cleanly with zero defects (`score = 96 / 100`). Approved as **`ready_for_luna`**.
