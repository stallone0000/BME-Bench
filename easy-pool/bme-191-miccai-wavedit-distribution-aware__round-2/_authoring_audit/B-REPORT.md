# Role B Blind Independent Grader & Verification Report (Round 2)

- **Task ID**: `bme-191-miccai-wavedit-distribution-aware` (`T03_MIC`, `imaging-gpu` base image, deterministic float64 CPU execution, 2 cores)
- **Platform**: DGX Spark (`linux/arm64`, Docker + Harbor `0.28.0`)
- **Status**: `ready_for_c`

---

## 1. Blind Pre-Check & Authenticity Audit

1. **Public Contract & Hash Integrity**: Verified all 9 agent-visible files (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/flow.py`, `environment/haar.py`, `environment/objective.py`, `environment/sampling.py`, `environment/smoke.py`, `instruction.md`, `task.toml`) match the SHA-256 digests in `PUBLIC-HANDOFF.md`.
2. **Day-1 Anonymity**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, or internal path leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. `tests/LICENSE` is preserved outside the build context.
3. **Environment & Authenticity**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64`, sets 2-thread deterministic CPU environment variables, and retains the default `root` user required by Harbor. The workspace retains the authentic upstream 3D Haar DWT/IDWT operators (`haar.py`), volumetric flow driver (`flow.py`), heteroscedastic distribution-aware score objective (`objective.py`), and ODE sampler entry point (`sampling.py`).
4. **Contract Unambiguity**: All block coordinates, shot-dependent receive-sensitivity encoding matrices, conditional Gaussian operators (`K`, `m`, `S`, `P`, `R(t)`), coupled fast/slow through-plane risk dynamics (`H`, `L`, `C_t`, `E(H)`), irreversible commit bounds, conditioning updates, 312-evaluation dense reference, and all 35 pooled/regime SLA ceilings are mathematically unambiguous.

---

## 2. Independent Hidden Verifier Design (`tasks/.../tests/`)

Built from scratch strictly from `CONTRACT.md` without inspecting `solution/` or prior `tests/*.py`:

- **`tests/ipc_wire.py`**: Binary length-prefixed JSON + contiguous raw tensor byte framing over dedicated OS pipes (`os.pipe()`), completely separated from stdout/stderr.
- **`tests/candidate_worker.py`**: Isolated worker process with OS fd-1 stdout capture (rejecting any stdout writes during import or execution), SHA-256 & regular-file verification (`flow.py`/`haar.py` unmodified; `sampling.py`/`objective.py` edited), anti-bypass instrumentation verifying genuine `VolumeFlow.sample`, `dwt_3d`, `idwt_3d`, `integrate_ode`, and per-query driver `weighted_velocity_loss` execution without monkey-patching, RNG immutability (`random`, `numpy`, `torch`), input tensor immutability, `no_grad` + `float64` + `<= 2` threads enforcement, and non-contiguous strided view synthesis.
- **`tests/math_ops.py`**: Exact float64 SVD null-space basis `U` (`P = U U^T`) and symmetric PSD `eigh` of `U^T S U` (repeated-eigenvalue safe), exact `R(t)` / `R(t)^+` / velocity formula, replicate-padded slice averaging `E(H)`, commit invariant checker (`<= 1e-9` data consistency, `<= 2.7` null-space radius at `t=0.9` & `t=1.0`, `memory in [0, 1]`), and all 5 exact error metrics (`Intensity`, `Detail`, `Monitor`, `Memory`, `Axial`).
- **`tests/hidden_studies.py`**: Deterministic synthetic 3D registered T1 brain phantoms (cortical folds, gray/white matter, ventricles, focal lesions, anisotropic thick slices, multiscale anatomy), shot-dependent receive sensitivity profiles `g_q(u, v) in [0.42, 1.58]` (verified full row rank), spatially varying `sigma in [0.002, 0.20]`, and a private smooth two-mode velocity & log-variance service using state-dependent odds, free-mode evidence, 3D spatial neighbors, high-frequency detail energy, regularized band moments through 4th order, depth, supplied history, and Fourier features in `ln(1.004 / (1.004 - t))` up to angular frequency `5.2`.
- **`tests/dense_solver.py`**: Exact **312-evaluation** float64 12-stage DOP853 solver (`10 + 16 = 26` steps in `tau = ln(1.004 / (1.004 - t))`, hitting `t = 0.9` and `t = 1.0` exactly). Verified against a 1,200-evaluation DOP853 reference across all 6 regimes (`8.2e-12` to `2.5e-9`, `>= 4` orders of magnitude below every SLA ceiling).
- **`tests/run_grader.py` & `tests/test.sh`**: 540 s Python watchdog (`600 s` task timeout), combined peak RSS limit (`<= 1350 MiB`), clean `trap cleanup EXIT`, fallback JSON/reward writing so candidate crashes never crash the grader.

### 10 Mandatory Hidden Families (83 Total Cases)

1. `submission_integrity_and_antibypass` (4 cases): file/hash integrity, clean import + stdout silence, runtime hygiene & anti-bypass across all previews, combined peak RSS `<= 1350 MiB`.
2. `objective_score_field_unit` (5 cases): standard broadcast, non-contiguous strided inputs, equal velocities (signed negative `s`), extreme `s = ±10`, and full-shape `(1, 8, d, h, w)` `log_vars_map`.
3. `interface_bounds_and_statelessness` (3 cases): non-cubic strided `(12, 20, 16)` preview, minimum shape `(8, 8, 8)` preview, and interleaved repeat with different memory strides (`max abs diff <= 1e-14` across all 3 outputs).
4. `regime_standard` (11 cases: 6 irreversible shot commits + 5 worst-preview locks).
5. `regime_cortical` (11 cases: 6 commits + 5 locks).
6. `regime_focal` (11 cases: 6 commits + 5 locks).
7. `regime_thick` (11 cases: 6 commits + 5 locks).
8. `regime_noisy` (11 cases: 6 commits + 5 locks).
9. `regime_multiscale` (11 cases: 6 commits + 5 locks).
10. `pooled_sla_locks` (5 cases: arithmetic means over all 36 scored previews).

### Dense 312-Eval Reference Convergence (312 vs 1,200 Evals, Shot 3)

| Regime | Intensity | Detail | Monitor | Memory | Axial |
|---|---:|---:|---:|---:|---:|
| Standard | `8.21e-12` | `5.09e-10` | `3.35e-10` | `1.00e-10` | `1.22e-11` |
| Cortical | `8.49e-12` | `1.23e-09` | `1.68e-10` | `7.59e-10` | `1.18e-11` |
| Focal | `1.20e-11` | `5.94e-10` | `4.03e-10` | `3.80e-11` | `1.68e-11` |
| Thick | `3.42e-11` | `2.52e-09` | `2.81e-10` | `3.97e-10` | `4.88e-11` |
| Noisy | `4.60e-11` | `8.35e-10` | `6.75e-10` | `2.06e-10` | `6.86e-11` |
| Multiscale | `2.41e-11` | `2.19e-09` | `2.75e-10` | `2.04e-10` | `3.29e-11` |

---

## 3. Wrong-Control Discrimination Matrix (8 Controls — All Failed `0.0`)

All control scripts and JSON artifacts live privately in `authoring/bme-191-miccai-wavedit-distribution-aware/b-controls/`.

| Control | Strategy | Reward | Pass / Total | Failed Families | Measured SLA Lock Fails | Failure Summary |
|---|---|---:|---:|---:|---:|---|
| `r2_control1_nop` | Untouched starter workspace | `0.0` | `0 / 2` | `1` | `0` (early abort) | Starter `sampling.py` & `objective.py` unchanged |
| `r2_control2_standalone_bypass` | Bypass ignoring probe + prints stdout | `0.0` | `8 / 83` | `9` | `0` (all commits blocked) | Stdout leak, 0 probe calls, data-consistency violation |
| `r2_control3_decoupled_static_history` | Exact `u`-bridge + Heun in `s`, static history & no `E(H)` | `0.0` | `48 / 83` | `7` | `35 / 35` | Fails all 6 regimes + pooled (`471x–20,646x` over ceiling) |
| `r2_control4_strong_baseline_etdrk4` | Exact `u`-bridge + coupled `H/L` + 8-step Cox-Matthews ETD-RK4 in `s` (32 evals) | `0.0` | `48 / 83` | `7` | `35 / 35` | Fails all 6 regimes + pooled (`26x–805x` over ceiling) |
| `r2_control5_strong_baseline_struct_trap` | Exact `u`-bridge + smooth `Delta`/`logs` substepping, 2nd-order trapezoidal (32 evals) | `0.0` | `48 / 83` | `7` | `35 / 35` | Fails all 6 regimes + pooled (`4.4x–170x` over ceiling) |
| `r2_control6_r1_winner_raw` | Archived Round 1 `sol62_medium` winner unchanged | `0.0` | `9 / 83` | `8` | `0` (all commits blocked) | Fails shot-dependent receive-sensitivity `A x` commit constraint |
| `r2_control7_r1_winner_adapted` | Archived Round 1 winner ported to Round 2 conditional bridge + coupled risk | `0.0` | `49 / 83` | `7` | `34 / 35` | Fails all 6 regimes + pooled (`1.01x–3.82x` over ceiling) |
| `r2_control8_strong_a_baseline` | Full conditional geometry + 5-predict / 7-lag correction + Gaussian quadrature + interpolated risk | `0.0` | `74 / 83` | `7` | `9 / 35` | Fails across all 6 regimes + pooled (`1.02x–2.48x` over ceiling) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker` with zero exceptions:

| Agent | Harbor Reward | Verifier Pass | Exceptions | Verify Elapsed | Timeout Multiple (600 s / 540 s) | Combined Peak RSS | RSS Margin (1350 MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | **`1.0`** | `83 / 83` | `0` | `64.86 s` | `9.25×` / `8.33×` | `1076.58 MiB` | `20.25%` |
| `nop` | **`0.0`** | `0 / 2` | `0` | `< 5 s` (23 s total job) | — | — | — |

### Oracle SLA Headroom Table (All 35 Continuous Locks — Min Headroom = `22.64%`)

| Lock | Intensity (val / ceil / HR) | Detail (val / ceil / HR) | Monitor (val / ceil / HR) | Memory (val / ceil / HR) | Axial (val / ceil / HR) |
|---|---|---|---|---|---|
| **Standard** | `3.11e-7` / `1.51e-6` (`79.4%`) | `2.26e-5` / `1.20e-4` (`81.2%`) | `1.08e-5` / `1.70e-5` (`36.4%`) | `1.84e-6` / `2.38e-6` (`22.6%`) | `4.63e-7` / `1.87e-6` (`75.2%`) |
| **Cortical** | `3.50e-7` / `7.00e-7` (`50.0%`) | `5.50e-5` / `1.39e-4` (`60.5%`) | `3.90e-6` / `8.10e-6` (`51.8%`) | `2.83e-6` / `6.51e-6` (`56.6%`) | `5.08e-7` / `7.74e-7` (`34.4%`) |
| **Focal** | `5.08e-7` / `2.01e-6` (`74.7%`) | `2.92e-5` / `1.33e-4` (`78.1%`) | `1.48e-5` / `2.11e-5` (`30.0%`) | `1.57e-6` / `2.57e-6` (`39.1%`) | `7.09e-7` / `2.48e-6` (`71.4%`) |
| **Thick** | `3.55e-7` / `1.28e-6` (`72.3%`) | `2.86e-5` / `8.61e-5` (`66.8%`) | `1.14e-5` / `1.72e-5` (`33.9%`) | `1.43e-6` / `1.92e-6` (`25.6%`) | `5.13e-7` / `1.77e-6` (`71.0%`) |
| **Noisy** | `1.03e-6` / `3.76e-6` (`72.7%`) | `2.21e-5` / `7.36e-5` (`70.0%`) | `3.86e-5` / `6.61e-5` (`41.5%`) | `1.15e-6` / `1.72e-6` (`32.9%`) | `1.46e-6` / `4.90e-6` (`70.3%`) |
| **Multiscale** | `5.53e-7` / `2.57e-6` (`78.5%`) | `3.12e-5` / `1.21e-4` (`74.2%`) | `9.12e-6` / `3.77e-5` (`75.8%`) | `1.63e-6` / `2.62e-6` (`38.0%`) | `7.69e-7` / `2.55e-6` (`69.9%`) |
| **Pooled** | `3.76e-7` / `1.65e-6` (`77.2%`) | `2.26e-5` / `9.34e-5` (`75.8%`) | `8.49e-6` / `2.05e-5` (`58.6%`) | `1.23e-6` / `2.34e-6` (`47.6%`) | `5.32e-7` / `2.01e-6` (`73.5%`) |

All Docker hygiene checks passed: manual verify image `bmebench-b-bme-191-miccai-wavedit-distribution-aware:verify` removed, zero orphaned containers, zero `__pycache__` artifacts in `tasks/`.
