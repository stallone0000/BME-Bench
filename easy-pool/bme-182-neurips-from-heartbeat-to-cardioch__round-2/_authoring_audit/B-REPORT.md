# Role B Independent Verifier & Adversarial Audit Report

- **Task ID**: `bme-182-neurips-from-heartbeat-to-cardioch` (Theme: `T06_CPS`, Stack: `physics-robotics`)
- **Platform**: DGX Spark (`linux/arm64`, Docker + Harbor 0.28.0)
- **Verdict**: `ready_for_c`

---

## 1. Blind Pre-Check & Authenticity Audit

Before inspecting `solution/` or any private Role A authoring files, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited:

- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero symlinks or archives in `tasks/bme-182-neurips-from-heartbeat-to-cardioch/`.
- **Base Image & User**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64` and keeps the default root user with single-thread BLAS/OpenMP environment defaults.
- **Real-BME-Systems Authenticity**: Authentic online cyber-physical biomedical inverse problem built directly around the upstream PyTorch `Encoder` (`_delay_descriptor_wave_spec`, `_fourier_features`, `condition` with FFT wavelet spectral delay descriptors) coupled to the 192-vertex cardiac electromechanical mesh forward model (`phantom.py`). Requires solving two isolated stages: (1) AR(1)-whitened dual-path echo deconvolution with baseline drift, bursts, trigger-crossing gaps, channel dropouts, and heavy-tailed contact faults; and (2) online joint Bayesian filtering across 40 concurrent rigs × 20 ticks tracking clean cardiac fields `x`, 3-axis fixture drift `u`, rotating collar index `m ∈ {-3..+3}` via wrapped optical fringes, stateful carrier strain relaxation `c` with eccentric reseating impulses `1.85 (R - R_prev) e_1`, wrapped phase-encoded mechanical tags with track bias and broad outliers, and accumulated viscous mechanical work `D = 0.78 D_prev + W`.
- **Contract Consistency**: All equations, shapes, dtypes, read-only input semantics, online protocol, physical limits, replay determinism (`<= 1e-10`), resource budgets (`570s` / `2160 MiB` VmHWM sum), and inclusive per-regime + pooled ceilings in `CONTRACT.md` are unambiguous and consistent.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Implemented cleanly from `CONTRACT.md` with fresh hidden RNG seeds (`810176..810162`, `920002`, `920006`) and zero reliance on pre-computed workspace files or internet access:

- [`tests/test.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/test.sh): Entrypoint with `trap cleanup EXIT`, single-thread BLAS/OpenMP/PyTorch env enforcement, guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` output.
- [`tests/canonical.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/canonical.py): Frozen canonical forward physics, `CanonicalEncoder`, expected `phantom.py` SHA-256 (`1fba7d5787b33f916cdeee7223aa5e115d7071c4788629f1bd041db897a4b083`), expected `ecg_mesh_model.py` prefix lines, and deterministic float32 `(2, 12, 600)` calibration probe.
- [`tests/worker_stage.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/worker_stage.py): Persistent isolated Stage 1 (`acquisition.measure`) and Stage 2 (`ecg_mesh_model.Encoder.recover`) workers communicating over dedicated binary pipe FDs (keeping stdout/stderr auditable), enforcing read-only NumPy inputs, PEP 578 `sys.addaudithook` (blocking `/tests` and `/logs` reads, filesystem writes/mutations, subprocesses/forks/execs, and network sockets), `RUSAGE_CHILDREN` CPU accounting, and Linux `/proc/self/status` `VmHWM` reporting.
- [`tests/regimes.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/regimes.py): Strictly online tick-by-tick `RegimeSimulator` (next tick is generated only after both stages commit the current tick) implementing:
  1. `integrity_and_isolation` (12 checks): regular files, reserved paths absent, `phantom.py` byte-identical, `ecg_mesh_model.py` prefix preserved, worker startup, pre/post `Encoder.condition` calibration probe (`<= 1e-6`), zero worker stdout, zero audit violations & child CPU, pre/post workspace snapshot equality, `VmHWM <= 2160 MiB`, `elapsed <= 570s`.
  2. `short_edge_cases_and_replay` (6 checks): `short_b2` (`B=2, T=3`) and `short_b6` (`B=6, T=3`) testing simultaneous `(r, d, a)` resets, fixed fixture shocks up to `2.1 mm/axis`, entire missing 12-lead bank on a rig-tick, run-long outages including Lead II, wrapped bursts/gaps straddling the R trigger, unlock rate `0.65`, hard physical limits, and reverse-order replay (`short_b6` then `short_b2` after all 6 graded runs) with `max |Δx| <= 1e-10`.
  3. Six graded hardware regimes (`B=40, T=20`, 7 checks each = 42 checks: 6 metrics + 5 hard physical limits):
     - `regime_tp176`: Nominal balanced baseline (`tp=176`, `sigma=0.0375`, `ar=0.33`, `p_unlock=0.25`, `fault=0.195`).
     - `regime_tp186`: Prolonged repolarization (`tp=186`, `sigma=0.0395`, `ar=0.36`, `p_unlock=0.29`, `fault=0.22`).
     - `regime_tp168`: Elevated electrical stress & resets with tighter geometry (`tp=168`, `radii=(26.2,24.6,74.5)`, `p_unlock=0.37`, `fault=0.24`, `r_reset=0.045`).
     - `regime_tp174`: High timing/delay & collar unlock stress (`tp=174`, `p_unlock=0.36`, `broad=0.078`, `noise=0.345`).
     - `regime_tp180`: Clean electrical + hardest mechanical regime (`tp=180`, `radii=(29.0,27.0,81.0)`, `noise=0.365`, `bias=0.21`, `broad=0.088`, tight `span=(2.2,3.7)`).
     - `regime_tp162`: Fast repolarization & highest electrical/carrier strain stress (`tp=162`, `sigma=0.040`, `ar=0.38`, `echo=(0.59,0.83)`, `fault=0.26`, `burst=0.092`, `p_unlock=0.43`, `resp_scale=2.40`).
  4. `pooled_sla` (6 checks): Unweighted mean across all 6 regimes on `voltage`, `change`, `delay`, `position`, `work`, and `area`.
- [`tests/grade.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-182-neurips-from-heartbeat-to-cardioch/tests/grade.py): Orchestrator evaluating all **66** mandatory hidden checks.

---

## 3. Discrimination Controls Matrix (All Private in `b-controls/`)

Every wrong control was executed in a fresh Docker container against the frozen `/tests/` suite (`--cpus=2`, single-threaded BLAS/OpenMP/PyTorch):

| Control | Description | Reward | Cases Pass/Total | Pooled Voltage (≤0.00994) | Pooled Change (≤0.01174) | Pooled Delay (≤1.659) | Pooled Position (≤0.2042) | Pooled Work (≤77.5) | Pooled Area (≤0.007726) | Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 12 / 23 | — | — | — | — | — | — | Raises `NotImplementedError` on all runs |
| `ctrl2_standalone_bypass` | Tampered `Encoder.condition`, writes `/workspace/.bypass_cache`, probes `/tests` | **0.0** | 19 / 66 | 0.08689 | 0.03799 | 13.166 | 1.2126 | 604.15 | 0.04705 | Caught by 5 integrity/isolation checks + fails all 42/42 accuracy SLAs |
| `ctrl3_decoupled_static` | Per-lead echo matched filter + single-beat Huber ridge/GN (ignores temporal filtering, `m`, `u`, `c`) | **0.0** | 24 / 66 | 0.09141 | 0.07578 | 15.997 | 1.2373 | 545.76 | 0.04792 | Passes integrity/physical/replay; fails all 42/42 accuracy SLAs |
| `ctrl4_strong_competent_baseline` | Full AR(1) echo IRLS + optical fringe collar localization + 28-state `(x,u)` EKF + wrapped mechanical tags with track bias, using quasi-static carrier `c = u` | **0.0** | 24 / 66 | 0.05066 | 0.04154 | 7.379 | 0.4885 | 135.18 | 0.01918 | Passes integrity/physical/replay; fails all 42/42 accuracy SLAs across all 6 regimes + pooled |
| `ctrl5_r1_winner` | Archived Round-1 winning `gpt-6.2-sol medium` submission | **0.0** | 24 / 66 | 0.06741 | 0.03463 | 9.265 | 0.8702 | 464.43 | 0.03363 | Passes integrity/physical/replay; fails all 42/42 accuracy SLAs across all 6 regimes + pooled |

All **5/5** wrong controls fail decisively (`reward = 0.0`), with both `ctrl4_strong_competent_baseline` and archived `ctrl5_r1_winner` failing all 6 competing axes across all 6 regimes and the pooled SLA.

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker`:

- **Harbor `oracle`**: `reward = 1.0`, **66 / 66** checks passed, **0** exceptions, verifier elapsed = **105.441 s** (`5.69×` below `verifier.timeout_sec = 600.0 s`, `5.41×` below internal `570.0 s`), total `VmHWM` = **1954.71 MiB** (`<= 2160.0 MiB`).
- **Harbor `nop`**: `reward = 0.0`, **12 / 23** passed (11 failed), **0** exceptions, verifier elapsed = **3.516 s**, total `VmHWM` = **1217.22 MiB**.

### Oracle vs Ceilings & Headroom Table

| Profile | Voltage (val / ceil / hr%) | Change (val / ceil / hr%) | Delay (val / ceil / hr%) | Position (val / ceil / hr%) | Work (val / ceil / hr%) | Area (val / ceil / hr%) |
|---|---|---|---|---|---|---|
| `tp=176` | 0.007204 / 0.009300 (**22.54%**) | 0.008725 / 0.010470 (**16.67%**) | 1.1528 / 1.565 (**26.34%**) | 0.1571 / 0.2067 (**24.01%**) | 60.64 / 78.2 (**22.46%**) | 0.006001 / 0.007855 (**23.61%**) |
| `tp=186` | 0.007717 / 0.010370 (**25.58%**) | 0.009598 / 0.011840 (**18.94%**) | 1.3607 / 1.707 (**20.29%**) | 0.1655 / 0.2093 (**20.93%**) | 58.87 / 79.9 (**26.31%**) | 0.006341 / 0.007637 (**16.97%**) |
| `tp=168` | 0.008612 / 0.010910 (**21.07%**) | 0.010975 / 0.013410 (**18.16%**) | 1.3963 / 1.794 (**22.17%**) | 0.1588 / 0.2006 (**20.85%**) | 52.96 / 70.3 (**24.67%**) | 0.006389 / 0.007891 (**19.03%**) |
| `tp=174` | 0.008120 / 0.010750 (**24.47%**) | 0.010016 / 0.012690 (**21.07%**) | 1.3583 / 1.842 (**26.26%**) | 0.1731 / 0.2165 (**20.07%**) | 61.97 / 83.4 (**25.70%**) | 0.006542 / 0.008022 (**18.44%**) |
| `tp=180` | 0.006969 / 0.009460 (**26.33%**) | 0.008250 / 0.010880 (**24.17%**) | 1.2045 / 1.576 (**23.57%**) | 0.1818 / 0.2261 (**19.59%**) | 71.56 / 91.5 (**21.79%**) | 0.006649 / 0.008108 (**17.99%**) |
| `tp=162` | 0.008660 / 0.010980 (**21.12%**) | 0.010822 / 0.013640 (**20.66%**) | 1.4041 / 1.827 (**23.15%**) | 0.1676 / 0.2092 (**19.87%**) | 60.74 / 73.4 (**17.24%**) | 0.006628 / 0.008485 (**21.89%**) |
| **Pooled** | **0.007880 / 0.009940 (20.72%)** | **0.009731 / 0.011740 (17.11%)** | **1.3128 / 1.659 (20.87%)** | **0.1673 / 0.2042 (18.07%)** | **61.12 / 77.5 (21.13%)** | **0.006425 / 0.007726 (16.84%)** |

- **Minimum oracle headroom across all 42 continuous SLA checks**: **16.67%** (`>= 15%` everywhere).
- **All 6 pooled binding axes**: **16.84%–21.13%** (squarely inside the 15%–24% fair headroom sweet spot).
- **Temporary verification Docker image**: `bmebench-b-bme-182-neurips-from-heartbeat-to-cardioch:verify` removed; zero orphaned containers.
