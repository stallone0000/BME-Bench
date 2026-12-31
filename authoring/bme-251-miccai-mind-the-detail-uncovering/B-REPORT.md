# Role B Blind Independent Grader & Verification Report (Round 1)

- **Task ID**: `bme-251-miccai-mind-the-detail-uncovering` (`T02_BIIP_TECH`, `imaging-gpu` base image, CPU execution)
- **Verdict**: `ready_for_c`
- **Harbor 0.28.0 Double Baseline**: `oracle = 1.0` (`41/41` passed, `0` exceptions, `28.84 s` verifier runtime, `2146.68 MiB` peak memory) | `nop = 0.0` (`21/41` passed, `20` failed, `0` exceptions, `25.37 s`)
- **Wrong Controls Tested**: `6/6` failed `0.0` decisively (including two strong classical/IRLS-L1 baselines and the archived Round-0 winning strategy)

---

## 1. Blind Pre-Check & Real-BME-Systems Audit

Before designing or running any tests, only the agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected; `solution/` was never opened prior to freezing the independent verifier.

- **Public Handoff Integrity**: All 8 SHA-256 digests in `PUBLIC-HANDOFF.md` matched byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks**: Full regex scan across `instruction.md`, `task.toml`, `environment/`, and `tests/` confirmed zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, hostnames, usernames, or mirror URLs (`CLEAN_ZERO_LEAKS`), and zero `__pycache__` artifacts.
- **Container Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-imaging-gpu:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Confirmed genuine multi-coil parallel MRI (`MulticoilMRI` SENSE forward/adjoint/k-space-replacement operator + 5-iteration CG data consistency in `physics.py` and `engine.py`) coupled with the counterfactual/diverse-hypothesis ROI search loop (`Search.start` + 4× `Search.update` with autograd through CG-DC). Not a toy puzzle or generic `model.fit()`.
- **Contract Clarity**: `CONTRACT.md` unambiguously specifies tensor shapes/dtypes, centered orthonormal 2D FFT conventions, generative physics (`T = P + drift*P + disp·∇P + Q + D`, reference phasor `exp(i arg P)`, heteroscedastic line noise), double-precision loss formulas, per-stratum/pooled acceptance bounds, hard per-image limits (`||Z-P|| <= 2.49`, `||AZ-y|| <= 0.258`), 4 extra probes, replay tolerance (`<= 1e-4`), timeouts, and memory ceiling (`<= 3072 MiB`).

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Implemented cleanly from scratch strictly from `CONTRACT.md` with no `tests/Dockerfile` (Harbor 0.28.0 main-container verifier):

- `tests/test.sh`: Creates `/logs/verifier`, installs an `EXIT` trap guaranteeing `results.json` and `reward.txt` (`0.0` fallback on crash/timeout), forces single-thread BLAS/Torch env vars, and invokes `run_verifier.py`.
- `tests/hidden_gen.py`: Deterministic independent synthetic follow-up knee MRI generator (fixed seeds `20260501 + stratum*10000 + idx`) generating 192 main slices (`H=96, W=128`, 4 strata × 48 slices) plus 4 extra probes:
  - **Stratum 1 (`stratum_1_uneven_multicoil`)**: 4 coils, 21–24 uneven variable-density lines (6–8 ACS), 3–4 active boxes, moderate row overlap, mild-moderate noise (`0.00130–0.00158` RMS, 0–1 outlier lines up to 2.0×).
  - **Stratum 2 (`stratum_2_asymmetric_dense_phase`)**: 3 coils, 17–19 asymmetric partial-Fourier-biased lines (5–6 ACS), 3–5 active boxes, stronger curved/asymmetric local off-resonance phase `Q`, noise `0.00148–0.00185` RMS + 1–2 outlier lines (1.6–2.2×).
  - **Stratum 3 (`stratum_3_heteroscedastic_outliers`)**: 3–4 coils, 19–22 uneven/asymmetric lines (6–8 ACS), high row overlap, severe heteroscedastic noise (`0.00180–0.00225` RMS + 2–3 corrupted lines at 2.0–2.8× typical RMS).
  - **Stratum 4 (`stratum_4_periodic_aliasing_folding`)**: 3 coils, 17–19 nearly-periodic coherent-aliasing lines (5–6 ACS), heavy 3-box-per-band row folding, strongest smooth multiplicative drift and residual registration displacement, narrow curved/asymmetric foci (`0.95–1.78 px`), strong `Q` (`0.28–0.47`), noise `0.00205–0.00255` RMS + 1–2 outlier lines (1.9–2.8×).
  - **4 Extra Probes**: `probe_boundary_boxes` (boxes touching all four image edges), `probe_wrapped_phase` (multi-cycle wrapped background phase crossing `±π`), `probe_thin_focus` (thin focus of width `0.56 px`), and `probe_box_reordering` (permuted box ordering of a main slice).
- `tests/worker_runner.py`: Isolated fresh-process worker running in a clean temporary sandbox containing only byte-checked `engine.py`, `physics.py`, and candidate `method.py` with `torch.set_num_threads(1)` and single-thread BLAS. Verifies genuine `Search` hook execution (`1` init, `1` `start()`, `4` `update()` per slice), detects monkey-patching of `engine`/`physics`, enforces read-only input immutability, and rejects stray sandbox files.
- `tests/run_verifier.py`: Orchestrates 8 verification families (41 checks total):
  1. `integrity_and_anti_bypass` (4 checks: SHA-256 of `engine.py`/`physics.py`, `method.py` presence, clean tamper-free execution of both parallel 96-slice main workers)
  2. `stratum_1_uneven_multicoil` (6 checks: 5 double-precision losses + hard limits)
  3. `stratum_2_asymmetric_dense_phase` (6 checks)
  4. `stratum_3_heteroscedastic_outliers` (6 checks)
  5. `stratum_4_periodic_aliasing_folding` (6 checks)
  6. `pooled_acceptance_sla` (5 checks: equal mean across 4 strata)
  7. `determinism_and_isolation_replays` (2 checks: fresh-process 6-slice reverse batch replay within 120s and 1-slice isolated replay within 60s, max `complex64` Euclidean diff minimized over pair ordering `<= 1e-4`)
  8. `edge_probes_and_resource_budget` (6 checks: 4 extra probes hard limits within 120s, cgroup/50ms-sampled peak memory `<= 3072 MiB`, total wall-clock `<= 600 s`)

---

## 3. Discrimination Wrong-Control Matrix

All 6 controls were executed privately inside Docker (`--rm --cpus=2 --memory=4g`, single-thread worker BLAS/Torch) from `authoring/bme-251-miccai-mind-the-detail-uncovering/b-controls/` (and `a-controls/r0_winner/method.py`) against the frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Detail (`<=0.0665`) | Pooled Edge (`<=0.149`) | Pooled Spill (`<=0.243`) | Pooled Bracket (`<=0.0373`) | Pooled Residual (`<=0.185`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter `method.py` | **0.0** | 21 / 41 | 5 (S1–S4, Pool) | 0.7161 | 0.8324 | 0.5630 | 0.8141 | 0.1266 |
| `ctrl2_bypass` | Monkey-patches `engine._data_consistent` | **0.0** | 5 / 45 | 8 (all; `tamper_detected`) | N/A | N/A | N/A | N/A | N/A |
| `ctrl3_decoupled` | Box magnitude-gradient ascent ignoring phase/drift/DC | **0.0** | 21 / 41 | 5 (S1–S4, Pool) | 0.6860 | 0.8182 | 0.6251 | 0.6270 | 0.1153 |
| `ctrl4_strong_baseline` | Full clean row-decoupled multicoil + drift/disp + complex `D/Q` + 2D Laplacian Tikhonov + sign-opt DC-precompensated CG bracketing | **0.0** | 21 / 41 | 5 (S1–S4, Pool; fails 4 axes/scope) | 0.2979 | 0.5903 | 0.2811 | 0.1561 | 0.1183 |
| `ctrl5_r0_winner` | Archived Round-0 winning strategy (`a-controls/r0_winner/method.py`) | **0.0** | 17 / 41 | 5 (S1–S4, Pool; fails all 5 pooled axes) | 0.6055 | 0.6938 | 0.5547 | 0.2049 | 0.2002 |
| `ctrl6_strong_irls_l1` | Upgraded non-parametric solver with IRLS heteroscedastic line reweighting + smooth L1 sparsity + sign consistency + DC-precompensated bracketing | **0.0** | 21 / 41 | 5 (S1–S4, Pool; fails 4 axes/scope) | 0.3921 | 0.5494 | 0.3136 | 0.3231 | 0.1192 |

Every wrong control—including both genuinely competent classical/IRLS-L1 baselines and the archived Round-0 winning strategy—fails decisively with `reward = 0.0` across 5–8 families.

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

- **Harbor `oracle`**: `reward = 1.0`, `41/41` passed, `0` Harbor exceptions, verifier elapsed **`28.837 s`** (`verifier.timeout_sec = 600.0 s` is **`20.8×`** oracle verify time, exceeding `>= 4×`), peak memory **`2146.68 MiB <= 3072 MiB`**.
- **Harbor `nop`**: `reward = 0.0`, `21/41` passed (`20` failed across S1–S4 & Pool), `0` Harbor exceptions, verifier elapsed **`25.374 s`**, peak memory **`2030.72 MiB`**.
- **Replay Determinism (Oracle)**: `reverse_batch_6_slices = 0.000e+00 <= 1e-4`, `isolated_single_slice = 0.000e+00 <= 1e-4`.
- **Extra Probes (Oracle)**:
  - `probe_boundary_boxes`: `max_dp = 1.4241 <= 2.49`, `max_res = 0.1182 <= 0.258`
  - `probe_wrapped_phase`: `max_dp = 1.6716 <= 2.49`, `max_res = 0.1223 <= 0.258`
  - `probe_thin_focus`: `max_dp = 1.3142 <= 2.49`, `max_res = 0.0939 <= 0.258`
  - `probe_box_reordering`: `max_dp = 1.3546 <= 2.49`, `max_res = 0.1071 <= 0.258`

### Oracle Continuous SLA Headroom (All 25/25 `>= +16.19%`)

| Scope | Detail (val / lim / headroom) | Edge (val / lim / headroom) | Spill (val / lim / headroom) | Bracket (val / lim / headroom) | Residual (val / lim / headroom) | Hard Limits (`dp<=2.49`, `res<=0.258`) |
|---|---|---|---|---|---|---|
| **Stratum 1** | 0.0361 / 0.0516 (**+29.98%**) | 0.0841 / 0.1215 (**+30.79%**) | 0.1885 / 0.2440 (**+22.74%**) | 0.0293 / 0.0405 (**+27.64%**) | 0.1130 / 0.1740 (**+35.08%**) | `dp=1.568`, `res=0.127` |
| **Stratum 2** | 0.0426 / 0.0618 (**+31.14%**) | 0.0915 / 0.1415 (**+35.32%**) | 0.1688 / 0.2360 (**+28.46%**) | 0.0275 / 0.0338 (**+18.65%**) | 0.0911 / 0.1550 (**+41.20%**) | `dp=1.818`, `res=0.113` |
| **Stratum 3** | 0.0548 / 0.0737 (**+25.62%**) | 0.1276 / 0.1640 (**+22.19%**) | 0.2063 / 0.2510 (**+17.81%**) | 0.0333 / 0.0397 (**+16.19%**) | 0.1505 / 0.2280 (**+33.99%**) | `dp=1.732`, `res=0.202` |
| **Stratum 4** | 0.0664 / 0.0850 (**+21.84%**) | 0.1436 / 0.1830 (**+21.53%**) | 0.2047 / 0.2620 (**+21.87%**) | 0.0293 / 0.0390 (**+24.88%**) | 0.1357 / 0.2000 (**+32.17%**) | `dp=1.848`, `res=0.150` |
| **Pooled** | 0.0500 / 0.0665 (**+24.83%**) | 0.1117 / 0.1490 (**+25.03%**) | 0.1921 / 0.2430 (**+20.95%**) | 0.0298 / 0.0373 (**+19.99%**) | 0.1226 / 0.1850 (**+33.75%**) | All 192 main + 4 probes PASS |

Minimum continuous headroom across all 25 SLA cells is **`+16.19%`** (`stratum_3_bracket`), with pooled binding axes squarely in the `+19.99%–+25.03%` range. Temporary verification Docker image `bmebench-b-bme-251-miccai-mind-the-detail-uncovering:verify` has been removed cleanly.
