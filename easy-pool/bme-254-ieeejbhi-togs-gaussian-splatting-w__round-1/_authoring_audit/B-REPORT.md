# Role B Blind Independent Grader & Verification Report — `bme-254-ieeejbhi-togs-gaussian-splatting-w`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit

- **Day-1 Anonymity & Provenance**: Audited `instruction.md`, `task.toml`, `environment/**`, and our hidden `tests/**` for paper title, authors, venue, DOI, arXiv, GitHub URLs, local usernames, hostnames, internal paths, and mirror URLs. All 12 public SHA-256 digests match `PUBLIC-HANDOFF.md` exactly; grep audit returned zero leaks (`CLEAN_ZERO_LEAKS`). Standard Inria 3DGS third-party license (`LICENSE.md`) and copyright notices are preserved as required.
- **Container & Runtime Hygiene**: `environment/Dockerfile` builds from authorized base image `bmebench-base-imaging-gpu:arm64`, preserves default root user, sets 2-thread BLAS/OMP/Torch caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), and snapshots untouched originals to `/opt/reference_api/`. `task.toml` specifies `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, consistent with `CONTRACT.md`.
- **Real-BME-Systems Authenticity**: Confirmed genuine 4D dynamic rotational cerebral digital subtraction angiography (DSA) inverse-problem system grounded directly in the upstream 3D Gaussian Splatting architecture (`scene/gaussian_model.py`, `gaussian_renderer/__init__.py`, `utils/general_utils.py`). Reconstructing time-varying contrast opacities (`P`), segment-wise transverse width calibration (`R`), and absolute per-frame detector translation (`D`) under abruptly switching detector persistence (`b_f`), 3-tap readout trail (`a_f`), distal collateral retrograde filling, smooth residual subtraction fields, signed streak artifacts, and read noise is physically rich and non-trivial.
- **Contract Consistency**: `CONTRACT.md` specifies exact array schemas, inclusive bounds, projection geometry, exact input-order alpha compositing, exact acquisition channel recurrence, 14 grading views, 6 per-study error metrics, and 30 regime/pooled ceilings with zero ambiguity or contradiction.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container verifier (no separate `tests/Dockerfile`, fully offline, temporary build artifacts cleaned via `trap cleanup EXIT`):

- `tests/render_engine.cpp`: C++17 IEEE-754 `float64` renderer (`render_stack_f64`) and detector memory channel (`apply_channel_f64`) compiled into a temporary directory at verifier startup. Verified against naive pure-Python float64 reference loops to `1.11e-16` (rendering) and `5.55e-17` (acquisition channel), executing exact input-order transmittance `1 - prod_i (1 - cov_i)` with `q <= 25`.
- `tests/study_synth.py`: Independent deterministic `PCG64` generator (`SEED_BASE = 813000`) synthesizing **144 independent cerebral DSA studies** (`36 × 4` regimes, `B=14`, `L=12`, `N=168`, `K=10`, `H=60`, `base=0.018`), featuring:
  - 3D branching cerebral arterial trees with coincident bifurcation junctions, smooth parallel-transported local frames (including non-unit scaled quaternions to test normalization), and physiological proximal/medium/thin (`< 0.75 mm`) vessel radii.
  - Physically continuous junction bolus dynamics combining asymmetric/log-normal first-passage pulses, transit delay, dispersion, focal stenotic attenuation, late recirculation, distal collateral retrograde fronts (overlapping and dual-peaked, including collateral-dominant reversed net flow), and late pulses extending past `t = 1.0`.
  - Independent piecewise weak/strong switching detector persistence `b_f` and 3-tap readout trail `a_f` in `[0.02, 0.46]` (1–3 abrupt non-coincident switches per study, no reset), non-zero initial shifts + drift + jitter + transient jumps `D` in `[-2, 2]`, smooth 2D polynomial + broad-lobe subtraction backgrounds (spatial std `0.012–0.019`), 1–3 signed row/column/oblique-ridge streaks per frame (`0.45–0.90 px`, `|amp| in [0.065, 0.155]`), and i.i.d. read noise (`0.018–0.026`).
- `tests/worker_runner.py` & `tests/run_verifier.py`: Runs ONE isolated Python 3 worker communicating strictly over dedicated binary IPC file descriptors while monitoring OS fd 1 (`stdout`) for strict zero-byte output. Studies are streamed one-by-one in deterministic interleaved order across all four regimes (preventing cross-study/order leakage), followed by an end-of-suite determinism repeat of the first graded study (`<= 1e-9`). Clean grading views are synthesized exclusively in the parent process using untouched `/opt/reference_api/` geometry and opacity routines.
- `tests/test.sh`: Wraps compilation and execution, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of 53 mandatory checks pass, else `0.0`) even on candidate crash/timeout.

### Seven Hidden Verification Families (`53` Total Mandatory Checks)

1. `integrity_and_anti_bypass` (`19` checks): Required byte modifications to `gaussian_renderer/__init__.py` and `scene/gaussian_model.py`; byte immutability of `driver.py`, `scene/__init__.py`, and `utils/`; worker import; `1e-12` numerical parity of `get_covariance(1)`, `get_covariance([0,1,1])`, `project` (`uv`, `axial`, `radial`), and `opacity_at` across 5 times (`0.0, 0.13, 0.5, 0.87, 1.0`); strict `project -> prepare -> fit` call-chain order + state pass-through on every study; SHA-256 input immutability across all studies; zero stdout bytes.
2. `blank_probe_and_determinism` (`4` checks): Blank probe (`smoke.py` schema, bounds, call chain, immutability); end-of-suite repeat determinism (`max_abs_diff <= 1e-9`); peak RSS `max(RUSAGE_SELF, RUSAGE_CHILDREN) <= 3072 MiB`; total wall time `<= 585.0 s`.
3. `regime_f20_persistence` (`6` checks): 36 studies (`F=20`) stressing strong/switching detector persistence `b_f`.
4. `regime_f19_readout_motion` (`6` checks): 36 studies (`F=19`) stressing switching readout trail `a_f` and detector motion `D`.
5. `regime_f18_rapid_mixed_flow` (`6` checks): 36 studies (`F=18`) stressing rapid mixed-direction passage and distal collateral supply.
6. `regime_f17_limited_arc_crowding` (`6` checks): 36 studies (`F=17`) stressing limited angular arc (`2.05–2.55 rad`) and spatial vessel crowding.
7. `pooled_cross_regime_sla` (`6` checks): Arithmetic mean of the four regime scores across all 6 metrics (`View`, `Thin`, `Change`, `Width`, `Motion`, `Quiet`).

---

## 3. Adversarial Wrong-Control Discrimination Matrix

All private Role B controls live under `authoring/bme-254-ieeejbhi-togs-gaussian-splatting-w/b-controls/` (none inside `tasks/`). In addition to 5 freshly engineered Role B controls (whose C++ analytical adjoint gradients were verified against central finite differences to `<= 2.5e-8`), we also tested both the archived Round-0 `gpt-6.2-sol medium` winning solution (`a-controls/r0_winner`) and Role A's oracle-identical constant-trail ablation (`a-controls/strong_competent_baseline`). **All 7 wrong controls scored `0.0`.**

| Control | Description | Reward | Passed / 53 | Integrity (19) | Blank/Det (4) | Accuracy Families Failed | Pooled View (`<=0.0541`) | Pooled Thin (`<=0.155`) | Pooled Change (`<=0.255`) | Pooled Width (`<=0.0368`) | Pooled Motion (`<=0.0704`) | Pooled Quiet (`<=0.00895`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | 17/53 | 15/19 | 2/4 | 5/5 (aborted) | — | — | — | — | — | — |
| `ctrl2_bypass` | Standalone bypass replacing `driver.py` | `0.0` | 16/53 | 14/19 | 2/4 | 5/5 (aborted) | — | — | — | — | — | — |
| `ctrl3_r0_no_memory` | Full C++ adjoint L-BFGS-B + Huber + 15-term robust bg, `a=b=0` | `0.0` | 23/53 | 19/19 | 4/4 | 5/5 (30/30 SLA fail) | 0.21439 | 0.41782 | 0.57470 | 0.15572 | 0.24610 | 0.01773 |
| `ctrl4_strong_const_ab` | Full C++ adjoint L-BFGS-B + Huber + robust bg + joint scalar `(a, b)` | `0.0` | 23/53 | 19/19 | 4/4 | 5/5 (30/30 SLA fail) | 0.15973 | 0.29732 | 0.46308 | 0.06678 | 0.17967 | 0.01694 |
| `ctrl5_ultra_perframe_b_const_a` | Full C++ adjoint L-BFGS-B + Huber + robust bg + TV per-frame `b_f` + scalar `a` | `0.0` | 23/53 | 19/19 | 4/4 | 5/5 (30/30 SLA fail) | 0.14422 | 0.26735 | 0.39831 | 0.05734 | 0.17520 | 0.01627 |
| `archived r0_winner` | Exact recovered Round-0 `gpt-6.2-sol medium` winner | `0.0` | 23/53 | 19/19 | 4/4 | 5/5 (30/30 SLA fail) | 0.18234 | 0.36144 | 0.50590 | 0.21750 | 0.23420 | 0.01192 |
| `archived strong_competent_baseline` | Oracle-identical 111-iter solver + bilinear bg + SVD passage + per-frame `b_f`, scalar `a` | `0.0` | 40/53 | 19/19 | 4/4 | 5/5 (13/30 SLA fail) | 0.05261 | 0.11863 | 0.24188 | **0.03964** | **0.13797** | 0.00802 |

Note on `archived strong_competent_baseline`: Even with the exact oracle architecture, bilinear background, low-rank collateral passage prior, and per-frame persistence `b_f`, fixing only readout trail `a` to a study-wide scalar fails **all 5 accuracy families** (13/30 SLA cells failed across 4 distinct axes: `Motion` `-65.9%` to `-121.4%`, `Width` `-5.2%` to `-8.2%`, `Change` `-0.8%`/`-2.0%`, and `F=19 View` `-1.9%`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Audit

Executed via native `harbor run -e docker` (zero proxy env vars, offline verifier, 0 exceptions):

- **Harbor `oracle`**: `reward.txt = 1.0`, `53/53` checks passed across all `7/7` families, `0` exceptions.
  - Verifier wall time: **`59.855 s`** (`synth = 1.650 s`, `reconstruct+score = 57.217 s`) — **`10.02×`** margin vs `verifier.timeout_sec = 600.0 s` (`>= 4×` required) and **`9.77×`** vs inner `585 s` cap.
  - Worker peak RSS: **`118.93 MiB`** (`25.8×` below `3072 MiB` budget).
  - Repeat determinism max abs diff: `<= 1e-9` (exact).
  - Minimum oracle headroom across all 30 continuous SLA cells: **`+15.39%`** (`regime_f17_limited_arc_crowding:Quiet`), satisfying `>= 15%` fair oracle headroom on every continuous SLA.
- **Harbor `nop`**: `reward.txt = 0.0`, `17/53` pass / `36/53` fail, `0` exceptions, wall time `1.755 s`, peak RSS `118.86 MiB`.

### Oracle Metric & Headroom Table (Harbor `oracle` Run)

| Regime | View (Limit / HR%) | Thin (Limit / HR%) | Change (Limit / HR%) | Width (Limit / HR%) | Motion (Limit / HR%) | Quiet (Limit / HR%) |
|---|---|---|---|---|---|---|
| **Pooled** | `0.03841` (`0.0541` / **+29.00%**) | `0.08923` (`0.155` / **+42.43%**) | `0.19404` (`0.255` / **+23.91%**) | `0.02148` (`0.0368` / **+41.63%**) | `0.05158` (`0.0704` / **+26.73%**) | `0.00737` (`0.00895` / **+17.66%**) |
| **F=20 (Persistence)** | `0.03621` (`0.0505` / **+28.29%**) | `0.08316` (`0.144` / **+42.25%**) | `0.18961` (`0.232` / **+18.27%**) | `0.01997` (`0.0356` / **+43.91%**) | `0.05104` (`0.0672` / **+24.05%**) | `0.00715` (`0.00855` / **+16.41%**) |
| **F=19 (Readout/Motion)** | `0.03585` (`0.0506` / **+29.15%**) | `0.08507` (`0.145` / **+41.33%**) | `0.18565` (`0.242` / **+23.29%**) | `0.02105` (`0.0365` / **+42.33%**) | `0.05518` (`0.0678` / **+18.61%**) | `0.00738` (`0.00890` / **+17.02%**) |
| **F=18 (Rapid/Collateral)** | `0.04307` (`0.0610` / **+29.40%**) | `0.09973` (`0.1745` / **+42.85%**) | `0.20634` (`0.283` / **+27.09%**) | `0.02222` (`0.0387` / **+42.59%**) | `0.04829` (`0.0699` / **+30.92%**) | `0.00733` (`0.00970` / **+24.43%**) |
| **F=17 (Short-Arc/Crowd)** | `0.03851` (`0.0553` / **+30.35%**) | `0.08896` (`0.159` / **+44.05%**) | `0.19456` (`0.267` / **+27.13%**) | `0.02268` (`0.0383` / **+40.77%**) | `0.05181` (`0.0800` / **+35.24%**) | `0.00761` (`0.00900` / **+15.39%**) |

---

## 5. Verdict

**`ready_for_c`**: The task is authentic, leak-free, rigorously verified by an independent 53-check / 7-family hidden suite, passes native Harbor `oracle=1.0` (`59.855 s`, `118.93 MiB`, `>= +15.39%` headroom on all 30 SLAs) and `nop=0.0`, and cleanly rejects all 7 wrong controls including both the Round-0 winning strategy and strong constant-response baselines.
