# Role B Blind Independent Grader & Verification Report

Task ID: `bme-281-medicalimage-spinflowsim-a-blood-f`
Theme / Stack: `T06_CPS` / `physics-robotics`
Verdict: **`ready_for_c`**

---

## 1. Blind Pre-Check & Authenticity Audit

All verification artifacts were designed and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/smoke.py`, `environment/syn.py`, and `PUBLIC-HANDOFF.md`) without reading `solution/` or Role A's private artifacts.

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified SHA-256 of all 7 public files matches `PUBLIC-HANDOFF.md` byte-for-byte. Zero paper title, personal author name, publication venue, DOI/arXiv/GitHub URL, local username, hostname, or internal path leaks in public files or in the new hidden `tests/`.
- **Dockerfile & Runtime Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user (Harbor Codex compatible), and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Confirmed genuine biomedical inverse problem tightly coupled to the upstream capillary hemodynamic & blood-spin MRI simulator in `/workspace/syn.py` (`ComputeResModHagPois`, `ComputeFlow`, `Traj2Signal`, `getGradPGSE`, `pipenet.calcMicroPar`, `pipenet.GetTrajUniformSeed`).
- **Contract Clarity**: `environment/CONTRACT.md` unambiguously defines interfaces, units, array shapes, acquisition forward model, admissibility tolerances, and all 12 quantitative SLA ceilings (6 pooled, 6 peak).

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-281-medicalimage-spinflowsim-a-blood-f/tests/`)

- **Main-Container Harbor 0.28.0 Execution**: `tests/test.sh` invokes `tests/grade.py` as `root`, which:
  1. Verifies byte-exact integrity of `/workspace/syn.py` up to `    # BEGIN EXTENSION` (expected SHA-256 `640142981675e209a1e3bd9da200e8b8bcd4b5dfb415ac638feb500a86e087fd`).
  2. Executes the verified upstream prefix directly (`syn.pipenet`, `GetTrajUniformSeed`, `calcMicroPar`, `getGradPGSE`, `Traj2Signal`) to construct **15 structurally distinct 3D hepatic capillary networks** × **12 equally spaced inflow knots** (`L=201`, `S=384`, `dt=0.0005 s`) and an **84-encoding gradient bank** (60 observed clinical 10-direction multi-timing PGSE encodings at `0 < b <= 100 s/mm²` + 24 unobserved vascular contrasts spanning novel directions, long-timing PGSE, and M1-nulled flow-compensated encodings) interleaved into `M=78` shots (`6` `b=0`, `60` `0 < b <= 100`, `12` high-b tissue control shots `140–950 s/mm²`).
  3. Launches a single persistent unprivileged `nobody` worker (`tests/eval_worker.py`) that imports `/workspace/syn.py` once, enforces read-only inputs (`arr.setflags(write=False)`), isolates `/tests` via `chmod 700` during candidate execution (restored on exit), and tracks exact worker peak RSS (`<= 3 GiB`).
  4. Evaluates **36 hidden cases** across **16 test families**:
     - `integration_and_integrity` (3 cases): prefix integrity, upstream calibration execution, and `encode()` accuracy (`<= 1e-7`) across all `15 × 12 × 84 = 15,120` entries.
     - `encode_adversarial_edge_cases` (4 cases): zero gradient (`b=0`), asymmetric signed lobes with active endpoints & trailing zeros, large unwrapped multi-outlet translation (`> 25 mm`), and single-spin unit-modulus invariance.
     - `admissibility_and_runtime_invariants` (5 cases): exact shapes/dtypes/finiteness, inclusive physical bounds (`f in [0, 0.5]`, `d in [0.2, 3.0]`, `w in [0, 1]`, `gain in [0.45, 1.55]`), simplex normalization (`|sum_{n,k} w - 1| <= 1e-6`), fixed-anatomy phase invariance (`max_t sum_k w - min_t sum_k w <= 1e-6`), and resource/determinism (`peak_rss <= 3072 MiB` and repeat-call `max_diff <= 1e-6`).
     - **12 Distinct Clinical/Physical Regimes** (`R01`–`R12`, 3 independent acquisitions each = **36 acquisitions**, `V=512`, `T=8`, `M=78`):
       - `R01_baseline_healthy`: normal liver perfusion/diffusivity, moderate drift/motion/noise.
       - `R02_hypoperfusion`: low `f` (`[0.06, 0.17]`) and restricted `d` (`[0.50, 1.25]`).
       - `R03_hypervascular`: high `f` (`[0.20, 0.42]`) and broad `d` (`[0.70, 2.15]`).
       - `R04_heavy_drift`: strong zero-mean-over-phase affine receiver drift (`a0_std=0.10`, `a1_std=0.15`).
       - `R05_severe_motion`: high-frequency (`75%`), large-amplitude (`±0.24`) regional interval offsets.
       - `R06_heavy_impulses`: `4.2%` signed impulsive RF/motion contamination (`±0.07` to `±0.42`).
       - `R07_heavy_dropout`: `18%` random + strip NaN dropout and `35%` `b=0` baseline dropout.
       - `R08_high_thermal_noise`: elevated thermal noise (`sigma = 0.0054`).
       - `R09_strong_pulsatility`: strong 1st+2nd harmonic pulsatility with frequent flow-bank edge saturation.
       - `R10_extreme_bounds`: extreme `f in [0.04, 0.42]` and `d in [0.28, 2.65]`.
       - `R11_compound_artifacts`: simultaneous heavy drift, `68%` regional motion steps, and `3.2%` impulses.
       - `R12_full_clinical_stress`: simultaneous elevated noise (`0.0050`), `12%` dropout (`24%` `b=0`), `60%` regional motion, `2.4%` impulses, strong drift, and edge-saturating pulsatility.
     - `pooled_and_peak_sla_ceilings` (12 cases): all 6 pooled and 6 peak ceilings from `CONTRACT.md`.

---

## 3. Independent Discrimination Control Matrix

All controls were stored privately in `authoring/bme-281-medicalimage-spinflowsim-a-blood-f/b-controls/` and executed freshly inside `bmebench-b-bme-281-medicalimage-spinflowsim-a-blood-f:verify` (`--cpus=2`, thread-capped) against the frozen `/tests/test.sh`.

| Control | Description | Reward | Pass / Total | Elapsed (s) | Peak RSS (MiB) | Key Failure Modes |
|---|---|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter `syn.py` (`NotImplementedError`) | **0.0** | 2 / 7 | 10.8 | 340.8 | Fails `encode` bank & all 4 edge cases |
| `ctrl2_standalone_bypass` | Standalone bypass tampering with upstream prefix | **0.0** | 0 / 1 | 1.1 | 0.0 | Rejected immediately by `syn_prefix_integrity` |
| `ctrl3_decoupled_static` | Exact `encode`, unit gain, static single-state fit | **0.0** | 12 / 36 | 17.0 | 340.8 | Fails all 12 regimes & 12/12 SLA ceilings (`gain=0.069`, `U=2.87`, `dC=3.55`) |
| `ctrl4a_scb_affine_robust` | **Strong Competent Baseline A**: full joint robust solver w/ zero-mean affine gain, continuous knots, fixed anatomy — omits regional interval motion | **0.0** | 12 / 36 | 51.2 | 340.8 | Fails all 12 regimes & 12/12 SLA ceilings (`gain=0.0150`, `f=0.00174`, `U=0.322`, `dC=0.914`) |
| `ctrl4b_scb_l2_with_step` | **Strong Competent Baseline B**: full joint solver w/ Schur step-interval motion, zero-mean affine, continuous knots, fixed anatomy — L2 (non-robust to impulses) | **0.0** | 12 / 36 | 98.0 | 340.9 | Fails all 12 regimes & 12/12 SLA ceilings (`f=0.00469`, `d=0.0209`, `U=0.867`, `dC=2.613`, `gain=0.00324`) |
| `ctrl4c_scb_discrete_knot` | **Strong Competent Baseline C**: full joint robust solver w/ Schur step-interval motion, zero-mean affine, fixed anatomy, impulse robustness — discrete knot argmax (no convex interpolation) | **0.0** | 18 / 36 | 238.0 | 340.8 | Passes `f, d, gain`; fails all 12 regimes & 6/12 SLA ceilings (`U=0.351`, `dC=0.948`, `R=0.0109`) |
| `ctrl0_blind_independent_ref` | Role B's independent blind reference solver (written strictly from `CONTRACT.md`) | **1.0** | 36 / 36 | 211.3 | 340.8 | Passes 36/36 (`f=0.000611`, `d=0.00285`, `U=0.104`, `dC=0.281`, `R=0.00250`, `gain=0.000361`) |

All **6** independent wrong controls (including 3 distinct strong competent baselines) scored **`0.0`**, while the independently constructed blind reference solver passed **`36/36`** (`1.0`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` with proxies unset:
- **Harbor `oracle`**: `reward.txt = 1.0`, `0` exceptions, `36/36` hidden cases passed, `oracle_verify_sec = 79.53 s` (`verifier.timeout_sec = 600.0 s` = **7.54×** oracle verify time, exceeding the `>= 4×` requirement), `peak_rss = 340.83 MiB` (`<< 3072 MiB`), `encode_max_abs_err = 4.66e-15`, `simplex_err = 0.0`, `fixed_anatomy_err = 0.0`, `determinism_max_diff = 0.0`.
- **Harbor `nop`**: `reward.txt = 0.0`, `0` exceptions, `2/7` passed (`5` failed), `elapsed_sec = 1.77 s`.

### Harbor Oracle vs. Strong Competent Baselines vs. `CONTRACT.md` Ceilings

| Quantity | Oracle Pooled | Pooled Ceiling | Oracle Pooled Headroom | Oracle Peak | Peak Ceiling | Oracle Peak Headroom | SCB-A (Affine) Pooled | SCB-B (L2+Step) Pooled | SCB-C (Discrete) Pooled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f` | 0.000601 | 0.000825 | **+27.2%** | 0.000730 | 0.001050 | **+30.4%** | 0.001737 (FAIL) | 0.004689 (FAIL) | 0.000611 (PASS) |
| `d` (µm²/ms) | 0.002851 | 0.004810 | **+40.7%** | 0.003529 | 0.006290 | **+43.9%** | 0.006665 (FAIL) | 0.020936 (FAIL) | 0.002850 (PASS) |
| `U` (mm/s) | 0.112269 | 0.157000 | **+28.5%** | 0.155744 | 0.231000 | **+32.6%** | 0.322138 (FAIL) | 0.866899 (FAIL) | 0.351001 (FAIL) |
| `ΔC` (segs) | 0.314810 | 0.395000 | **+20.3%** | 0.421714 | 0.536000 | **+21.3%** | 0.913798 (FAIL) | 2.613053 (FAIL) | 0.948475 (FAIL) |
| `R` | 0.002815 | 0.003850 | **+26.9%** | 0.003789 | 0.005530 | **+31.5%** | 0.006991 (FAIL) | 0.016236 (FAIL) | 0.010861 (FAIL) |
| `gain` | 0.000343 | 0.000603 | **+43.1%** | 0.000459 | 0.000790 | **+41.9%** | 0.014955 (FAIL) | 0.003244 (FAIL) | 0.000361 (PASS) |

Every single one of the 12 continuous ceilings has `>= 20.3%` oracle headroom (binding `ΔC` axes at `+20.3%` pooled / `+21.3%` peak, squarely in the `15%–24%` sweet spot), while every wrong control and strong competent baseline fails decisively (`reward = 0.0`). Temporary verification Docker image `bmebench-b-bme-281-medicalimage-spinflowsim-a-blood-f:verify` was removed and zero stray containers remain.
