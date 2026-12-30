# Role B Blind Independent Grader & Verification Report — `bme-241-iclr-unified-biomolecular-trajecto`

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and the newly written `tests/**`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found (`ZERO_LEAKS`, `TESTS_ZERO_LEAKS`).
- **Environment & Base Image**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps default root user (Harbor Codex compatible), and caps BLAS/Torch thread counts to 2 matching `task.toml` (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
- **Real-BME-Systems Authenticity**: Verified genuine upstream biomolecular trajectory stochastic interpolant operator (`StochasticInterpolantMatcher` in `interpolant_matcher.py`) and Kabsch rigid alignment (`kabsch_numpy` in `geometry.py`), coupled to a real structural-biology inverse problem: conditional decoding of a 4-chain rigid alpha-helix assembly (52 Cα sites) across per-record unknown $SE(3)$ frames, damped inertial non-stationary collective dynamics, stochastic interpolant bridge noise, sparse encoder/intermediate outliers, transient single-helix registration shifts, consecutive full-chain missing gaps, steric clash/bond geometry invariants, and inter-chain contact preservation.
- **Contract Consistency**: `environment/CONTRACT.md` specifies unambiguous mathematical definitions, array dtypes/shapes, exact `atol=1e-7, rtol=0` field consistency via `INTERP_MATCHER.expectation_on_den` and `INTERP_MATCHER.drift`, exact `kabsch_numpy` float32→float64 alignment convention, strict `< 10 Å` unaligned contact definition, and 12-regime × 10-case scoring ceilings.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
- **Harbor 0.28.0 Main-Container Execution**: Pure `tests/test.sh` + `tests/run_verifier.py` (no `tests/Dockerfile`, no archives, zero internet access, `trap cleanup EXIT`, crash-guarded writing of `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- **143 Total Hidden Checks Across 14 Families**:
  - **Family 0 (`integrity_and_contract`, 6 checks)**:
    1. Byte-for-byte SHA-256 immutability of `/workspace/decoder.py` and `/workspace/geometry.py`.
    2. Byte-for-byte SHA-256 immutability of the 4,037-byte prefix of `/workspace/interpolant_matcher.py` preceding `    def recover`.
    3. Anti-bypass verification: `INTERP_MATCHER` is an instance of `StochasticInterpolantMatcher`, no upstream methods are shadowed/monkey-patched, and an independent reference implementation of `expectation_on_den` and `drift` cross-verifies every call within `atol=1e-7`.
    4. Read-only input enforcement (`arr.flags.writeable = False`) and zero bytes emitted to `stdout` (fd 1 redirected and verified 0 bytes across all calls).
    5. Determinism & call independence: repeating `(R01, c00)` after 119 intervening cases reproduces `(v, den)` within `1e-9` max abs diff.
    6. Memory budget check: peak RSS (`VmHWM`) `<= 3072 MiB`.
  - **Families 1–12 (`R01`–`R12`, 10 freshly generated cases + 1 regime SLA check each = 132 checks)**:
    Each case (`F=144, N=52, B=256`) simulates a fresh 4-chain rigid alpha-helix assembly undergoing curved hinge-swivel, supercoil-twist, and axial-spin/piston collective modes plus independent per-helix rigid thermal motion, underdamped non-stationary inertial dynamics with changing stiffness and equilibrium jumps, skewed/off-center static ensemble `bank`, independent per-record $SO(3)\times\mathbb{R}^3$ frames, stochastic interpolant bridge draws, sparse encoder outliers (before `yt`), intermediate-only outliers, transient single-helix translation shifts in both readouts, and consecutive full-chain gaps:
    1. `R01_nominal_coupled` — balanced dynamics, `t ~ U(0.11, 0.70)`, `sigma=0.90`, moderate corruptions
    2. `R02_low_t_high_sigma` — bridge-noise dominated (`t ~ U(0.10, 0.44)`, `sigma=0.96`)
    3. `R03_high_t_enc_stress` — high `t ~ U(0.38, 0.87)` with elevated encoder outliers (`17%`) and helix shifts (`28%`)
    4. `R04_bimodal_extreme_t` — bimodal extreme `t` near `0.095` and `0.905`, `sigma=0.95`, large frame translations (`160 Å`)
    5. `R05_heavy_enc_outliers` — `20%` sparse encoder outliers drawn prior to `yt`
    6. `R06_heavy_mid_outliers` — `20%` sparse intermediate-only outliers on `yt`
    7. `R07_freq_helix_reg_shift` — `40%` per-frame transient single-helix shared translation shifts (`2.5–7.5 Å`)
    8. `R08_long_chain_gaps` — long consecutive full-chain dropouts (`18–26` frames each)
    9. `R09_underdamped_inertia` — low damping (`gamma=0.14`), brisk inertial oscillations
    10. `R10_eq_stiff_shifts` — 3 abrupt equilibrium shifts + wide stiffness changes (`0.15` to `0.80`)
    11. `R11_nonlinear_rot_skew` — large curved hinge/spin rotations (`tilt=0.33, spin=0.59`) + heavily skewed `bank` (`skew=0.85`)
    12. `R12_compound_stress` — simultaneous bimodal `t`, `sigma=0.95`, heavy outliers, `29%` helix shifts, long gaps, nonlinear rotations, and `180 Å` translations
  - **Family 13 (`pooled_contract_slas`, 5 checks)**: Pooled arithmetic mean across all 12 regimes checked against the 5 `CONTRACT.md` pooled ceilings.

## 3. Discrimination Control Matrix (All 6 Independent Wrong Controls Failed `0.0`)

| Control | Description | Reward | Checks Passed | Runtime | Failure Modes |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `5 / 143` | `3.81 s` | `NotImplementedError` on all 120 cases |
| `ctrl2_standalone_bypass` | Monkey-patches `INTERP_MATCHER.drift` & returns zero `(v, den)` | `0.0` | `5 / 143` | `3.82 s` | Caught by anti-bypass `expectation_on_den` / `drift` cross-check |
| `ctrl3_decoupled_static_naive` | Per-frame Kabsch alignment of `ref` to `(yt-(1-t)y0)/t` | `0.0` | `126 / 143` | `6.32 s` | Fails 5/5 pooled SLAs (`obs=2.667, int=1.147, mot=0.575, con=0.02871, gap=1.141`) and 12/12 regimes |
| `ctrl4_strong_huber_pca_rigid` | Strong classical baseline: 3-mode PCA + precision-weighted joint `(y0, z1)` Huber-IRLS SE(3) + global L2 spline + rigid-helix projection | `0.0` | `126 / 143` | `19.15 s` | Passes 120/120 geometry; fails **5/5 pooled SLAs** (`obs=0.881, int=0.248, mot=0.296, con=0.00597, gap=0.305`) and **12/12 regimes** |
| `ctrl5_strong_ransac_pca` | Strong classical baseline adding chain-pair RANSAC + coherent shift rejection + Tukey biweight on Cartesian 3-mode PCA | `0.0` | `90 / 143` | `51.61 s` | Fails **12/12 regimes** (36 individual cases violate Cα-Cα bond `<= 4.19 Å` due to linear PCA distorting curved rigid helices) |
| `ctrl6_strong_myopic_ewma_quad` | Ultra-strong myopic/EWMA baseline: quadratic curvature manifold + coherent shift suppression + rigid-helix projection + precision-weighted SE(3) + zero-phase EWMA (`α=0.55`) | `0.0` | `136 / 143` | `9.42 s` | Passes 120/120 geometry; fails **2 pooled SLAs** (`obs=0.41854>0.413`, `gap=0.18325>0.180`) and **5 distinct regimes** (`R06, R07, R09, R11, R12`) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `143 / 143` checks passed, **`0` Harbor exceptions**, verifier runtime **`11.948 s`** (total Harbor job `26 s`; `verifier.timeout_sec = 600.0` provides **`50.2×`** margin), peak RSS **`536.03 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `5 / 143` checks passed, **`0` Harbor exceptions**, verifier runtime **`3.802 s`** (total Harbor job `17 s`).

### Oracle Quantitative Performance & Headroom Table

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Regime | Regime Ceiling | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `obs_frame` (Å) | `0.28750` | `0.41300` | **30.39%** | `0.32406` (`R07`) | `0.45900` | **29.40%** |
| `internal` (Å) | `0.11920` | `0.15600` | **23.59%** | `0.12535` (`R07`) | `0.16500` | **24.03%** |
| `motion` (Å) | `0.15657` | `0.20100` | **22.10%** | `0.16497` (`R07`) | `0.21600` | **23.62%** |
| `contact` (frac) | `0.00311` | `0.00429` | **27.43%** | `0.00332` (`R07`) | `0.00473` | **29.88%** |
| `chain_gaps` (Å) | `0.14469` | `0.18000` | **19.61%** | `0.15993` (`R11`) | `0.19500` | **17.98%** |

All binding continuous axes sit in the `18%–24%` fair headroom sweet spot, every regime passes with `>= 17.98%` headroom, and all 6 independent wrong controls (including 3 distinct strong competent baselines) score `0.0`. Verdict: **`ready_for_c`**.
