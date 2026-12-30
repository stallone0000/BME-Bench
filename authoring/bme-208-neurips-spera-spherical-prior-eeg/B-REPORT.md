# Role B Independent Blind Grader & Verification Report — Round 1

- **Task ID**: `bme-208-neurips-spera-spherical-prior-eeg`
- **Theme / Stack**: `T01_BSP` / `neuro-signal`
- **Platform**: DGX Spark (`linux/arm64`, Docker + Harbor 0.28.0, CPU-only, 2 threads, 3 GiB peak RSS budget)
- **Status**: `ready_for_c`

---

## 1. Blind Pre-Check & Real-BME-Systems Audit

Before designing or writing `tests/`, only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected. `solution/` was never read during verifier construction, calibration, or freezing.

1. **SHA-256 & Day-1 Anonymity**:
   - All 11 public files match the exact SHA-256 digests in `PUBLIC-HANDOFF.md`.
   - Zero provenance leaks (no paper title, authors, venue, DOI, arXiv/GitHub URLs, local usernames, hostnames, mirror URLs, or internal paths) in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
2. **Container & Base Image**:
   - `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, retains default `root` user (Harbor Codex compatible), sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and copies only starter modules, `smoke.py`, and `CONTRACT.md`.
3. **Real-BME-Systems Authenticity**:
   - Extends genuine upstream spherical-prior EEG encoder and Legendre spatial kernel modules (`eeg/spatial.py`, `eeg/encoder.py`, `eeg/layers.py`, `eeg/views.py`, `eeg/config.py`).
   - Solves a real-time causal streaming EEG inverse & Bayesian state-space filtering problem under moving cap geometry (`F(cap)` vs fixed `G=F(xyz)`), persistent 2D cable traction drive (`w`, `drive`), persistent per-electrode high-pass memory (`H`), differential tree montage rewiring (`D`), split-bank burst timing (`d`), coupled Markov contact faults (`e`, `h`, `k`, AR(1) `a`), and coherent posterior ensemble trajectory generation evaluated via the frozen upstream Transformer (`encode_teacher_targets`), pairwise log-spectral relations (`compute_logspec_view`), and 1–45 Hz log-power CRPS.
4. **Contract Clarity**:
   - `CONTRACT.md` specifies an unambiguous conditional linear-Gaussian switching state-space acquisition law, exact API contracts, tolerances, and population ceilings with no contradictions or undocumented traps.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container layout (no `tests/Dockerfile`):
- `tests/test.sh` (`chmod +x`): sets `trap cleanup EXIT`, pins 2-thread BLAS/OMP/Torch limits, executes `/tests/verify.py`, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/ref_eeg/`: clean reference copies of all fixed upstream modules (`__init__.py`, `config.py`, `layers.py`, `views.py`, `spatial.py`, `encoder.py`) used for tamper-proof `F(U)` computation and `encode_teacher_targets` / `compute_logspec_view` scoring.
- `tests/workloads.py`: deterministic (`MASTER_SEED = 20261230`) on-the-fly generator producing all 12 calibration cases, 5 boundary stress recordings, and 320 independent 40-gate recordings across the four contract populations (`128 mobile`, `64 frontal`, `64 sparse`, `64 traction`), strictly adhering to every law in `CONTRACT.md`.
- `tests/verify.py`: runs **8 weighted hidden families** (**61 total checks**), scoring `1.0` iff `61/61` pass, else `0.0`:

| Family | Checks | Scope |
|---|---:|---|
| `F1_integrity_and_isolation` | 10 | Exact fixed-file bytes (`__init__.py`, `config.py`, `layers.py`, `views.py`), exact `# BEGIN EXTENSION` prefixes (`spatial.py`, `encoder.py`), `< 1 MiB` module size limit, clean import, anti-bypass `PairwiseLegendreBias.forward` call & negative-scale sensitivity probe, frozen encoder parameter/buffer bitwise invariance |
| `F2_lead_field_calibration` | 12 | `kernel.lead_field(xyz, poles)` across pure degree-8 (`C=10..24, K=4..8`), pure degrees 1/4/7, mixed/non-unit/asymmetric spherical geometries (`<= 2e-5` max abs error vs `ref_eeg`) |
| `F3_contract_invariants_and_causality` | 7 | Read-only input enforcement, 5 boundary stress recordings (`C=10,K=4,M=4,g=1`; `C=24,K=8,M=8,g=9`; minimal 2-token target; extreme high/low dynamics), cross-recording isolation & replay determinism after unrelated + truncated distractor (`dw <= 1e-5`, `dc/de <= 1e-6`), and full 320×40 = 12,800-gate hard invariant checks (finiteness, shape, fixed `S in [1,32]`, `wave in [-15,15]`, `|mean| <= 2e-5`, `max|x - G G+ x| <= 2e-4`, simplex bounds & sums) |
| `F4_regime_mobile` | 6 | 128 ambulatory cap-motion recordings against all 6 `mobile` ceilings |
| `F5_regime_frontal` | 6 | 64 ocular-dominated frontal-target recordings against all 6 `frontal` ceilings |
| `F6_regime_sparse` | 6 | 64 sparse high-rewiring montage recordings (`C=16..24, M=5..7`) against all 6 `sparse` ceilings |
| `F7_regime_traction` | 6 | 64 high cable-traction & cap-slip recordings against all 6 `traction` ceilings |
| `F8_pooled_and_resource_budget` | 8 | Equal-weight 320-recording `pooled` SLA (6 axes) + peak RSS `<= 3 GiB` + wall time `<= 580s` |

---

## 3. Discrimination Control Matrix (6 Independent Wrong Controls + Blind Reference)

All control overlays live privately in `authoring/bme-208-neurips-spera-spherical-prior-eeg/b-controls-r1/` (never inside `tasks/`) and were evaluated against the frozen `tests/test.sh` inside Docker (`--cpus=2`, 2-thread limits):

| Variant | Description | Pass / Total | Failed Families | Key Failed Axes / Checks | Elapsed | Reward |
|---|---|---:|---|---|---:|---:|
| **`blind_bayes`** | Independent blind GPB1 + EnKF reference built strictly from `CONTRACT.md` | **61 / 61** | None | None (min headroom `+16.86%`) | 113.1s | **1.0** |
| **`ctrl1_nop`** | Untouched starter workspace | 11 / 61 | F1, F2, F3, F4, F5, F6, F7, F8 | `NotImplementedError` on `lead_field` & `recover` | 0.2s | **0.0** |
| **`ctrl2_standalone_bypass`** | Full Bayes filter + standalone NumPy Legendre bypass ignoring `PairwiseLegendreBias.forward` | 60 / 61 | F1 | `lead_field_uses_upstream_forward` (`forward_calls=0`, `neg_scale_err=6.11`) | 75.3s | **0.0** |
| **`ctrl3_decoupled_nomem`** | Full Bayes filter + `F(cap)` + coherent `S=32` ensemble + Markov `(h,k)`, omitting electrode memory `H` | 45 / 61 | F4, F5, F6, F7, F8 | 16 failures across `voltage` (`-12.9%` to `-58.6%`), `latent`, `relation`, `contact` (`-19.2%` to `-48.2%`) | 186.6s | **0.0** |
| **`ctrl4_strong_competent_map_mean`** | Strong competent baseline: full causal Kalman `(z,w,H)` + `F(cap)` + exact Woodbury likelihoods, MAP plug-in `(e,d)` without Markov coupling + posterior mean (`S=1`) | 56 / 61 | F4, F5, F7, F8 | 5 failures across 4 families & 2 competing axes: `mobile/frontal/traction/pooled relation` (`-6.3%` to `-22.4%`) and `frontal power` (`-6.2%`) | 124.4s | **0.0** |
| **`ctrl5_strong_competent_static_cap`** | Full Bayes filter + `H` + coherent `S=32` ensemble + Markov `(h,k)`, using static `G=F(xyz)` instead of moving `F(cap)` | 42 / 61 | F4, F5, F6, F7, F8 | 19 failures across all 5 populations & 4 axes (`voltage`, `latent`, `relation`, `contact`) | 248.0s | **0.0** |
| **`ctrl6_round0_strategy`** | Archived Round 0 winning strategy (neural+ocular filter across gates, Woodbury `(e,d)`, 32 draws, static cap, no `H`, no `drive/w`, no `(h,k)` Markov) | 38 / 61 | F4, F5, F6, F7, F8 | 23 failures across all 5 performance families & all 6 continuous axes (`0/6` in `traction`; `pooled voltage -89.8%`, `contact -74.3%`) | 152.8s | **0.0** |

All 6 independent wrong controls (including strong competent baselines and the archived Round 0 winning strategy) fail cleanly with `reward = 0.0`.

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

Executed via native `harbor run -e docker` on `/data/shared/benchmarks/bme-bench/tasks/bme-208-neurips-spera-spherical-prior-eeg`:

| Baseline | Harbor Reward | Exceptions | Passed Checks | Verifier Elapsed | Peak RSS | Timeout Ratio (`600s / elapsed`) |
|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **1.0** | **0** | **61 / 61** | **140.42s** | **571.74 MiB** | **4.27x** (`>= 4x`) |
| **`nop`** | **0.0** | **0** | **11 / 61** | **0.39s** | **513.76 MiB** | — |

### Oracle vs Ceiling & Headroom across All 30 Continuous Cells (5 Populations × 6 Axes)

| Population | Voltage (ceil / hr) | Latent (ceil / hr) | Relation (ceil / hr) | Power (ceil / hr) | Clock (ceil / hr) | Contact (ceil / hr) |
|---|---:|---:|---:|---:|---:|---:|
| **mobile** (128) | `0.4130` (`0.515` / `+19.8%`) | `0.2643` (`0.337` / `+21.6%`) | `0.1381` (`0.191` / `+27.7%`) | `0.4937` (`0.882` / `+44.0%`) | `0.1035` (`0.429` / `+75.9%`) | `0.4587` (`0.704` / `+34.8%`) |
| **frontal** (64) | `0.5354` (`0.649` / `+17.5%`) | `0.3366` (`0.415` / `+18.9%`) | `0.1535` (`0.201` / `+23.6%`) | `0.6042` (`1.003` / `+39.8%`) | `0.1418` (`0.497` / `+71.5%`) | `0.5501` (`0.763` / `+27.9%`) |
| **sparse** (64) | `0.4538` (`0.559` / `+18.8%`) | `0.2878` (`0.371` / `+22.4%`) | `0.1452` (`0.222` / `+34.6%`) | `0.5284` (`0.929` / `+43.1%`) | `0.1623` (`0.456` / `+64.4%`) | `0.4395` (`0.628` / `+30.0%`) |
| **traction** (64) | `0.4255` (`0.529` / `+19.6%`) | `0.2728` (`0.343` / `+20.5%`) | `0.1337` (`0.192` / `+30.3%`) | `0.4963` (`0.900` / `+44.9%`) | `0.1420` (`0.392` / `+63.8%`) | `0.4864` (`0.737` / `+34.0%`) |
| **pooled** (320) | `0.4481` (`0.539` / `+16.9%`) | `0.2852` (`0.354` / `+19.4%`) | `0.1417` (`0.195` / `+27.3%`) | `0.5232` (`0.898` / `+41.7%`) | `0.1327` (`0.440` / `+69.8%`) | `0.4803` (`0.691` / `+30.5%`) |

- **Minimum oracle headroom across all 30 continuous cells**: **`+16.86%`** (`pooled.voltage`), with all binding continuous axes (`voltage`, `latent`, `frontal.relation`) squarely within the fair **`16.9%–23.6%`** headroom band.
- **Independent blind convergence**: Our independently engineered blind Bayes solver (`pooled`: `vol=0.448, lat=0.285, clo=0.133, con=0.480`) and the unseen Role A `solution/` oracle (`pooled`: `vol=0.4481, lat=0.2852, clo=0.1327, con=0.4803`) converged to 3–4 significant digits, confirming mathematical optimality and zero verifier bias.
- **Docker hygiene**: Temporary verification image `bmebench-b-bme-208-neurips-spera-spherical-prior-eeg:verify` removed; zero orphaned containers remain.
