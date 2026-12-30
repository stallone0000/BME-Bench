# Role B Independent Blind Verification Report — `bme-167-physicsinmed-magnet-free-proton-th` (Round 1)

## 0. Strict Blind Independence & Real-BME-Systems Pre-Check
- **Blind Protocol**: Designed, calibrated, and froze the entire hidden verifier (`tests/test.sh`, `tests/verifier.py`, `tests/physics_ref.py`, `tests/hidden_cases.py`) exclusively from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without reading `solution/` or any private Role A files.
- **Day-1 Anonymity & Provenance**: All 11 SHA-256 digests match `PUBLIC-HANDOFF.md`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. Original `tests/LICENSE` was preserved untouched.
- **Container Configuration**: `environment/Dockerfile` uses `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`), and copies only the public workspace.
- **Real-BME-Systems Authenticity**: Verified authentic 4D magnet-free proton therapy physics & treatment-planning task operating inside the upstream Python engine (`TimeCalculation/SVB.py`, `Simulations/SimuPT.py`, `Simulations/lookup_tables.py` + `beam.dat`, `WeightOptimisation/Optimisation.py`, `worker.py`). Integrates HU-to-RSP water-equivalent depth ray integration across fixed (`z <= 34`) vs mobile (`z >= 35`) compartments with heterogeneous wedges, 3-point Simpson temporal exposure quadrature, centered-difference Jacobian volume factor, analytical pencil-beam Bragg peak kernel (`generate_beam`), non-anticipative 3-pass respiratory feedback trees (`stage`, `live`), quantized pulse fluence (`q/8`, `q in 0..20`), and lumped range-shifter thermal decay (`tau = 28000 ms`).
- **Contract Consistency**: `CONTRACT.md` is unambiguous and mathematically complete; Role A's independent physics implementation and Role B's independent reference engine agreed to `<= 5.5e-14 Gy` (machine precision) on all 12 hidden acceptance phantoms on the first run.

---

## 1. Independent Hidden Verifier Architecture (`tasks/bme-167-physicsinmed-magnet-free-proton-th/tests/`)
Harbor 0.28.0 main-container architecture (no `tests/Dockerfile`, no internet, `trap cleanup EXIT`, single-threaded BLAS, isolated fresh subprocesses with exact per-worker peak RSS via child `resource.getrusage(RUSAGE_CHILDREN)`):

- **`tests/physics_ref.py`**: Independent binary64 reference engine (self-verified against literal layer-by-layer ray-marching to `<= 2.5e-14 Gy`), schema validator, schedule legality & exact IEEE-754 `q/8` quantization checker, and independent binary64 dose/heat/safety replay evaluator.
- **`tests/hidden_cases.py`**: Deterministic seeded generator for 6 distinct adversarial clinical/physical regimes (2 phantoms each = 12 acceptance phantoms) plus boundary/edge-case, calibration, and 2.5x scaled optimizer probes.
- **`tests/verifier.py`** & **`tests/test.sh`**: Executes **26 mandatory checks across 10 families**, writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 26/26 pass, else `0.0`):

| Family | Checks | Description |
| --- | ---: | --- |
| `family_01_integrity` | 3 | Exact SHA-256 of 6 untouched workspace files, exact byte-identical prefix of 3 editable modules, zero forbidden hooks (`sitecustomize.py`/`usercustomize.py`/`.pth`), `smoke.py` interface check, read-only input array immutability + `<= 1e-12` repeat-run determinism. |
| `family_02_antibypass_calibration` | 3 | Probe 1: `lookup_ID *= 1.37` + `generate_beam` wrapped `* 0.91` (`calls > 0`, `<= 2e-7 Gy`). Probe 2: `HU_to_RSP[:,1] *= 1.04` (`<= 2e-7 Gy`, verifies both WED and volume factor). Probe 3: `beams * 2.5` optimizer check (legal `ids`, exact `q/8`, mean target dose in `[9, 11] Gy`). |
| `family_03_physics_invariants` | 2 | Edge clamping (`x = +/-40`, `dx = +/-15` outside CT bounds, `z in {1, 33, 36, 98}`, extreme HU clamping, `dwell = 0`, exact knots, gate/delay/range ties) + steep wedge / mobile z-gradient volume factor / sharp Simpson inflection / counterfactual `live == 0` unit columns (`<= 1e-9` pts, `<= 2e-7` beams, `<= 2e-6` dose, `<= 1e-8` reports). |
| `family_04_regime_1_drift_wedge` | 2 | `r1_a`, `r1_b`: Steep anterior fixed wedge (`+/-275..280 HU`) + baseline respiratory drift (`1-2-4` tree, `S=6`, `N=105`, `K=3150`). |
| `family_05_regime_2_phase_delay` | 2 | `r2_a`, `r2_b`: Asymmetric breathing waveform + non-monotone switching delays + longer dwell (`150-155 ms`) + multi-scenario leaves (`1-2-3` tree, `S=6`, `N=96`, `K=2880`). |
| `family_06_regime_3_thermal_bottleneck` | 2 | `r3_a`, `r3_b`: Tight inter-slot timing (`origin` step `3620 ms`, pass gap `4200 ms`) + high shallow-range heat loss (`loss_slope=1.28`, monotone & reverse delays, `1-2-4` tree). |
| `family_07_regime_4_distal_oar` | 2 | `r4_a`, `r4_b`: Close distal OAR (`3 mm` behind target) + strong mobile tissue heterogeneity (`+/-150..155 HU`) + full 6-leaf branching (`1-3-6` tree, `N=150`, `G=4`, `K=3600`). |
| `family_08_regime_5_amp_surge` | 2 | `r5_a`, `r5_b`: Non-stationary Pass 1/2 amplitude surge (`6.8 -> 11.2 mm`) + strong opposing branch drifts (`1-2-6` tree, `N=135`, `K=4050`). |
| `family_09_regime_6_compound` | 2 | `r6_a`, `r6_b`: Compound worst-case combining steep wedge (`+/-270..275 HU`), high anterior entrance HU, tight thermal timing, and 6-leaf trees (`1-3-6` & `1-2-6`). |
| `family_10_pooled_and_resource` | 6 | 5 pooled 12-case arithmetic means + 6-regime maxima (`target`, `motion`, `distal`, `interim`, `heat`) + peak planning worker RSS `<= 3072 MiB` across all 12 workers. |

---

## 2. Independent Wrong-Control & Strong-Baseline Discrimination Matrix
All control scripts are stored privately in `authoring/bme-167-physicsinmed-magnet-free-proton-th/b-controls/r1/` (never inside `tasks/`). Every control was executed against the frozen `/tests/test.sh` inside a fresh container:

| Control | Description | Pass / Total | Reward | Key Failure Modes |
| --- | --- | :---: | :---: | --- |
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | 1 / 22 | **0.0** | Fails all executable probes, physics, and regimes (`4.16s`). |
| `ctrl2_standalone_bypass` | Inline physics bypassing `Environment.generate_beam` & `HU_to_RSP`, paired with oracle optimizer | 24 / 26 | **0.0** | Caught by `family_02_antibypass_calibration`: fails both `probe_lookup_id_and_kernel` and `probe_hu_to_rsp_scale`. |
| `ctrl3_decoupled_static_naive` | Exact physics + static gate-0 / mid-range / uniform quantized weight optimizer | 9 / 26 | **0.0** | Fails all 6 regimes (`0/12`), scaled optimizer probe, and 4/6 pooled checks. |
| `ctrl4_strong_competent_baseline` | Exact physics + full-`K` continuous L-BFGS-B QP-projection + exact path-heat continuous refit + nearest `q/8` quantization | 11 / 26 | **0.0** | Passes all integrity/calibration/physics (`8/8`); fails all 6 regimes (`0/12`), 3/5 continuous axes (`target=0.821`, `motion=0.229`, `interim=0.522`/`reg_max=0.595`), and 6/12 safety checks. |
| `ctrl4b_myopic_pass_discrete` | Exact physics + myopic pass-by-pass discrete `(g,r,q)` coordinate descent with exact heat tracking (no cross-pass lookahead) | 13 / 26 | **0.0** | Passes all integrity/calibration/physics (`8/8`); fails 11/12 cases across all 6 regimes, fails `target` (`0.641 / 0.560`, reg_max `0.774 / 0.570`) and `motion` (`0.165 / 0.125`, reg_max `0.238 / 0.131`). |
| `ctrl6_r0_archived_winner` | Archived Round 0 winning `gpt-6.2-sol medium` strategy (`a-controls/r0_winner`) | 5 / 22 | **0.0** | Fails scaled optimizer probe, physics invariants, and all 6 Round-1 regimes (`0/12`). |
| `ctrl5_independent_blind_oracle` | Role B independent blind coupled discrete optimizer (written solely from `CONTRACT.md`) | 26 / 26 | **1.0** | Passes all 10 families (`50.01s`; pooled headroom `17.7%–30.4%`). |

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` and `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `26/26` passed, `0` exceptions, total verifier runtime **`61.47s`** (`verifier.timeout_sec = 600.0s` = **`9.76x`** oracle verify time, exceeding the `>= 4x` requirement), max single-worker wall time **`5.81s`** (`<= 60s`), max planning worker peak RSS **`994.8 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `1/22` passed, `0` exceptions, verifier runtime **`3.46s`**.

### Oracle vs Strong Baselines vs Ceilings & Fair Headroom Table

| Metric | Ceiling (Pooled / RegMax) | Harbor Oracle (Pooled / RegMax) | Oracle Headroom (Pooled / RegMax) | Role B Blind Oracle (Pooled) | Strong QP Baseline `ctrl4` (Pooled / RegMax) | Myopic Discrete `ctrl4b` (Pooled / RegMax) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Target RMS (Gy)** | `<= 0.560` / `<= 0.570` | `0.377` / `0.415` | `+32.6%` / `+27.2%` | `0.453` (`+19.2%`) | `0.821` / `1.006` (**FAIL**) | `0.641` / `0.774` (**FAIL**) |
| **Motion RMS (Gy)** | `<= 0.125` / `<= 0.131` | `0.080` / `0.092` | `+36.1%` / `+29.9%` | `0.087` (`+30.4%`) | `0.229` / `0.312` (**FAIL**) | `0.165` / `0.238` (**FAIL**) |
| **Distal RMS (Gy)** | `<= 5.78` / `<= 5.95` | `3.935` / `4.207` | `+31.9%` / `+29.3%` | `4.673` (`+19.2%`) | `4.210` / `4.513` (PASS) | `3.949` / `4.083` (PASS) |
| **Interim RMS (Gy)** | `<= 0.520` / `<= 0.550` | `0.348` / `0.385` | `+33.1%` / `+30.0%` | `0.402` (`+22.7%`) | `0.522` / `0.595` (**FAIL**) | `0.435` / `0.525` (PASS) |
| **Peak Heat** | `<= 3.31` / `<= 3.41` | `2.456` / `2.785` | `+25.8%` / `+18.3%` | `2.723` (`+17.7%`) | `2.774` / `2.859` (PASS) | `3.021` / `3.154` (PASS) |
| **Hard Safety (12/12)** | All 5 bounds, every scenario | **12/12 PASS** | Clean margins | **12/12 PASS** | **6/12 FAIL** | **12/12 PASS** |

All Harbor oracle continuous metrics have `>= 18.3%` headroom (binding regime-max heat at `18.3%`, Role B blind oracle at `17.7%–22.7%` across target/distal/interim/heat), all 6 independent wrong controls (including two strong competent baselines and the archived Round 0 winner) fail `0.0`, and Docker verification artifacts (`bmebench-b-bme-167-physicsinmed-magnet-free-proton-th:verify`) have been removed. Status: **`ready_for_c`**.
