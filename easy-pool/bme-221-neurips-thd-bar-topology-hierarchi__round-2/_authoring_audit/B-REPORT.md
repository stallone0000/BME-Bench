# BME-Bench v1.0 · Role B Independent Blind Verifier Report (Round 2)

- **Task ID**: `bme-221-neurips-thd-bar-topology-hierarchi`
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Status**: **`ready_for_c`**
- **Total Hidden Checks**: **`46`** across **10 families** (`F01`–`F10`)
- **Native Harbor 0.28.0 `oracle`**: **`reward = 1.0` (`46/46`, `0` exceptions, `80.32s` verify time, `593,240 KiB` peak RSS, `min headroom = +20.96%`, `max headroom = +37.46%`)**
- **Native Harbor 0.28.0 `nop`**: **`reward = 0.0` (`8/46`, `0` exceptions, `4.00s` verify time)**
- **Independent Blind Bayesian Reference (`ref_blind_bayes`)**: **`reward = 1.0` (`46/46`, `324.0s`, `min headroom = +19.3%`, `max headroom = +37.5%`)**
- **Wrong Controls Failed**: **`6 / 6`** (`nop`, `standalone_bypass`, `decoupled_static`, `strong_competent`, `archived_r1_winner`, `archived_r0_winner` all score **`0.0`**)

---

## 1. Blind Pre-Check, Real-BME-Systems Authenticity & Role C Repair Summary

1. **Public File Integrity & Day-1 Anonymity**:
   - Verified all 8 agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/smoke.py`, `environment/model/__init__.py`, `environment/model/norm_ms_quantizer.py`, `environment/model/standard_1020_chorder.py`) match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte.
   - Removed the stray `environment/model/__pycache__/*.pyc` bytecode files flagged in Role C's Round 2 audit and enforced `PYTHONDONTWRITEBYTECODE=1` (`python3 -B`) across all host and container verification/control runs. Verified `0` `__pycache__`/`*.pyc` files and `0` anonymity/provenance/path leaks across the entire `tasks/bme-221-neurips-thd-bar-topology-hierarchi/` tree.
   - Confirmed `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and sets `PYTHONDONTWRITEBYTECODE=1`.
2. **Real-BME-Systems Authenticity**:
   - Verified direct execution through the verbatim upstream 90-channel 10-20 multiresolution hierarchy (`1/3/12/36/90` = 142 tree nodes) and `Phi` center-tap residual refinement decoder in `NormMSVectorQuantizer` (`model/norm_ms_quantizer.py`, `model/standard_1020_chorder.py`).
3. **Round 2 Blind Calibration Repair**:
   - Built a fully independent Round 2 blind Bayesian reference solver (`b-controls/r2_blind_ref.py`) strictly from `CONTRACT.md` (without reading `solution/`) covering all coupled mechanisms: exact 2-Gaussian impulse EM + Laplace quadratic likelihood, 2-component drift/reset `g` mixture fused across OOB and in-band observations, paired 2-channel acquisition-lane `(b, a)` filtering with cavity marginalization, vectorized exact 142-node tree BP + `(u, root, 3 zones)` HMM, causal online Bayesian tracking over the 42 hidden disturbance intervals `[start, stop)` and `(h, r, s, p)`, and exact path-expectation amplitude `A`.
   - Fixed `oob_low` monitor out-of-band energy in `tests/generator.py` to genuinely near-zero RMS (`0.005–0.035 µV`, Frobenius norm `0.12–0.86 µV << 1 µV`).
   - Calibrated `SUITE_CFG` (`book_scale=12.1`, `scale_mults=[1.16, 1.06, 0.48, 0.29, 0.25]`, `sigma_lo=1.12`, `sigma_hi=1.44`, `usual_lo=0.58`, `usual_hi=0.68`, balanced per-regime `sig_mult` and `oob_low_len`) strictly against `ref_blind_bayes` and the wrong-control matrix before running native Harbor `oracle`.

---

## 2. Hidden Verifier Architecture (`tasks/bme-221-neurips-thd-bar-topology-hierarchi/tests/`)

| File | Role |
|---|---|
| `tests/test.sh` | Executable Harbor 0.28.0 main-container entrypoint: creates `/logs/verifier`, pins `2` CPU threads + `PYTHONDONTWRITEBYTECODE=1`, cleans temp dirs via `trap cleanup EXIT`, invokes `verify.py`, guarantees valid `results.json` and `reward.txt` on any crash. |
| `tests/geometry.py` | Independent fixed 10-20 tree geometry, lane mapping `(2*(i//3)+(i%3)-1) % 30`, fixed decoder/regional helpers, exact physical-bound validator (`P`, `A`, Jensen lower bound, triangle upper bound), and exact `CONTRACT.md` scoring (`W`, `L`, `A`, `I`, `F` including absent-zone and `M=0` 625-path conditional squared-loss expectations). |
| `tests/generator.py` | Deterministic seeded generator for all 80 independent 24-packet scored recordings (`20` each for `Drift`, `Reseating`, `Impulses`, `Combined`), row-permutation tests, twice-`book[2]` input-response pair, and adversarial boundary probes (`M=0` startup/mid-stream, `M=1` anchor/non-anchor, `M=90` noiseless, `sigma in [0.3, 25.0]`, strongly rotated kernels, near-Nyquist `(97,98,99)` carriers, zero-OOB monitors). |
| `tests/worker.py` | Isolated child streaming receiver process communicating over dedicated binary pipes one packet at a time (strict causal zero-lookahead enforcement), capturing candidate `stdout`, verifying writable snapshot immutability, and performing in-place caller mutation isolation tests. |
| `tests/verify.py` | Master orchestrator running all 46 checks across 10 families (`F01`–`F10`), workspace write-immutability snapshots, peak RSS (`self + max_child <= 3,145,728 KiB`), and wall-clock (`<= 600s`) enforcement. |

### Hidden Check Families (46 Total Checks)

| Family | Checks | What Is Verified |
|---|---:|---|
| `F01_integrity_and_contract` | 6 | SHA-256 of `model/__init__.py`, `model/standard_1020_chorder.py`, fixed prefix (`4768` B) of `model/norm_ms_quantizer.py`; instantiable `torch.nn.Module`; silent `stdout`; zero runtime workspace writes. |
| `F02_snapshot_mutation_and_determinism` | 5 | Snapshot exact equality across subsequent calls; caller mutation isolation (`<= 1e-12`); repeat-run/state-reset determinism (`<= 1e-12`); interleaved dual-instance isolation (`<= 1e-12`); fresh child-process determinism (`<= 1e-12`). |
| `F03_equivariance_and_response` | 2 | Received-channel row-order permutation equivariance (`dP <= 1e-7`, `dA <= 1e-6`); anti-bypass input-response probe adding `2 * book[2] @ bank` (`dP > 1e-3`, `dA > 1e-2 µV`). |
| `F04_boundary_and_adversarial_probes` | 2 | Startup/mid-stream `M=0`, single anchor/lane lead, full `M=90` noiseless `sigma=0.3`, extreme `sigma=25.0`, near-Nyquist `(97,98,99)` carriers, rotated kernels, and strictly zero-OOB `aux`. |
| `F05_regime_drift` | 6 | 20×24-packet Drift recordings (`s in [0.058, 0.070]`, `oob_low` 5–7s): physical validity + `W, L, A, I, F` SLAs. |
| `F06_regime_reseating` | 6 | 20×24-packet Reseating recordings (`h in [0.095, 0.120]`, `r in [0.30, 0.38]`): physical validity + `W, L, A, I, F` SLAs. |
| `F07_regime_impulses` | 6 | 20×24-packet Impulses recordings (`p in [0.100, 0.120]`): physical validity + `W, L, A, I, F` SLAs. |
| `F08_regime_combined` | 6 | 20×24-packet Combined disruption recordings (simultaneous high `h, s, p, r` + 5 zone outages + 2 full bursts): physical validity + `W, L, A, I, F` SLAs. |
| `F09_pooled_sla` | 5 | Equal-weight pooled means of `W, L, A, I, F` across all 4 regimes. |
| `F10_resource_and_runtime_budget` | 2 | Sum of evaluator + max child peak RSS `<= 3,145,728 KiB` (3 GiB) and total wall time `<= 600.0s`. |

---

## 3. Discrimination Control Matrix (`authoring/.../b-controls/r2_results/`)

All controls and the blind reference were executed freshly inside isolated Docker (`--cpus=2`, 2-thread BLAS/OMP/Torch caps) against the frozen `/tests/test.sh`:

| Candidate | Reward | Passed / Total | Time (s) | Pooled `W` (4.5325) | Pooled `L` (1.1097) | Pooled `A` (2.6905) | Pooled `I` (0.2839) | Pooled `F` (0.0773) | Failure Summary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`ref_blind_bayes` (Independent Blind Ref)** | **`1.0`** | **`46 / 46`** | `324.0` | **`3.4822` (+23.2%)** | **`0.8297` (+25.2%)** | **`1.9235` (+28.5%)** | **`0.2186` (+23.0%)** | **`0.0555` (+28.2%)** | None (all 25 SLAs `+19.3%..+37.5%`) |
| `ctrl1_nop` (Starter workspace) | `0.0` | `8 / 46` | `11.1` | — | — | — | — | — | Fails `F02`–`F09` (`NotImplementedError`) |
| `ctrl2_standalone_bypass` (Prior-only bypass) | `0.0` | `20 / 46` | `80.7` | `13.4502` (-196.8%) | `7.0058` (-531.3%) | `10.2764` (-282.0%) | `0.7923` (-179.1%) | `0.7982` (-932.6%) | Fails input-response (`F03`) + 25/25 SLAs |
| `ctrl3_decoupled_static` (Naive L2, no aux/lanes/state) | `0.0` | `21 / 46` | `75.4` | `14.7227` (-224.8%) | `9.7424` (-777.9%) | `9.1311` (-239.4%) | `1.2432` (-337.9%) | `1.2386` (-1502.4%) | Fails 25/25 SLAs |
| **`ctrl4_strong_competent`** (EM + Tree BP + HMM + per-ch Kalman & per-ch `(b,a)`, no lane pairing/reset/interval/exact-A) | **`0.0`** | **`28 / 46`** | `309.9` | `3.9783` (+12.2%) | **`3.3582` (-202.6%)** | **`2.7364` (-1.7%)** | **`0.4601` (-62.1%)** | **`0.3249` (-320.3%)** | Passes `F01–F04, F10`; **fails 18/25 SLAs across ALL 4 regimes + Pooled** (`L, I, F` in all 4 regimes; `A` in Reseating, Combined, Pooled) |
| **`ctrl5_archived_r1_winner`** (Archived Round 1 winner) | **`0.0`** | **`21 / 46`** | `144.1` | `10.2726` (-126.6%) | `12.8735` (-1060.1%) | `6.2745` (-133.2%) | `1.3352` (-370.3%) | `1.3207` (-1608.5%) | Fails 25/25 SLAs across all 4 regimes + Pooled |
| **`ctrl6_archived_r0_winner`** (Archived Round 0 winner) | **`0.0`** | **`21 / 46`** | `80.7` | `10.2589` (-126.3%) | `13.5051` (-1117.0%) | `6.3818` (-137.2%) | `1.4625` (-415.1%) | `1.4515` (-1777.7%) | Fails 25/25 SLAs across all 4 regimes + Pooled |

### `ctrl4_strong_competent` Per-Regime Breakdown (All 4 Regimes Fail Multiple Axes)
- **Drift**: `W=3.6075 (+16.0%)`, **`L=2.8581 (-152.6%) FAIL`**, `A=2.4745 (+6.1%)`, **`I=0.4112 (-43.7%) FAIL`**, **`F=0.2716 (-230.8%) FAIL`**
- **Reseating**: `W=3.8836 (+10.3%)`, **`L=3.9705 (-256.6%) FAIL`**, **`A=2.6883 (-2.0%) FAIL`**, **`I=0.5190 (-79.4%) FAIL`**, **`F=0.3958 (-434.1%) FAIL`**
- **Impulses**: `W=3.6008 (+18.9%)`, **`L=2.4607 (-160.4%) FAIL`**, `A=2.4768 (+2.7%)`, **`I=0.3702 (-42.4%) FAIL`**, **`F=0.2295 (-242.1%) FAIL`**
- **Combined**: `W=4.8212 (+10.7%)`, **`L=4.1436 (-211.2%) FAIL`**, **`A=3.3062 (-5.1%) FAIL`**, **`I=0.5400 (-68.2%) FAIL`**, **`F=0.4027 (-338.2%) FAIL`**

---

## 4. Native Harbor 0.28.0 Double Baseline Receipts & Headroom Table

- **`oracle` job**: `synth/b-verify-jobs/bme-221-neurips-thd-bar-topology-hierarchi-oracle/bme-221-neurips-thd-bar-topology__yimNywS`
  - `exception_info`: `null` · `reward.txt`: **`1.0`** · `counts`: **`46 / 46`** (`0` fail)
  - `elapsed_sec`: **`80.32s`** (`verifier.timeout_sec = 600.0s = 7.47×` oracle verify time, well above `4×`)
  - `peak_rss`: `self = 49,756 KiB + max_child = 543,484 KiB = 593,240 KiB` (`~0.57 GiB <= 3 GiB`)
- **`nop` job**: `synth/b-verify-jobs/bme-221-neurips-thd-bar-topology-hierarchi-nop/bme-221-neurips-thd-bar-topology__XjttwHx`
  - `exception_info`: `null` · `reward.txt`: **`0.0`** · `counts`: **`8 / 46`** (`38` fail) · `elapsed_sec`: `4.00s`

### Oracle vs Independent Blind Reference vs Ceilings (All 25 Continuous SLAs)

| Regime | Metric | Ceiling | Harbor Oracle | Oracle Headroom | Blind Ref (`ref_blind_bayes`) | Blind Ref Headroom |
|---|---|---:|---:|---:|---:|---:|
| **Drift** | `W` | `4.2969` | `3.184309` | **`+25.89%`** | `3.1854` | `+25.9%` |
| **Drift** | `L` | `1.1317` | `0.767823` | **`+32.15%`** | `0.7708` | `+31.9%` |
| **Drift** | `A` | `2.6356` | `1.767753` | **`+32.93%`** | `1.7685` | `+32.9%` |
| **Drift** | `I` | `0.2862` | `0.207421` | **`+27.53%`** | `0.2101` | `+26.6%` |
| **Drift** | `F` | `0.0821` | `0.051345` | **`+37.46%`** | `0.0513` | `+37.5%` |
| **Reseating** | `W` | `4.3293` | `3.171602` | **`+26.74%`** | `3.1760` | `+26.6%` |
| **Reseating** | `L` | `1.1133` | `0.804518` | **`+27.74%`** | `0.8338` | `+25.1%` |
| **Reseating** | `A` | `2.6362` | `1.756651` | **`+33.36%`** | `1.7606` | `+33.2%` |
| **Reseating** | `I` | `0.2894` | `0.221193` | **`+23.57%`** | `0.2239` | `+22.6%` |
| **Reseating** | `F` | `0.0741` | `0.054311` | **`+26.71%`** | `0.0567` | `+23.5%` |
| **Impulses** | `W` | `4.4405` | `3.289281` | **`+25.93%`** | `3.2934` | `+25.8%` |
| **Impulses** | `L` | `0.9451` | `0.737918` | **`+21.92%`** | `0.7623` | `+19.3%` |
| **Impulses** | `A` | `2.5461` | `1.846938` | **`+27.46%`** | `1.8506` | `+27.3%` |
| **Impulses** | `I` | `0.2600` | `0.198638` | **`+23.60%`** | `0.2033` | `+21.8%` |
| **Impulses** | `F` | `0.0671` | `0.050673` | **`+24.48%`** | `0.0525` | `+21.8%` |
| **Combined** | `W` | `5.4012` | `4.269294` | **`+20.96%`** | `4.2739` | `+20.9%` |
| **Combined** | `L` | `1.3316` | `0.923761` | **`+30.63%`** | `0.9517` | `+28.5%` |
| **Combined** | `A` | `3.1447` | `2.310929` | **`+26.51%`** | `2.3142` | `+26.4%` |
| **Combined** | `I` | `0.3210` | `0.229990` | **`+28.35%`** | `0.2369` | `+26.2%` |
| **Combined** | `F` | `0.0919` | `0.060455` | **`+34.22%`** | `0.0616` | `+33.0%` |
| **Pooled** | `W` | `4.5325` | `3.478621` | **`+23.25%`** | `3.4822` | `+23.2%` |
| **Pooled** | `L` | `1.1097` | `0.808505` | **`+27.14%`** | `0.8297` | `+25.2%` |
| **Pooled** | `A` | `2.6905` | `1.920568` | **`+28.62%`** | `1.9235` | `+28.5%` |
| **Pooled** | `I` | `0.2839` | `0.214311` | **`+24.51%`** | `0.2186` | `+23.0%` |
| **Pooled** | `F` | `0.0773` | `0.054196` | **`+29.89%`** | `0.0555` | `+28.2%` |

Every single one of the 25 continuous SLAs passes with `>= 20.96%` headroom on the Harbor oracle (`>= 19.3%` on our independent blind Bayesian reference), while all 6 wrong controls fail `0.0`. Temporary Docker image `bmebench-b-bme-221-neurips-thd-bar-topology-hierarchi:verify` has been removed and zero stray files or bytecode artifacts remain.
