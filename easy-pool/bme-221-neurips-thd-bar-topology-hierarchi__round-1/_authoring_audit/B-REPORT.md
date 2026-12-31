# Role B Blind Independent Verification Report · Round 1

- **Task ID**: `bme-221-neurips-thd-bar-topology-hierarchi`
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`)
- **Verdict**: `ready_for_c`

---

## 1. Strict Blind Pre-Check & Authenticity Audit

1. **Blind Independence**: All hidden test logic, adversarial probes, 96-recording scored suite (`tasks/bme-221-neurips-thd-bar-topology-hierarchi/tests/`), and an independent reference Bayesian solver (`ref_blind_bayes`) were designed, calibrated, written, and frozen solely from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without reading `solution/` or Role A's authoring reports.
2. **Day-1 Anonymity & Integrity**:
   - All 8 SHA-256 digests in `PUBLIC-HANDOFF.md` matched `instruction.md`, `task.toml`, and `environment/**` byte-for-byte.
   - Zero provenance leaks (no paper title, author names, venue, DOI, arXiv/GitHub URLs, usernames, hostnames, internal paths, or mirror references) in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
   - `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default `root` user, and enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
3. **Real-BME-Systems Authenticity**:
   - Anchored directly on the real 90-channel 10-20 multiscale scalp EEG hierarchy (`model/standard_1020_chorder.py`, 5 scales: `1, 3, 12, 36, 90` = 142 nodes) and residual multiscale decoder (`Phi` + `NormMSVectorQuantizer.decode` / `regional` in `model/norm_ms_quantizer.py`).
   - Requires genuine coupled online Bayesian inference across: (a) 5-level tree categorical tokens with temporal root/zone Markov transitions, (b) discrete switching pickup interference `field[u]`, (c) per-electrode 3-vector monitor coupling gains `g[i]` with unknown per-recording reset rate `h` and drift `s` under periods of near-zero out-of-band monitor energy, (d) heavy-tailed impulsive sample contamination (`95 µV`, unknown rate `p`), and (e) calibrated posterior marginals `P` and expected band amplitudes `A` obeying exact Jensen/triangle physical inequalities.
4. **Contract Clarity**: `CONTRACT.md` is unambiguous across interface, physical bounds, conditional expectations on missing zones (`W`, `A`, `O`), innovation/conforming split (`I`, `F`), local contrast (`L`), and all 30 unrounded float64 ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 copies `tests/` into `/tests/` inside the `main` container after agent exit and runs `/tests/test.sh`:

- `tests/test.sh`: creates `/logs/verifier`, configures 2-thread CPU caps and `trap cleanup EXIT`, runs `/tests/run_verifier.py`, and guarantees clean `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`).
- `tests/ref_model.py`: independent frozen copy of `standard_1020`, `ms_ch_dict`, `ch_nums`, `Phi(6, 0.5)`, `decode`, tree ancestry, exact SHA-256 checksums of immutable files and the 4768-byte fixed prefix of `model/norm_ms_quantizer.py`, and exact per-packet physical validator (`P >= 0`, `P <= 1 + 1e-9`, `|sum(P,1)-1| <= 1e-7`, `A in [0, 100]`, Jensen lower bound `A >= ||D|| - 1e-6`, triangle upper bound `A <= sum_s E[||contrib_s||] + 1e-6`).
- `tests/worker.py`: isolated receiver subprocess communicating packet-by-packet over dedicated binary IPC file descriptors (`pass_fds`), with `stdin=/dev/null` and captured `stdout` (strict silent-stdout enforcement). Structurally enforces causality: packet `t+1` is never sent until packet `t` returns `(P, A)`.
- `tests/workloads.py`: deterministic fixed-seed generator for interface probes, 7 adversarial edge-case probes, and the 96-recording scored suite (`24` 24-packet recordings per regime across `Drift`, `Reseating`, `Impulses`, `Combined`, with `h in [0.02, 0.12]`, `s in [0.03, 0.07]`, `p in [0.05, 0.12]`, monitor coefficient norms `12-24 µV`, extended low-OOB monitor blocks, rotating zone outages, multi-step outages, isolated drops, and `M=0` complete lead loss).
- `tests/run_verifier.py`: orchestrates **7 hidden test families (52 mandatory checks)** and enforces the memory RSS gate (`ru_self + ru_children <= 3,145,728 KiB`).

### Hidden Test Families (7 Families, 52 Mandatory Checks)

| Family | Checks | Coverage |
|---|---:|---|
| `F1_integrity_and_antibypass` | 5 | Immutable `model/__init__.py`, `standard_1020_chorder.py`, fixed prefix of `norm_ms_quantizer.py`, silent stdout across all worker runs, no workspace side writes |
| `F2_interface_and_determinism` | 5 | Writable non-aliasing snapshots & caller mutation independence, interleaved/repeat/causal prefix determinism (`<= 1e-12`), row-order permutation invariance (`P <= 1e-7`, `A <= 1e-6`), input-response check (`+2*book[2]@bank` -> `dP > 1e-3`, `dA > 1e-2`), fresh-process determinism (`<= 1e-12`) |
| `F3_edge_and_physical_probes` | 7 | `M=0` at startup + recovery, `M=1` single lead stream, `M=90` noiseless, anisotropic `sigma` `0.3..25.0 µV`, rotated orthogonal kernels, near-Nyquist carriers `(95,97,99)` / `(1,49,99)` Hz, zero-OOB `aux` + heavy impulses |
| `F4_regime_drift` | 7 | 24 hidden Drift recordings (`s in [0.058, 0.07]`, 14 low-OOB packets, 6 rotating zone outages): per-packet physical checks + `W, L, A, I, F, O` ceilings |
| `F5_regime_reseating` | 7 | 24 hidden Reseating recordings (`h in [0.095, 0.12]`, 12 low-OOB packets, 6 rotating zone outages): per-packet physical checks + `W, L, A, I, F, O` ceilings |
| `F6_regime_impulses` | 7 | 24 hidden Impulses recordings (`p in [0.105, 0.12]`, 10 low-OOB packets, zone outage + `M=0` burst): per-packet physical checks + `W, L, A, I, F, O` ceilings |
| `F7_regime_combined_and_pooled` | 14 | 24 hidden Combined recordings (high `h, s, p`, 14 low-OOB packets, 2-step + rotating + `M=0` outages): physical checks + 6 Combined ceilings + 6 Pooled ceilings + RSS gate (`<= 3 GiB`) |

---

## 3. Discrimination Control Matrix (6 Wrong Controls + Blind Reference)

All controls were evaluated inside `bmebench-b-bme-221-neurips-thd-bar-topology-hierarchi:verify` (`--rm --cpus=2`, 2-thread caps) against the frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Elapsed | Peak RSS (KiB) | Failing Families / Key Violations |
|---|---|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 6 / 24 | 1.91s | 1,044,172 | `F2..F7` (`NotImplementedError`) |
| `ctrl2_standalone_bypass` | Standalone non-`nn.Module` bypass altering fixed prefix | **0.0** | 5 / 24 | 1.58s | 1,038,940 | `F1` (`immutable_fixed_prefix`), `F2` (not `torch.nn.Module`), `F3..F7` |
| `ctrl3_decoupled_naive` | Valid `nn.Module` using myopic per-leaf OLS (ignores `aux`, impulses, pickup, temporal state, Jensen gap) | **0.0** | 22 / 52 | 92.73s | 1,070,012 | All 30/30 SLA ceilings across `F4..F7` (Pooled `W=416.15`, `L=11.87`, `A=157.28`, `I=1.206`, `F=1.074`, `O=1.176`) |
| `ctrl4_strong_competent_baseline` | Independent bug-free strong baseline: Huber-IRLS + OOB Schur-complement Kalman tracker with Bayesian reset gate + **exact** 1875-state HMM + **exact** 5-level tree BP + **exact** amplitude `A`, decoupled from discrete tree likelihood | **0.0** | 45 / 52 | 183.97s | 1,075,052 | 7 failures across **3 regimes + Pooled** (`F4`, `F5`, `F7`) on `L` & `F`: `drift_L=2.194>2.10`, `reseating_L=2.765>2.145`, `reseating_F=0.244>0.217`, `combined_L=2.951>2.21`, `combined_F=0.275>0.253`, `pooled_L=2.423>2.07`, `pooled_F=0.222>0.218` |
| `ctrl5_r0_winner_archived` | Archived Round 0 `gpt-6.2-sol medium` winning solver | **0.0** | 27 / 52 | 163.19s | 1,077,700 | 25/30 SLA failures across all 4 regimes (`F4..F7`: Pooled `W=46.31`, `L=15.36`, `A=22.08`, `I=1.213`, `F=1.084`) |
| `ctrl6_role_a_strong_baseline` | Role A's archived `strong_competent_baseline` cross-checked against Role B's blind verifier | **0.0** | 50 / 52 | 135.40s | 1,079,336 | 2 failures across `F4` & `F7`: `drift_L=2.335>2.10`, `pooled_L=2.155>2.07` |
| `ref_blind_bayes` | Role B's independent blind Bayesian solver (joint 2-component `g` marginalization + spike-and-slab EM + exact HMM & tree BP + online `(h,s,p)`) | **1.0** | **52 / 52** | 390.29s | 1,083,860 | None (min headroom `16.04%` on `combined_I`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward.txt = 1.0`, `0` exceptions, verifier elapsed **`116.42s`** (`verifier.timeout_sec = 600.0s` = **5.15×** oracle verify time `>= 4×`), peak RSS **`1,081,812 KiB`** (`1.03 GiB <= 3.00 GiB`, 65.6% memory headroom), **52 / 52** checks passed.
- **Harbor `nop`**: `reward.txt = 0.0`, `0` exceptions, verifier elapsed `2.79s`, **6 / 24** checks passed.

### Oracle vs. Blind Reference vs. Strong Baseline vs. Ceilings (All 30 Continuous SLAs)

| Regime | Axis | Ceiling | Harbor Oracle | Oracle Headroom | Blind Ref (`ref_blind_bayes`) | Strong Baseline (`ctrl4`) |
|---|---|---:|---:|---:|---:|---:|
| **Pooled** | W | 18.460 | 12.8626 | 30.32% | 12.9319 | 14.7357 |
| **Pooled** | L | 2.070 | 1.4454 | 30.18% | 1.5048 | **2.4228 (FAIL)** |
| **Pooled** | A | 8.220 | 5.5619 | 32.34% | 5.5980 | 6.4880 |
| **Pooled** | I | 0.550 | 0.4475 | 18.63% | 0.4571 | 0.5148 |
| **Pooled** | F | 0.218 | 0.1611 | 26.11% | 0.1619 | **0.2218 (FAIL)** |
| **Pooled** | O | 0.425 | 0.3231 | 23.98% | 0.3231 | 0.3252 |
| **Drift** | W | 17.550 | 11.2128 | 36.11% | 11.2472 | 12.2924 |
| **Drift** | L | 2.100 | 1.5258 | 27.34% | 1.5544 | **2.1939 (FAIL)** |
| **Drift** | A | 8.300 | 5.1402 | 38.07% | 5.1609 | 5.6859 |
| **Drift** | I | 0.560 | 0.4470 | 20.18% | 0.4540 | 0.4975 |
| **Drift** | F | 0.227 | 0.1647 | 27.43% | 0.1627 | 0.2011 |
| **Drift** | O | 0.380 | 0.2800 | 26.33% | 0.2800 | 0.2800 |
| **Reseating** | W | 17.650 | 11.3927 | 35.45% | 11.5061 | 14.1573 |
| **Reseating** | L | 2.145 | 1.4182 | 33.88% | 1.5186 | **2.7654 (FAIL)** |
| **Reseating** | A | 8.350 | 5.1589 | 38.22% | 5.2177 | 6.4920 |
| **Reseating** | I | 0.566 | 0.4445 | 21.46% | 0.4583 | 0.5322 |
| **Reseating** | F | 0.217 | 0.1581 | 27.13% | 0.1614 | **0.2443 (FAIL)** |
| **Reseating** | O | 0.380 | 0.2895 | 23.80% | 0.2895 | 0.2980 |
| **Impulses** | W | 16.600 | 12.7438 | 23.23% | 12.8017 | 13.5592 |
| **Impulses** | L | 1.960 | 1.2923 | 34.07% | 1.3409 | 1.7808 |
| **Impulses** | A | 7.570 | 5.3010 | 29.97% | 5.3312 | 5.7352 |
| **Impulses** | I | 0.524 | 0.4056 | 22.60% | 0.4141 | 0.4479 |
| **Impulses** | F | 0.198 | 0.1344 | 32.11% | 0.1359 | 0.1670 |
| **Impulses** | O | 0.498 | 0.3672 | 26.27% | 0.3672 | 0.3672 |
| **Combined** | W | 22.880 | 16.1011 | 29.63% | 16.1725 | 18.9340 |
| **Combined** | L | 2.210 | 1.5452 | 30.08% | 1.6051 | **2.9509 (FAIL)** |
| **Combined** | A | 8.860 | 6.6476 | 24.97% | 6.6823 | 8.0389 |
| **Combined** | I | 0.598 | 0.4930 | **17.56%** | 0.5021 | 0.5814 |
| **Combined** | F | 0.253 | 0.1870 | 26.08% | 0.1876 | **0.2747 (FAIL)** |
| **Combined** | O | 0.450 | 0.3556 | 20.97% | 0.3556 | 0.3556 |

Minimum oracle headroom across all 30 ceilings is **17.56%** (`combined_I`), well above the 15% fairness floor and tightly aligned with the independent blind reference solver (`16.04%` min headroom). Temporary image `bmebench-b-bme-221-neurips-thd-bar-topology-hierarchi:verify` was removed after verification with zero orphaned containers.
