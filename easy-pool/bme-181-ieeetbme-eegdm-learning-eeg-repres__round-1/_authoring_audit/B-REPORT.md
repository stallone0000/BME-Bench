# Role B Blind Independent Verifier Report — `bme-181-ieeetbme-eegdm-learning-eeg-repres` (Round 1)

## 1. Pre-Check: Blind Independence, Anonymity & Authenticity
- **Blind Independence**: Designed, implemented, calibrated, and self-tested the entire hidden verifier (`tests/exact_ref.py`, `tests/workloads.py`, `tests/verify_bme181.py`, `tests/test.sh`) strictly from the agent-visible public files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/`, `A-REPORT.md`, or `a-verifier/`.
- **Public Payload Integrity & Anonymity**:
  - All 9 public file SHA-256 checksums match `PUBLIC-HANDOFF.md`.
  - Zero paper title, author, venue, DOI, arXiv, GitHub URL, username, hostname, or internal path leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
  - Zero symlinks or archives in `tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/`.
  - `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64` and retains default root user.
- **Real-BME-Systems Authenticity**: Authentic two-stage scalp EEG representation and diffusion-conditioning task built directly on the upstream `PCAEmbedder` (`model.py`), `GaussianDiffusion` (`gaussian_diffusion.py`), frozen reverse operator (`engine.py`), and dual-process worker protocol (`worker.py`). Requires exact semi-Markov dual-clock Bayesian inference across polarity reversals, coupled 16-D neural-artifact intra-episode drift, subsampled AR(1) sensor noise across masked gaps, signed inter-view delays, and multi-patch outages.

## 2. Independent Verifier Architecture (`tasks/.../tests/`)
- **Files**:
  - `tests/test.sh` (executable Harbor 0.28.0 main-container entrypoint; sets 1-thread BLAS/OMP/Torch env, cleans temporary worker dirs via `trap cleanup EXIT`, always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
  - `tests/exact_ref.py` (independent exact semi-Markov Bayesian reference solver using exact AR(1) bidiagonal whitening, batched episode Cholesky solves for lengths `1..5`, 800-state/288-expiring-state log-space forward-backward smoothing, and exact across-boundary cross-covariance; cross-checked against brute-force enumeration of 22,700 discrete trajectories on `P=4` to `< 3e-10`).
  - `tests/workloads.py` (deterministic fixed-seed generator for 12 adversarial EEG regimes × 20 30-second records = 240 scored records, 4 exact calibration records with `P = 4, 6, 7, 30`, and 4 unscored interface/determinism/reuse/dropout workloads).
  - `tests/verify_bme181.py` (fresh isolated two-process worker runner enforcing `worker.py source` and `worker.py target`, 45s per-call timeout, 3072 MiB sum peak RSS, immutability, anti-bypass, and all 82 hidden checks across 8 weighted families).

### Hidden Check Families (82 Total Cases)
1. **`integrity_and_isolation` (4 checks)**: Exact SHA-256 verification of frozen `engine.py` and `worker.py`, plus exact byte-prefix SHA-256 through `# BEGIN SUBMISSION\n` for `model.py` and `gaussian_diffusion.py`.
2. **`interface_and_determinism` (4 checks)**: Interleaved determinism across distinct `P` (`<= 1e-12`), code reuse across 3 distinct `(x, t)` including exact moment accuracy (`<= 2e-5`), dropped electrodes at minimum horizon `P=2` and `P=15`.
3. **`exact_calibration_accuracy` (4 checks)**: Separate `P = 4, 6, 7, 30` calibration records with structural zeros in transition tables, self-renewals causing continuous resets, extreme relay/flip edges (`0.0`/`1.0`), censored terminal durations, and sparse/comb masks (`max |err| <= 2e-5` on `m, S, L, H`).
4. **`scored_clock_calibration` (12 checks)**: Exact posterior clock probability check (`max |H - H_ref| <= 2e-5`) on 1 ordinary scored record in each of the 12 regimes.
5. **`perturbation_response_consistency` (24 checks)**: Tweedie/cumulant finite-difference response consistency (`delta = 0.0001`, interior patches `11` and `18`, unit vectors `v`) against `L[i-1] v`, `S[i] v`, `L[i]^T v` within `0.0002` on 2 records per regime (reusing the same `code` and `t`), plus span/H checks on both perturbed outputs.
6. **`hard_structural_invariants` (12 regime groups = 240 scored records)**: Finite float64 shapes, subspace span `<= 1e-7`, zero-sum scalp voltage `<= 1e-5 uV`, `H >= -1e-10`, `|sum(H)-1| <= 1e-8`, countdown monotonicity `H[p,i,j] <= H[p+1,i-1,j-1] + 1e-8`, `S` symmetry `<= 1e-7`, and `G[p]` lower-triangle PSD `min_eig >= -1e-7`.
7. **`quantitative_regime_and_pooled_slas` (17 checks: 12 regimes + 5 pooled)**:
   - 12 adversarial regimes: `alpha_relay_reversals`, `multi_patch_outages`, `ocular_motion_coupling`, `colored_ar1_bursts`, `asymmetric_lead_delays`, `rapid_dual_clocks`, `slow_delta_theta_drift`, `high_beta_detail`, `electrode_dropouts_sparse`, `late_diffusion_target`, `early_target_noisy_source`, `coupled_adversarial_stress`.
8. **`resource_and_process_limits` (5 checks)**: Runtime `/workspace` immutability, zero temp files created by workers, zero child processes spawned by workers, sum peak RSS (`verifier + source + target <= 3072 MiB`), per-call latency `<= 45s`.

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)
All control scripts live privately under `authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/b-controls/run_r1_controls.py` (never inside `tasks/`). Every wrong control scored **`0.0`**:

| Control | Description | Reward | Pass / Total | Failed Families | Voltage (<=2.14) | Detail (<=0.786) | Gap (<=2.96) | Spectrum (<=0.487) | Uncertainty (<=2.68) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nop` | Untouched starter workspace | **0.0** | 9 / 82 | 6 / 8 | inf | inf | inf | inf | inf |
| `standalone_bypass_target_only` | Ignores `views` (`code=0`); exact target-only Bayes denoiser + valid span/PSD/`H` | **0.0** | 49 / 82 | 4 / 8 | **2.6626** | **1.0237** | 2.6473 | **0.7574** | **5.2009** |
| `decoupled_per_patch_no_polarity_no_drift` | Exact AR(1) views + artifacts + target per patch; ignores polarity `e`, dual clocks, and drift | **0.0** | 50 / 82 | 4 / 8 | **4.4110** | **1.7001** | 2.6329 | 0.4522 | **19.7509** |
| `r0_winning_strategy_replay` | Archived Round-0 winning strategy (exact whitened views + 400-state dual-clock HSMM on `(a,b,ra,rb)`, no Round-1 polarity relay or intra-episode drift) | **0.0** | 50 / 82 | 4 / 8 | **4.3887** | **1.6916** | 2.4101 | 0.4166 | **19.5620** |
| `strong_competent_baseline_hmm_viterbi_kalman` | Full Round-1 views + target + polarity `e`/`flip` + `drift[a,b,k]` via 1st-order Markov 32-state HMM (mean-duration hazards) + Viterbi-segmented RTS Kalman smoother | **0.0** | 52 / 82 | 4 / 8 | 1.5739 | 0.6046 | 2.5379 | 0.3705 | **3.8897** |

Every non-exact control fails **4–6 distinct hidden families**, including failing all 12/12 scored regimes on quantitative ceilings (the strong HMM/Viterbi/Kalman baseline alone exceeds the pooled Uncertainty ceiling by +45.1% and fails all 12 regimes, all 4 exact calibration records, all 12 scored `H` checks, and reused-code exactness).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**:
  - `reward.txt`: **`1.0`** (`82/82` passed, `0` failed, `0` Harbor exceptions)
  - Verifier elapsed: **`92.63s`** (total Harbor job `1m 47s`; `verifier.timeout_sec = 900.0s` = **9.7×** oracle verify time, well above the `>= 4×` requirement)
  - Peak total RSS: **`2022.0 MiB`** (`verifier=796.1`, `src=582.6`, `tgt=643.3` <= `3072 MiB`), max worker call latency **`1.032s`** (`<= 45s`)
  - Blind cross-verification accuracy (Role A `oracle` vs Role B independent `exact_ref.py`):
    - `cal_p4`: `m=4.49e-11`, `S=3.48e-10`, `L=8.12e-10`, `H=4.20e-12`
    - `cal_p6`: `m=1.29e-11`, `S=9.41e-11`, `L=4.52e-11`, `H=1.49e-12`
    - `cal_p7`: `m=6.02e-11`, `S=8.99e-10`, `L=7.57e-10`, `H=1.66e-12`
    - `cal_p30`: `m=1.21e-08`, `S=2.60e-07`, `L=1.87e-07`, `H=8.93e-10`
    - 12 scored `H` checks: max error `1.19e-09` (`<= 2e-5`)
    - 24 perturbation checks: `24/24` pass (`<= 5.0e-5` vs `2e-4`)
    - Interleaved determinism: `max_diff = 0.000e+00` (`<= 1e-12`)
- **Harbor `nop`**:
  - `reward.txt`: **`0.0`** (`9/82` passed, `73/82` failed, `0` Harbor exceptions, verifier elapsed `9.625s`, total Harbor job `25s`)

### Oracle Quantitative Headroom Table

| Metric | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Regime | Regime Ceiling | Min Regime Headroom |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Voltage** | 1.3702 | 2.140 | **36.0%** | 1.4884 | 2.340 | **36.4%** |
| **Detail** | 0.5259 | 0.786 | **33.1%** | 0.5714 | 0.866 | **34.0%** |
| **Gap** | 2.1965 | 2.960 | **25.8%** | 2.3371 | 3.280 | **28.7%** |
| **Spectrum** | 0.3711 | 0.487 | **23.8%** | 0.3998 | 0.530 | **24.6%** |
| **Uncertainty** *(binding)* | 2.1515 | 2.680 | **19.7%** | 2.4455 | 2.980 | **17.9%** |

### Per-Regime Oracle Scores (12 Regimes × 20 Records)

| Regime | Voltage (<=2.34) | Detail (<=0.866) | Gap (<=3.28) | Spectrum (<=0.530) | Uncertainty (<=2.98) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `r00_alpha_relay_reversals` | 1.3213 | 0.4528 | 2.0562 | 0.3581 | 2.1612 |
| `r01_multi_patch_outages` | 1.3658 | 0.5213 | 2.1570 | 0.3818 | 2.1773 |
| `r02_ocular_motion_coupling` | 1.4318 | 0.5661 | 2.2259 | 0.3841 | 2.2556 |
| `r03_colored_ar1_bursts` | 1.3832 | 0.5384 | 2.2959 | 0.3713 | 1.9994 |
| `r04_asymmetric_lead_delays` | 1.4884 | 0.5714 | 2.3241 | 0.3977 | 2.2588 |
| `r05_rapid_dual_clocks` | 1.4009 | 0.5366 | 2.2522 | 0.3710 | 2.2830 |
| `r06_slow_delta_theta_drift` | 1.3153 | 0.4768 | 2.1384 | 0.3665 | 2.1276 |
| `r07_high_beta_detail` | 1.2332 | 0.5158 | 2.0432 | 0.3294 | 2.0225 |
| `r08_electrode_dropouts_sparse` | 1.3193 | 0.4994 | 2.1515 | 0.3605 | 2.1553 |
| `r09_late_diffusion_target` | 1.3543 | 0.5187 | 2.3371 | 0.3781 | 1.9912 |
| `r10_early_target_noisy_source` | 1.4572 | 0.5571 | 2.0740 | 0.3998 | 2.4455 |
| `r11_coupled_adversarial_stress` | 1.3712 | 0.5561 | 2.3023 | 0.3548 | 1.9408 |

## 5. Verdict
All blind independence, anonymity, authenticity, discrimination (5/5 wrong controls including Round-0 replay and strong HMM/Viterbi/Kalman baseline score `0.0`), resource hygiene, and native Harbor 0.28.0 double-baseline (`oracle=1.0`, `nop=0.0`, `0` exceptions, `92.63s` verify time, `19.7%` binding oracle headroom) requirements are satisfied. Status: **`ready_for_c`**.
