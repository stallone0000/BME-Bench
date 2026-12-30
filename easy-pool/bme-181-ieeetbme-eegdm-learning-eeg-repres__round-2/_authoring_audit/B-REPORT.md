# Role B Blind Independent Verification Report — `bme-181-ieeetbme-eegdm-learning-eeg-repres`

## 1. Pre-Check & Blind Independence Audit
- **Strict Blindness**: All hidden verification code ([exact_ref.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/exact_ref.py), [workloads.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/workloads.py), [verify.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/verify.py), [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/test.sh)) was designed, mathematically verified against an independent brute-force discrete path enumerator (`P=2` full 4×4×5×5 and `P=3, 4` sparse; max abs diff `2.2e-14` to `5.9e-11`) and perturbation Jacobian identity (`~1e-11`), and frozen **without reading `solution/`**.
- **Public Handoff & Anonymity**: All 9 public files matched their SHA-256 digests in [PUBLIC-HANDOFF.md](file:///data/shared/benchmarks/bme-bench/authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/PUBLIC-HANDOFF.md). Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, or internal paths appear in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Real-BME-Systems Authenticity**: The task directly extends the upstream `PCAEmbedder` (`model.py`) and `GaussianDiffusion` (`gaussian_diffusion.py`) classes, runs them in two separate persistent Python processes via `worker.py` with a 512-float conditioning bottleneck, and evaluates reconstructions through the frozen `engine.reverse` diffusion operator (`clip_denoised=False`) under a coupled scalp-EEG acquisition model (two semi-Markov renewal clocks, episode-coupled neural/artifact AR(1) drift, bivariate-normal thresholded polarity/backup-bank monitors with 0.02 digital error, contact flips, lead-bank settling, delays, colored AR(1) sensor noise, and receiver outages).
- **Contract Consistency**: Zero ambiguities or contradictions found in `CONTRACT.md`; blind independent exact posterior matched the oracle to `~1e-14`–`2.5e-12` across all 10 exactness checks.

---

## 2. Independent Hidden Verifier Architecture (9 Families, 56 Mandatory Checks)

| # | Family | Cases | What Is Verified |
|---|---|---:|---|
| 1 | `integrity_and_execution` | 7 | Exact SHA-256 of frozen `engine.py` & `worker.py`, exact pre-marker prefix SHA-256 of `model.py` & `gaussian_diffusion.py`, anti-bypass proof that `code` genuinely carries view observations into `condition`, total `VmHWM` peak RSS `<= 3072 MiB` (source + target + verifier), per-request timeout `<= 45s`, zero child processes spawned, `/workspace` and worker temp dir immutability |
| 2 | `interface_determinism_and_reuse` | 4 | Dropped electrodes across all views (structural + exact `<= 2e-5`), boundary `P=2`, `t=0`, `t=999`, extreme AR(1) `|rho|=0.92`, large positive/negative delays, code reuse with completely unrelated `(x, t)` (structural + exact `<= 2e-5`), determinism `<= 1e-12` after interleaved calls |
| 3 | `exact_calibration_suite` | 4 | 4 calibration records (`P = 4, 6, 7, 30`) with sparse probability tables (exact zeros), forced repeated labels, simultaneous expiry, 90% sparse observations + dropped electrodes, high BVN jitter correlation, aggressive monitor truncation, and full-horizon exactness (`<= 2e-5` on `m, S, L, H`) |
| 4 | `perturbation_jacobian_consistency` | 8 | 2 scored records per regime (`x ± 0.0001 F v` on interior patch `i`, same `code` and `t`): finite-difference response `(1-q)/sqrt(q) * (m+ - m-)/0.0002` checked against `(L[i-1]v, S[i]v, L[i]^T v)` within `2e-4`, plus structural checks on perturbed predictions |
| 5 | `regime_0_burst_switch` | 7 | 48 × 30s records (alpha/beta burst EEG, tight monitor thresholds, moderate delays, burst outages): all 48 structural invariants (`Z` span `1e-7`, zero-sum scalp voltage `1e-5 uV`, `H` non-neg/sum/countdown, `S` symmetry, `G[p]` PSD), scored record #0 exactness `<= 2e-5`, and 5 per-regime SLA ceilings |
| 6 | `regime_1_motion_drift` | 7 | 48 × 30s records (heavy shared motion artifacts, strong bidirectional neural-artifact `drift` mixing, strongly colored AR(1) noise `rho in [0.45, 0.82]`, high contact `flip`): 48 structural checks, scored record #0 exactness `<= 2e-5`, and 5 per-regime SLA ceilings |
| 7 | `regime_2_outage_latency` | 7 | 48 × 30s records (severe pattern-3 outages, asymmetric positive/negative inter-view delays, distinct `backup` lead montage & slow post-renewal settling): 48 structural checks, scored record #0 exactness `<= 2e-5`, and 5 per-regime SLA ceilings |
| 8 | `regime_3_coupled_clocks` | 7 | 48 × 30s records (strongly coupled dual-clock durations/jumps with frequent repeated labels & simultaneous expiries, high BVN monitor jitter correlation `0.72`, scaled view 2 gain): 48 structural checks, scored record #0 exactness `<= 2e-5`, and 5 per-regime SLA ceilings |
| 9 | `pooled_sla_acceptance` | 5 | Arithmetic mean across all 4 regimes checked against pooled ceilings (`Voltage <= 2.22`, `Detail <= 0.816`, `Gap <= 2.38`, `Spectrum <= 0.462`, `Uncertainty <= 3.50`) |

---

## 3. Independent Wrong-Control Discrimination Matrix (5 Controls)

All controls were executed in isolated Docker containers (`--rm --cpus=2`, 1 thread per BLAS/Torch/OpenMP) against the frozen hidden verifier. Private scripts and JSON outputs are stored in `authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/b-controls/`.

| Control | Strategy | Reward | Pass / Total | Failed Families | Pooled Scores (`V / D / G / Sp / U`) | Key Failure Modes |
|---|---|---:|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 7 / 56 | **9 / 9** | N/A (structural fail) | Fails anti-bypass, `Z` span, exactness, perturbations, all 48×4 structural & SLA checks |
| `ctrl2_standalone_bypass` | Target-only MMSE shrinkage inside `F` span, valid PSD `S` & uniform countdown `H`, ignores `views`/`code` | **0.0** | 39 / 56 | **8 / 9** | `1.944 / 0.817 / 1.951 / 0.405 / 3.789` | Fails anti-bypass (`code_bottleneck_actually_used`), all 10 exactness checks, `Detail` (`0.8169 > 0.816`), `Uncertainty` (`3.7886 > 3.50`) |
| `ctrl3_decoupled_myopic_patch` | Full 292-float AR(1)+artifact+delay `code` + exact per-patch GMM over `(a,b,d,e)`, ignores `drift`/clocks/monitors | **0.0** | 42 / 56 | **7 / 9** | `1.850 / 0.776 / 1.949 / 0.391 / 3.597` | Fails all 10 exactness checks and `Uncertainty` (`3.5972 > 3.50`) across regimes & pooled |
| `ctrl4_strong_no_monitor` | **Strong Competent Baseline A**: full 292-float exact AR(1) + artifact + `drift` + 1600-state dual-clock semi-Markov FB + exact cross-boundary `L`, omits only data-conditioned truncated BVN monitor coupling | **0.0** | 46 / 56 | **6 / 9** | `1.634 / 0.655 / 1.779 / 0.348 / 2.973` | Fails all 10 exact posterior checks across 6 families with errors up to `1.32` (`m`), `20.0` (`S`), `5.69` (`L`), `0.414` (`H`) vs `2e-5` tol |
| `ctrl5_strong_viterbi_map_kalman` | **Strong Competent Baseline B**: full 292-float exact AR(1) + artifact + `drift` + monitor-aware Viterbi MAP discrete trajectory + exact Kalman smoother | **0.0** | 41 / 56 | **7 / 9** | `1.714 / 0.706 / 1.867 / 0.355 / 4.073` | Fails all 10 exactness checks (errors up to `8.75` on `m`, `52.9` on `S`, `1.00` on `H`) AND blows up `Uncertainty` across ALL 4 regimes (`3.78–4.37 > 3.59`) and pooled (`4.0732 > 3.50`, `-16.4%`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle` job**: `bme-181-ieeetbme-eegdm-learning-eeg-repres-oracle`
  - **Reward**: `1.0` (`56 / 56` pass, `0` fail, `0` Harbor exceptions)
  - **Verifier elapsed time**: `178.0 s` (`verifier.timeout_sec = 900.0 s` = **5.06×** oracle verify time, exceeding the `>= 4×` budget)
  - **Max per-request latency**: `1.447 s` (`<= 45.0 s`)
  - **Peak combined RSS**: `2078.8 MiB` (`source=582.3`, `target=731.8`, `verifier=764.7`; `<= 3072.0 MiB`)
  - **Exactness error across all 10 checks**: `max |err| <= 2.50e-12` (vs `2.0e-5` threshold)
  - **Perturbation Jacobian error across all 8 checks**: `max |err| <= 5.78e-9` (vs `2.0e-4` threshold)
- **Harbor `nop` job**: `bme-181-ieeetbme-eegdm-learning-eeg-repres-nop`
  - **Reward**: `0.0` (`7 / 56` pass, `49` fail, `0` Harbor exceptions, `17.5 s`)

### Oracle Quantitative SLA & Headroom Table

| Scope | Voltage | Detail | Gap | Spectrum | Uncertainty |
|---|---:|---:|---:|---:|---:|
| **Pooled Ceiling** | **2.22** | **0.816** | **2.38** | **0.462** | **3.50** |
| **Oracle Pooled** | `1.6297` (**+26.6%**) | `0.6529` (**+20.0%**) | `1.7768` (**+25.3%**) | `0.3466` (**+25.0%**) | `2.9578` (**+15.5%**) |
| **Per-Regime Ceiling** | **2.27** | **0.837** | **2.44** | **0.478** | **3.59** |
| `regime_0_burst_switch` | `1.6225` (+28.5%) | `0.6473` (+22.7%) | `1.7764` (+27.2%) | `0.3404` (+28.8%) | `2.9277` (+18.4%) |
| `regime_1_motion_drift` | `1.6763` (+26.2%) | `0.6808` (+18.7%) | `1.8024` (+26.1%) | `0.3718` (+22.2%) | `3.0503` (+15.0%) |
| `regime_2_outage_latency` | `1.6227` (+28.5%) | `0.6415` (+23.4%) | `1.7861` (+26.8%) | `0.3395` (+29.0%) | `2.9353` (+18.2%) |
| `regime_3_coupled_clocks` | `1.5974` (+29.6%) | `0.6419` (+23.3%) | `1.7425` (+28.6%) | `0.3347` (+30.0%) | `2.9179` (+18.7%) |

All 25 continuous SLA checks have `>= 15.0%` oracle headroom, with the binding continuous axes (`Uncertainty` `+15.5%`, `Detail` `+20.0%`) squarely in the `15%–24%` sweet spot.

---

## 5. Verdict
`ready_for_c` — All blind independent verification gates, 5/5 wrong-control discriminations, and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` baselines passed with zero defects.
