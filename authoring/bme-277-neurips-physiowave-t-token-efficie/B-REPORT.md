# Role B Blind Independent Grader & Verification Report

- **Task ID**: `bme-277-neurips-physiowave-t-token-efficie`
- **Theme / Stack**: `T01_BSP` / `neuro-signal`
- **Verdict**: `ready_for_c` (`harbor_oracle_reward = 1.0`, `harbor_nop_reward = 0.0`, `wrong_controls_failed = 5`)

---

## 1. Blind Pre-Check & Authenticity Audit

Conducted strictly on agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/frontend.py`, `environment/smoke.py`, and `PUBLIC-HANDOFF.md`) prior to reading `solution/`:

- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, username, hostname, or internal path leaks across `tasks/bme-277-neurips-physiowave-t-token-efficie/**` (verified via case-insensitive recursive grep).
- **Container & Harbor Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OMP/Torch caps, and copies only public files.
- **Real-BME-Systems Authenticity**: Confirmed genuine biomedical signal processing system tightly integrated with the upstream multiscale wavelet-token front end (`Mixer` with `pywt.swt(..., 'sym4', level=3)`, grouped synthesis convolution, adaptive scale-normalized block statistics, and patch normalization). The task requires coupled estimation of clean scalp potentials (volume-conducted + local components), fractional per-window split-clock delays, and continuous contact reliability under unflagged intermittent faults and persistent packet loss.
- **Contract Consistency**: `environment/CONTRACT.md` is mathematically unambiguous and self-consistent across array shapes, dtypes, acquisition interpolation convention, fault definitions, metric formulas, and resource limits (`500s`, 2 CPU threads, `<= 3 GiB`).

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Implemented completely independently from `CONTRACT.md` in:
- `tests/b_phantoms.py`: Deterministic 12-regime × 2-subject (24 scored sessions) spherical volume-conduction scalp EEG phantom generator plus a `B=32` boundary/sparse-row session.
- `tests/b_verify.py`: Isolated evaluator running inside the main container with `/workspace` on `sys.path` and an unrelated temporary working directory (`tmp_cwd`).
- `tests/test.sh`: Harbor 0.28.0 entrypoint with `trap cleanup EXIT`, 2-thread limits, timeout wrapper (`540s < 600s`), and structured `/logs/verifier/results.json` + `/logs/verifier/reward.txt` output.

### Hidden Families (14 Families, 48 Mandatory Checks)

1. **`integrity_and_contract` (6 checks)**:
   - Byte-for-byte SHA-256 verification of frozen prefix (`frontend.py[:5589]`, `6630aa2f...`), non-starter diff check, and AST audit preventing method shadowing of frozen `Mixer` methods (`__init__`, `_block_stats`, `_alpha`, `_synthesise`, `forward`, `tokens`, `restore`).
   - Import and execution from an unrelated CWD with `/workspace` on `sys.path`.
   - Smoke `B=1` interface check + anti-bypass spy verifying `Mixer.restore` genuinely invokes `Mixer.decode` with bit-exact frozen `Mixer.tokens(x)` features, without mutating inputs or frozen operator weights/buffers.
   - Boundary & sparse-row contract check (`B=32` session with async rows having 0, 1, 2, and 3 received packets, `h = 0`, and `h = ±D`).
   - Cross-session statelessness & determinism check (re-running boundary session after an unrelated intervening session with max diff `<= 1e-5`).
   - Resource budget check (`elapsed <= 500s`, peak RSS `<= 3072 MiB`).
2. **12 Adversarial Clinical/Physical Regimes (`R01`–`R12`, 36 checks = 2 subject contract validations + 1 regime-ceiling check per regime)**:
   Balanced across 6×`C=24` / 6×`C=32`, 6×`f=256 Hz` / 6×`f=512 Hz`, `K ∈ {5, 6, 7}`, per-packet missing rates in `[20%, 40%]`, session fault rates in `[10%, 25%]`, all 8 fault types (`drift`, `step`, `pop`, `line`, `muscle`, `rhythm`, `noise`, `atten`), and diverse delay profiles:
   - `R01_resting_alpha_beta_baseline` (`C=24, f=256, K=5`, uniform fractional delays)
   - `R02_sleep_spindles_and_transients` (`C=32, f=256, K=6`, 11–16 Hz spindles + K-complexes)
   - `R03_high_rate_beta_low_gamma` (`C=24, f=512, K=6`, high-rate beta/low-gamma modulation)
   - `R04_heavy_persistent_packet_loss` (`C=32, f=256, K=5`, 35% persistent multi-patch dropouts + zero draws)
   - `R05_severe_contact_fault_storm` (`C=32, f=512, K=6`, 22% persistent multi-patch faults)
   - `R06_moderate_borderline_faults` (`C=24, f=512, K=5`, moderate 0.32–1.8 RMS faults + half-sample delays)
   - `R07_line_pickup_and_rhythmic_interference` (`C=24, f=256, K=6`, 50/60 Hz pickup + in-band rhythmic interference)
   - `R08_impulsive_pops_steps_muscle` (`C=32, f=256, K=7`, heavy-tailed pops, contact steps, EMG bursts, clustered delays)
   - `R09_severe_attenuation_and_drift` (`C=32, f=512, K=7`, severe attenuation `g ∈ [0.02, 0.24]` + drift)
   - `R10_extreme_boundary_delays` (`C=24, f=512, K=5`, boundary delays `|h| ∈ [0.65D, D]`, `±D`, and `0`)
   - `R11_high_local_activity_low_snr` (`C=32, f=256, K=6`, high local RMS `0.142`, high white noise `σ = 0.200`)
   - `R12_nonstationary_bursts_half_sample` (`C=24, f=512, K=6`, rapid envelope shifts + half-sample fractional delays)
3. **`pooled_sla` (6 checks)**:
   - Arithmetic mean over all 12 regimes checked against all 6 pooled limits (`Gap`, `Fault`, `Intact`, `Clock`, `Shape`, `Trust`), with `Shape` computed via an independent frozen `RefMixer(f).tokens` on float32 waveforms and float64 error reductions.

---

## 3. Wrong-Control Discrimination Matrix

All 5 independent wrong controls (kept privately under `authoring/.../b-controls/`) were executed inside Docker (`--cpus=2`, 2-thread caps) against `tasks/.../tests/`:

| Control | Description | Pass / Total | Reward | Pooled Metrics (`Gap / Fault / Intact / Clock / Shape / Trust`) | Failure Mode |
|---|---|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter `frontend.py` | 0 / 1 | **0.0** | n/a (aborted) | Unchanged starter rejected |
| `ctrl2_bypass` | Keeps frozen prefix, shadows `Mixer.restore` bypassing `Mixer.tokens` | 0 / 1 | **0.0** | n/a (aborted) | AST frozen-method override check caught bypass |
| `ctrl3_decoupled` | Low-pass + static sync PCA, `h_est = 0`, amplitude heuristic `q` | 30 / 48 | **0.0** | `0.5637 / 1.1878 / 139.51 / 4.396 / 0.6579 / 0.5852` | Failed all 12 regimes and all 6 pooled SLAs |
| `ctrl4_strong_baseline` | Bug-free IRLS/EM-PCA (`K ∈ {5,6,7}` eigengap) + parabolic sub-sample xcorr + window-level unshifting + Wiener local residual + excess-variance `q` | 36 / 48 | **0.0** | `0.1732 / 0.1830 / 1.4871 / 0.3602 / 0.2081 / 0.0519` | Passed `Gap/Fault/Clock/Shape`, failed **10/12 regimes** and **2 pooled SLAs** (`Intact`, `Trust`) |
| `ctrl5_strong_thresh_q` | `ctrl4` upgraded with thresholded good-packet `q` calibration | 41 / 48 | **0.0** | `0.1732 / 0.1830 / 1.4871 / 0.3602 / 0.2081 / 0.0260` | Passed pooled `Trust`, still failed **6/12 regimes** (`Intact` on R03/R05/R06/R09/R10/R12; `Trust` on R09/R12) + pooled `Intact` |

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward.txt = 1.0`, `48/48` passed, `0` Harbor exceptions, verifier elapsed **`33.126s`** (total job `49s`, `verifier.timeout_sec = 600.0s` = `18.1×` verify time), peak RSS **`1348.88 MiB`** (`<= 3072 MiB`).
- **`nop`**: `reward.txt = 0.0`, `0/1` passed, `0` Harbor exceptions, total job `18s`.

### Oracle Pooled & Worst-Regime Headroom

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst Regime | Regime Limit | Worst-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `Gap` | `0.1705` | `0.2240` | **23.9%** | `0.1994` (`R11`) | `0.2650` | **24.8%** |
| `Fault` | `0.1883` | `0.2300` | **18.1%** | `0.2168` (`R11`) | `0.2650` | **18.2%** |
| `Intact` | `0.8123` | `1.1950` | **32.0%** | `1.0621` (`R05`) | `1.4800` | **28.2%** |
| `Clock (ms)` | `0.2719` | `0.4550` | **40.2%** | `0.3977` (`R02`) | `0.6250` | **36.4%** |
| `Shape` | `0.2365` | `0.2860` | **17.3%** | `0.2976` (`R11`) | `0.3570` | **16.6%** |
| `Trust` | `0.01669` | `0.02950` | **43.4%** | `0.02600` (`R09`) | `0.04200` | **38.1%** |

### Per-Regime Oracle Breakdown

| Regime | `Gap` | `Fault` | `Intact` | `Clock (ms)` | `Shape` | `Trust` |
|---|---:|---:|---:|---:|---:|---:|
| `R01` | 0.1658 | 0.1816 | 0.7320 | 0.3738 | 0.2671 | 0.01454 |
| `R02` | 0.1746 | 0.1905 | 0.7372 | 0.3977 | 0.2734 | 0.01568 |
| `R03` | 0.1673 | 0.1893 | 0.8860 | 0.1585 | 0.2088 | 0.01829 |
| `R04` | 0.1496 | 0.1771 | 0.6939 | 0.3319 | 0.2554 | 0.01258 |
| `R05` | 0.1675 | 0.1951 | 1.0621 | 0.1727 | 0.2105 | 0.01429 |
| `R06` | 0.1485 | 0.1583 | 0.7885 | 0.2248 | 0.1667 | 0.02029 |
| `R07` | 0.1770 | 0.1879 | 0.8041 | 0.3306 | 0.2688 | 0.01420 |
| `R08` | 0.1841 | 0.2138 | 0.8459 | 0.3654 | 0.2826 | 0.01233 |
| `R09` | 0.1719 | 0.1774 | 0.7300 | 0.1881 | 0.1863 | 0.02600 |
| `R10` | 0.1615 | 0.1781 | 1.0244 | 0.1325 | 0.2021 | 0.01223 |
| `R11` | 0.1994 | 0.2168 | 0.6031 | 0.3676 | 0.2976 | 0.01528 |
| `R12` | 0.1788 | 0.1940 | 0.8401 | 0.2195 | 0.2190 | 0.02457 |

Every continuous SLA clears the `>= 15%` fair oracle headroom bar (binding axes `Shape` 17.3%, `Fault` 18.1%, `Gap` 23.9% sit cleanly in the 15%–24% sweet spot), while all 5 wrong controls—including two strong IRLS/EM-PCA + parabolic-xcorr + Wiener baselines—fail decisively (`0.0`). Manual verification Docker images were removed and zero orphaned containers remain.
