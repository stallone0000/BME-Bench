# Role B Independent Verification Report — `bme-161-iclr-se-diff-simulator-and-experie`

## 1. Blind Pre-Check & Authenticity Audit

All public agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were inspected strictly prior to authoring `tests/` and without ever inspecting `solution/`.

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified across `instruction.md`, `task.toml`, `environment/**`, and all newly written files in `tests/`. Zero publication titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in any task artifact.
- **Manifest & Immutable Digests**: All 13 SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte. `environment/Dockerfile` uses the authorized `bmebench-base-neuro-signal:arm64` base image and retains the default root user required by Harbor.
- **Real-BME-Systems Authenticity**: Verified genuine upstream biomedical signal processing / differentiable ECG simulator architecture:
  - `vae/vae_model.py` (`MiniDecoderMSE` + `VAE_ResidualBlock`) latent diffusion beat decoder;
  - `utils/frontal.py` (`interlead_constraint_loss`) Einthoven/Goldberger 6-lead frontal-plane physics coupling;
  - `utils/plant.py` 12-lead dynamical ECG source drive (`M` 8-to-12 projection + 1 s decay ODE integration at 500 Hz);
  - `utils/simulator_trainer.py` DDPM clean-latent decoding path requiring repair of state-dependent dynamical, frontal, and multi-pair log-spectral supervision;
  - `utils/calibration.py` coupled nonlinear inverse problem under missing leads (`NaN`), unobserved orthogonal trigger phase jitter, per-trace offset + linear drift, stationary AR(1) colored noise, and abrupt step + white-noise burst artifacts.
- **Contract Clarity**: `environment/CONTRACT.md` is mathematically self-consistent, unambiguous, and specifies exact interfaces, physical limits, training-loss tolerances (`2e-8 + 2e-7 * |ref|`), and binary evaluation SLAs.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Implemented cleanly from scratch strictly from `CONTRACT.md` under `tasks/bme-161-iclr-se-diff-simulator-and-experie/tests/`:

- `tests/test.sh`: Entrypoint (`chmod +x`), creates `/logs/verifier`, configures `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, manages isolated temp cleanup via `trap cleanup EXIT`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written cleanly.
- `tests/workloads.py`: Deterministic generator for **12 distinct clinical/physical paced-ECG regimes × 24 subjects = 288 hidden subjects**, enforcing every `CONTRACT.md` invariant via runtime assertions (`u` centered with 5 neg / 5 pos, instantaneous HR in `[45, 105]` bpm, `phase[:, 100] == 0`, `|jitter| <= 0.16` orthogonal to `[1, u]`, nominal center/width/shift bounds, `>= 3` traces per sign per lead, exact AR(1) covariance, at most one persistent step + optional onset white-noise burst per trace).
- `tests/run_verifier.py`: Runs 42 structured hidden cases across **14 test families** (288 subjects evaluated in 2 isolated 1-thread `spawn` worker processes):
  1. **`workspace_integrity` (4 cases)**:
     - SHA-256 verification of all 6 immutable upstream files (`engine.py`, `utils/plant.py`, `utils/frontal.py`, `utils/__init__.py`, `vae/__init__.py`, `vae/vae_model.py`);
     - Anti-bypass PyTorch forward-hook verification proving `get_simulator_loss` genuinely invokes `MiniDecoderMSE` on the exact DDPM `x0_pred` tensor;
     - Determinism & zero cross-subject persistent state verification (evaluating subjects in reversed order produces identical outputs within `1e-12`);
     - Read-only input invariance verification across all 288 calibration and probe calls.
  2. **12 Hidden Clinical/Physical Regimes (`regime_01`..`regime_12`, 36 cases = 3 per regime × 12 regimes, covering 288 subjects)**:
     - `R01 nominal_paced_reference`: Standard sinus pacing (58–88 bpm), moderate AR(1) (`rho 0.955–0.970`), moderate jitter and artifacts.
     - `R02 high_rho_baseline_drift`: Strongly correlated colored noise (`rho 0.980–0.988`) with steep linear baseline drift.
     - `R03 low_rho_broadband`: Lower lag-1 correlation (`rho 0.905–0.935`) broadband noise preventing hardcoded first-differencing or fixed-`rho` assumptions.
     - `R04 large_trigger_jitter`: Large per-beat trigger phase jitter up to `0.152 rad` orthogonal to `[1, u]`.
     - `R05 abrupt_steps_and_bursts`: Frequent persistent electrode step discontinuities (36% traces, `0.20–0.68 mV`) paired with high-variance onset white-noise bursts (70% of steps, `4–13` samples).
     - `R06 limb_lead_heavy_dropout`: Heavy limb-lead missingness (retaining minimum 3+3 traces) with heteroscedastic limb noise, forcing joint Einthoven/Goldberger pooling through `M`.
     - `R07 precordial_heteroscedastic`: Strong 3× row/lead heteroscedasticity plus precordial dropout.
     - `R08 wide_nonstationary_hr`: Wide heart-rate swings (`48–102 bpm`) with intra-beat acceleration/deceleration (`±12 bpm`).
     - `R09 strong_challenge_remodeling`: Large challenge-dependent conduction shifts (`|d|` up to `0.44 * nom_w`) and repolarization remodeling including T-wave polarity inversion with `u`.
     - `R10 sharp_ventricular_slew`: Narrow QRS widths (`0.68×` nominal) stressing slew rate and guidance gradient fidelity.
     - `R11 weak_atrial_prominent_t`: Weak atrial P-waves (`0.50×`) paired with prominent broad T-waves (`1.18×`) stressing atrial (`0..64`) and late (`150..299`) windows.
     - `R12 compound_biased_prior`: Simultaneous large nominal center/width bias (`0.36 * nom_w`, `±17%` width), high `rho`, large jitter, frequent step+burst artifacts, heteroscedasticity, and heavy lead dropout.
     - Per regime, verifies: (a) 24/24 physical admissibility (`dtype`, shapes, finite, bounds on `w`, `|c|+|d|`, `|A|+|B|`, center gap `>= 0.04`, query voltage `<= 5 mV`), (b) 24/24 exact training-loss scalar and full `noise_estim` gradient agreement (`L1`, `L2`, `L3`) within `2e-8 + 2e-7 * |ref|`, and (c) 6-metric regime arithmetic-mean SLAs.
  3. **`pooled_sla_and_resources` (2 cases)**:
     - Pooled 12-regime arithmetic-mean SLAs on all 6 axes;
     - Combined peak RSS across parent + worker processes strictly `<= 3072 MiB` (3 GiB).

---

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)

All wrong controls were kept privately in `authoring/bme-161-iclr-se-diff-simulator-and-experie/b-controls/` and executed inside `docker run --rm --cpus=2 --memory=4g` against the frozen `/tests/test.sh`.

| Control | Description | Pass / Total | Failed Regimes | Voltage (µV) `<=7.2` | Slew (mV/s) `<=0.247` | Atrial (µV) `<=6.6` | Late (µV) `<=7.35` | Spectral `<=0.0545` | Guidance (%) `<=1.8` | Time (s) | Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | 17 / 42 | 12 / 12 | N/A (train fail) | N/A | N/A | N/A | N/A | N/A | 9.39 | **0.0** |
| `ctrl2_standalone_bypass` | Compilable bypass skipping `MiniDecoderMSE` | 16 / 42 | 12 / 12 | N/A (hook + train fail) | N/A | N/A | N/A | N/A | N/A | 4.34 | **0.0** |
| `ctrl3_decoupled_naive` | Exact trainer + decoupled per-lead OLS at nominal `(c, w)` | 29 / 42 | 12 / 12 | 39.412 | 3.4206 | 21.317 | 24.243 | 0.3705 | 33.687 | 10.77 | **0.0** |
| `ctrl4a_strong_competent_ols_huber` | Exact trainer + joint `(c,d,w,jitter)` + Einthoven `M` + `1/sigma` + drift + Huber `soft_l1` (no AR(1)/steps) | 29 / 42 | 12 / 12 | 16.371 | 0.5734 | 15.529 | 15.569 | 0.1131 | 4.612 | 104.55 | **0.0** |
| `ctrl4b_strong_competent_ar1_huber` | Exact trainer + full AR(1) prewhitening + Einthoven `M` + `1/sigma` + drift + jitter + Huber `soft_l1` (no explicit step modeling) | 30 / 42 | 11 / 12 | 10.541 | 0.3227 | 8.934 | 11.712 | 0.0695 | 2.240 | 181.96 | **0.0** |

Both strong competent baselines (`ctrl4a` and `ctrl4b`) pass all integrity, physical admissibility, and exact differentiable training-loss checks, yet fail **all 6 pooled SLA axes** and **11–12 of 12 hidden regimes**, confirming strong task discrimination.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed natively via `harbor run -e docker` with zero exceptions:

- **`oracle`**: `reward = 1.0`, `42 / 42` passed, `0` Harbor exceptions, verifier runtime **`24.295 s`** (total Harbor job `40 s`; `verifier.timeout_sec = 600.0 s` is **`24.7×`** oracle verify time), combined peak RSS **`1833.89 MiB`** (`< 3072 MiB`).
- **`nop`**: `reward = 0.0`, `17 / 42` passed (`25` failed), `0` Harbor exceptions, verifier runtime **`4.643 s`** (total Harbor job `19 s`), combined peak RSS **`1743.44 MiB`**.

### Oracle vs Strong Competent Baselines vs Contract Limits (Pooled & Worst-Regime Headroom)

| Metric | Oracle (Pooled) | `ctrl4b` AR1-Huber | `ctrl4a` OLS-Huber | Pooled Limit | Pooled Oracle Headroom | Oracle Worst Regime | Regime Limit | Min Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Voltage (µV) | **5.3634** | 10.5414 | 16.3710 | 7.2000 | **25.51%** | 6.0464 (`compound_biased_prior`) | 8.7000 | **30.50%** |
| Slew (mV/s) | **0.1853** | 0.3227 | 0.5734 | 0.2470 | **24.96%** | 0.2019 (`limb_lead_heavy_dropout`) | 0.2940 | **31.32%** |
| Atrial (µV) | **5.0392** | 8.9335 | 15.5292 | 6.6000 | **23.65%** | 5.5088 (`compound_biased_prior`) | 8.0000 | **31.14%** |
| Late (µV) | **5.6526** | 11.7119 | 15.5692 | 7.3500 | **23.09%** | 6.4574 (`compound_biased_prior`) | 9.1800 | **29.66%** |
| Spectral | **0.0390** | 0.0695 | 0.1131 | 0.0545 | **28.40%** | 0.0452 (`limb_lead_heavy_dropout`) | 0.0648 | **30.28%** |
| Guidance (%) | **1.4034** | 2.2401 | 4.6119 | 1.8000 | **22.03%** | 1.6508 (`limb_lead_heavy_dropout`) | 2.0600 | **19.87%** |

### Per-Regime Oracle Breakdown (12 Regimes × 24 Subjects)

| Regime | Voltage (µV) | Slew (mV/s) | Atrial (µV) | Late (µV) | Spectral | Guidance (%) |
|---|---:|---:|---:|---:|---:|---:|
| `nominal_paced_reference` | 5.30 | 0.1921 | 5.26 | 5.43 | 0.0418 | 1.498 |
| `high_rho_baseline_drift` | 4.74 | 0.1617 | 4.71 | 4.99 | 0.0337 | 1.169 |
| `low_rho_broadband` | 4.42 | 0.1914 | 4.83 | 3.98 | 0.0374 | 1.559 |
| `large_trigger_jitter` | 5.17 | 0.1917 | 5.19 | 5.41 | 0.0417 | 1.527 |
| `abrupt_steps_and_bursts` | 5.53 | 0.1776 | 5.13 | 5.86 | 0.0382 | 1.346 |
| `limb_lead_heavy_dropout` | 5.79 | 0.2019 | 5.15 | 6.15 | 0.0452 | 1.651 |
| `precordial_heteroscedastic` | 5.33 | 0.1827 | 4.93 | 5.62 | 0.0366 | 1.289 |
| `wide_nonstationary_hr` | 5.47 | 0.1763 | 4.73 | 5.79 | 0.0417 | 1.333 |
| `strong_challenge_remodeling` | 5.42 | 0.1824 | 5.01 | 5.75 | 0.0370 | 1.392 |
| `sharp_ventricular_slew` | 5.37 | 0.1964 | 5.10 | 5.99 | 0.0376 | 1.401 |
| `weak_atrial_prominent_t` | 5.77 | 0.1869 | 4.93 | 6.39 | 0.0372 | 1.397 |
| `compound_biased_prior` | 6.05 | 0.1831 | 5.51 | 6.46 | 0.0402 | 1.279 |

---

## 5. Docker Hygiene & Conclusion

- Temporary verification image `bmebench-b-bme-161-iclr-se-diff-simulator-and-experie:verify` was removed cleanly (`docker rmi -f`).
- Every continuous pooled and per-regime SLA provides `19.9%–31.3%` fair oracle headroom while rejecting all 5 independent wrong controls (`reward = 0.0`).
- Status: **`ready_for_c`**.
