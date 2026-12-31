# Role B Blind Independent Grader & Verification Report

Task ID: `bme-301-ieeejbhi-eegdm-label-efficient-eeg`  
Theme / Stack: `T01_BSP` / `neuro-signal` (CPU, `bmebench-base-neuro-signal:arm64`)  
Decision: **`ready_for_c`**

---

## 1. Blind Pre-Check & Authenticity Audit

1. **Day-1 Anonymity & Provenance Leak Audit**:
   - Audited `instruction.md`, `task.toml`, all files in `environment/**`, and all newly created `tests/**` files.
   - Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found.
   - All SHA-256 digests in `PUBLIC-HANDOFF.md` verified byte-for-byte intact.
2. **Container & Runtime Compliance**:
   - `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread env vars (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`), and runs completely offline (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`).
3. **Real-BME-Systems Authenticity**:
   - Genuine biomedical inverse-problem extension on top of the real upstream S4D-Wavenet EEG diffusion representation extractor (`Wavenet`, `SSMKernelDiag`, `FFTConv`, `LatentActivityExtractor`, `LatentActivityReducer`, `div_100_staged_mu_law`) and pretrained 6,849-parameter checkpoint (`weights.json`).
   - `CONTRACT.md` defines unambiguous array shapes, physical coordinates, pooling/difference/moving-average operators, weak-epoch mask, output voltage/slew caps (`±130 µV`, `±65 µV/sample`), and exact pass ceilings across 12 hidden acquisition regimes.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Harbor 0.28.0 main-container verifier (no separate `tests/Dockerfile`):
- `tests/test.sh`: Creates `/logs/verifier`, configures 2-thread limits, manages temporary cleanup via `trap cleanup EXIT`, executes `/tests/run_verifier.py` under a `585s` safety timeout, and guarantees well-formed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`) even on crash or timeout.
- `tests/phantom_suite.py`: Independently designed deterministic biomedical EEG phantom generator (independent seeds `20260301 + ...`, asymmetric causal-onset spike-and-slow-wave morphology with pre-dip and within-subject dilation/rebound/delay jitter, distance-based spatially correlated `1/f^alpha` background + local noise, hemisphere-specific slowly waxing alpha/mu rhythms, frontal blinks, 3-mode recurring subject-specific pulse/ECG scalp topographies orthogonalized from `[maps, eye]`, broadband `28–92 Hz` EMG bursts, single-lead exponential-recovery electrode jumps, zero-centered per-hemisphere lead gain drift, clean partial-segment contact loss, and `±240 µV` sensor rail clipping).
- `tests/run_verifier.py`: Runs **28 mandatory hidden test cases** across **16 families**:
  - **`integrity_and_anti_bypass` (6 cases)**: Frozen SHA-256 verification of `encoder.py`, `weights.json`, `model/__init__.py`, `model/diffusion_model.py`, `model/kernel.py`, `model/util.py`; intact prefix check of `model/classifier.py` up to `    # Downstream extension`; unauthorized file check; single-import & `LatentActivityReducer` verification; token sensitivity anti-bypass probe (signal vs zero-input tokens with identical `maps`/`prototype`); post-run frozen-encoder parameter/buffer immutability & no-persistent-writes check.
  - **`interface_and_invariants` (3 cases)**: `B=1` interface & bounds probe with read-only input immutability check; `B=16` determinism & cross-subject independence check (`max_abs_diff <= 1e-4 µV` between isolated and interleaved calls); all-inactive subject safety check.
  - **12 Independent Hidden Acquisition Regimes (`R01`–`R12`, 8 independent subjects × `B=16` epochs = 128 epochs each, 1,536 epochs total)**:
    1. `R01_nominal_clinical` — nominal colored background, mild waxing alpha, light transients, mixed active/weak/inactive epochs.
    2. `R02_colored_bg_rhythms` — elevated spatially correlated `1/f` colored background and strong waxing posterior alpha rhythms.
    3. `R03_ocular_contamination` — frequent high-amplitude frontal ocular blinks (both polarities, up to `160 µV`) overlapping targets.
    4. `R04_recurring_pulse` — prominent quasi-periodic cardiac/BCG pulse pickup (`36–66 µV`) with consistent subject-specific scalp topography.
    5. `R05_muscle_bursts` — dense broadband high-frequency EMG muscle bursts (`28–92 Hz`) coinciding with focal spikes and inactive periods.
    6. `R06_electrode_jumps` — frequent single-lead electrode pop/step discontinuities (`75–175 µV`) with exponential recovery.
    7. `R07_lead_drift` — significant per-lead sensitivity drift (`std=0.10`) and spatial topography perturbation relative to calibration `maps`.
    8. `R08_contact_loss` — frequent partial-epoch contact loss suppressing 2–3 lead segments cleanly to `0–2%`.
    9. `R09_bilateral_overlap` — high rate (`0.72`) of concurrent / near-synchronous bilateral discharges with elevated inter-hemispheric volume conduction (`0.24–0.40`).
    10. `R10_morphology_shift` — wide within-subject spike width, asymmetry, rebound strength, and rebound delay variability (`morph_jitter=0.35`, `width_scale=1.14`).
    11. `R11_low_snr_faint` — reduced global discharge gain (`0.82x`) with higher share of faint/weak epochs (`<= 52 µV`) and inactive epochs.
    12. `R12_compound_adversarial` — combined multi-artifact stress (background + waxing alpha + ocular + recurring pulse + EMG + jumps + lead drift + partial contact loss + bilateral overlap + morphology shift).
  - **`aggregate_means` (5 cases)**: Unweighted arithmetic mean across all 12 regimes for each of the 5 `CONTRACT.md` metrics.
  - **`resource_and_bounds` (1 case)**: Total wall-clock time `<= 600 s`, peak RSS `<= 3 GiB`, plus global `max(|P|) <= 130 µV` and `max(|D(P)|) <= 65 µV`.

---

## 3. Discrimination Matrix: 5 Independent Wrong Controls vs Oracle

All controls live privately under `authoring/bme-301-ieeejbhi-eegdm-label-efficient-eeg/b-controls/` (never inside `tasks/`) and were executed in isolated `--rm --cpus=2` Docker runs against `/tests/test.sh`:

| Control | Description | Cases Passed | Failed Regimes | Lost (`<=0.304`) | Extraneous (`<=0.196`) | Slope (`<=0.393`) | Slow (`<=0.383`) | Weak (`<=0.516`) | Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | 4 / 6 | — | — | — | — | — | — | **0.0** |
| `ctrl2_bypass` | Compilable bypass ignoring `tokens` (returns static prototype) | 11 / 28 | 12 / 12 | 0.9978 | 0.1261 | 1.0085 | 1.0093 | 1.0279 | **0.0** |
| `ctrl3_naive` | Static layer-0 mean linear inverse + `pinv(maps)` + linear interp + thresholding | 11 / 28 | 12 / 12 | 0.5595 | 0.4351 | 0.7178 | 0.8139 | 1.0220 | **0.0** |
| `ctrl4_strong_baseline` | Multi-layer 200 Hz ridge+logit inverter + robust cross-epoch LCMV beamformer + prototype-matched Wiener gating | 12 / 28 | 11 / 12 | 0.3295 | 0.2125 | 0.5250 | 0.4434 | 0.5368 | **0.0** |
| `ctrl5_ultra_strong` | Quadratic multi-layer 50 Hz inverter + spectral alpha attenuation + contact-loss/jump quality weights + 4-step Huber IRLS with ocular component + AR(1) whitening + 4-phase 11-scale CubicSpline matched filter (omits cross-epoch pulse subspace & slow-wave residual fit) | 21 / 28 | 4 / 12 (`R04,R10,R11,R12`) | 0.2248 | **0.2439** | **0.4124** | 0.3267 | **0.5437** | **0.0** |
| **Harbor `oracle`** | Reference solution via native Harbor 0.28.0 | **28 / 28** | **0 / 12** | **0.2059** | **0.1425** | **0.3074** | **0.2490** | **0.3695** | **1.0** |

Every wrong control—including two strong multi-stage classical/ML baselines (`ctrl4` failing all 5 means and 11/12 regimes; `ctrl5` failing 3/5 means and 4 distinct regimes)—cleanly scores `0.0`.

---

## 4. Native Harbor 0.28.0 Double Baseline Results & Oracle Headroom

Executed via `harbor run -e docker -p tasks/bme-301-ieeejbhi-eegdm-label-efficient-eeg` with `-a oracle` and `-a nop`:

- **Harbor `oracle`**: `reward.txt = 1.0`, `28 / 28` cases passed, `0` exceptions, verifier elapsed **`70.235 s`** (`encode=42.902 s`, `infer=15.009 s`, total job `1m 33s`), `verifier.timeout_sec = 600.0 s` (**`8.54×`** oracle verify time, exceeding `>= 4×`), peak RSS **`793.28 MiB`** (`0.77 GiB <= 3 GiB`), `max(|P|) = 112.00 µV <= 130 µV`, `max(|D(P)|) = 37.79 µV <= 65 µV`.
- **Harbor `nop`**: `reward.txt = 0.0`, `4 / 6` cases passed (failed `interface_b1_probe` and `anti_bypass_token_sensitivity`), `0` exceptions, verifier elapsed **`0.568 s`** (total job `26s`).

### Oracle Mean & Worst-Regime Headroom Table

| Metric | Oracle Mean | Mean Ceiling | Mean Headroom | Oracle Max (Worst Regime) | Regime Cap | Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Lost deflection | 0.205924 | 0.304 | **32.26%** | 0.2905 (`R08_contact_loss`) | 0.360 | **19.30%** |
| Extraneous voltage | 0.142457 | 0.196 | **27.32%** | 0.1708 (`R11_low_snr_faint`) | 0.270 | **36.73%** |
| Slope | 0.307414 | 0.393 | **21.78%** | 0.3758 (`R08_contact_loss`) | 0.500 | **24.85%** |
| Slow component | 0.249002 | 0.383 | **34.99%** | 0.3155 (`R08_contact_loss`) | 0.448 | **29.58%** |
| Weak activity | 0.369545 | 0.516 | **28.38%** | 0.4012 (`R08_contact_loss`) | 0.675 | **40.57%** |

### Oracle Per-Regime Breakdown (12 Independent Hidden Regimes)

| Regime | Lost | Extraneous | Slope | Slow | Weak | Status |
|---|---:|---:|---:|---:|---:|---|
| `R01_nominal_clinical` | 0.1829 | 0.1406 | 0.2809 | 0.2291 | 0.3631 | PASS |
| `R02_colored_bg_rhythms` | 0.1990 | 0.1498 | 0.3036 | 0.2466 | 0.3692 | PASS |
| `R03_ocular_contamination` | 0.2067 | 0.1355 | 0.2990 | 0.2492 | 0.3621 | PASS |
| `R04_recurring_pulse` | 0.1914 | 0.1392 | 0.2938 | 0.2293 | 0.3892 | PASS |
| `R05_muscle_bursts` | 0.1895 | 0.1275 | 0.2922 | 0.2236 | 0.3459 | PASS |
| `R06_electrode_jumps` | 0.1928 | 0.1288 | 0.2824 | 0.2299 | 0.3493 | PASS |
| `R07_lead_drift` | 0.1906 | 0.1308 | 0.2918 | 0.2265 | 0.3734 | PASS |
| `R08_contact_loss` | 0.2905 | 0.1377 | 0.3758 | 0.3155 | 0.4012 | PASS |
| `R09_bilateral_overlap` | 0.2019 | 0.1387 | 0.3022 | 0.2426 | 0.3541 | PASS |
| `R10_morphology_shift` | 0.1914 | 0.1607 | 0.3044 | 0.2532 | 0.3963 | PASS |
| `R11_low_snr_faint` | 0.2030 | 0.1708 | 0.3402 | 0.2617 | 0.3568 | PASS |
| `R12_compound_adversarial` | 0.2315 | 0.1494 | 0.3227 | 0.2809 | 0.3738 | PASS |

All 5 mean metrics and all 60 per-regime metrics pass with `>= 19.3%` oracle headroom, while the binding mean axis (`Slope`, `21.78%` headroom) and binding per-regime axis (`Lost deflection` on `R08_contact_loss`, `19.30%` headroom) sit squarely in the `15%–24%` sweet spot.
