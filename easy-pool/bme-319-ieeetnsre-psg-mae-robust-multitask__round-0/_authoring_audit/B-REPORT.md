# Role B Independent Verification Report — `bme-319-ieeetnsre-psg-mae-robust-multitask`

## 1. Blind Pre-Check & Real-BME-Systems Audit

Before inspecting `solution/` or any non-public authoring artifacts, only the agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited:

- **Day-1 Anonymity & Zero Provenance Leaks**: Passed. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, shared path, or mirror leaks found across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. All 10 public file SHA-256 checksums match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container & Base Image Compliance**: Passed. `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, pins CPU thread env vars to 2, and leaves `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`.
- **Real-BME-Systems Authenticity**: Passed. The task operates directly inside the real upstream PyTorch PSG-MAE architecture (`model/PSG_Encoder.py`, `model/PSG_Decoder.py`, `model/losses.py`, `model/masks.py`) on a physically grounded two-bank switched 5-channel polysomnogram (C4 EEG, C3 EEG, left EOG, chin EMG, nasal airflow) interference-cancellation inverse problem with non-causal bank-common 12-tap FIR (`-3..+8`), per-channel signed couplings, post-FIR bank-common positive time-varying sensitivity `g_a(t)`, and strict clinical/structural metrics (`Neural`, `Chin`, `Flow`, `Shape`, `Contrast`, and zero airflow-attenuation reversals).
- **Contract Consistency**: Passed. No ambiguity, contradiction, or undocumented tie-break found in `environment/CONTRACT.md`.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Implemented cleanly from `CONTRACT.md` alone (zero `tests/Dockerfile`, offline CPU-only, `trap cleanup EXIT`, crash/timeout guarded):

- `tests/hidden_generator.py`: Deterministic NumPy/PyTorch generator producing 12 distinct adversarial clinical/physical regimes (`B = 144` independent 30 s epochs per regime; `1,728` scored epochs, `7,308` scored airflow attenuation/recovery pairs).
- `tests/run_verifier.py`: Evaluates `/workspace/model/PSG_Encoder.py` freshly inside the main container across **8 structured families / 17 mandatory hidden cases**:
  - **`F0_integrity_contract_resources` (4 cases)**:
    1. `integrity_frozen_files`: Byte-for-byte SHA-256 verification of `model/__init__.py`, `model/masks.py`, `model/losses.py`, `model/PSG_Decoder.py`, and the 2,487-byte `model/PSG_Encoder.py` prefix through `def encode(self, patches, mask, witness):`.
    2. `integrity_no_monkey_patch`: Bytecode/reference verification that `PSG_Encoder.forward`, `PSG_Decoder.forward`, `synthesis`, `loss_recon_val`, `sim_loss`, `loss_cont`, and PyTorch functional operators remain unaltered, that `self.encode` is invoked once per regime batch, and that `encode` returns contiguous CPU `float32` `(20B, 5, 240)` finite tensors.
    3. `contract_determinism_independence_edge`: Separate fresh `PSG_Encoder().eval()` probe testing exact repeatability (`max_abs_diff <= 1e-5`), epoch-order permutation independence (`max_abs_diff <= 1e-5`, zero inter-epoch state carry-over), valid measured-zero patches, and zero-pickup numerical stability.
    4. `resource_memory_budget`: Confirms peak working memory (`VmHWM`) `<= 3072 MiB` (3 GiB).
  - **`F1_multistate_baseline` (2 regimes)**:
    - `R01_multistate_smooth_drift`: Full Wake/N1/N2/N3/REM/Arousal mix, smooth low-rate sensitivity drift (`<0.35 Hz`), multi-lobe FIR (`-3..+8`), broadband+colored witness, pickup `0.60–1.65`, noise `0.042–0.058`.
    - `R02_high_pickup_asymmetric_banks`: Strong pickup (`1.25–2.65`), opposite-polarity asymmetric banks, medium drift (`<0.55 Hz`), noise `0.045–0.062`.
  - **`F2_nonstationary_contact` (2 regimes)**:
    - `R03_rapid_contact_steps`: 1–2 rapid contact step changes (`tau = 0.10–0.28 s`, `1.38x–1.79x` jumps) inside and near patch boundaries, pickup `0.75–2.05`.
    - `R04_fast_drift_08hz_surge`: Fast smooth modulation (`0.12–0.74 Hz`) + localized contact surge/dip + pulsatile colored witness + asymmetric banks.
  - **`F3_inband_spectral_overlap` (2 regimes)**:
    - `R05_colored_inband_neural_overlap`: Witness with heavy delta (`0.4–4 Hz`) and alpha/spindle (`7.5–16 Hz`) in-band coloration + smooth/step gain on N2/N3-heavy epochs.
    - `R06_inband_chin_and_tones`: Witness with heavy 16–38 Hz coloration + 2–3 narrowband tones (1.5–36 Hz) overlapping phasic chin bursts and EEG alpha/beta.
  - **`F4_noncausal_multilobe_fir` (2 regimes)**:
    - `R07_negative_lag_multilobe_fir`: Non-causal FIR paths peaking on negative lags (`-3, -2, -1`) with delayed echoes (`+4..+8`) and alternating signs.
    - `R08_ringing_fir_pulsatile_transients`: Full 12-tap oscillatory ringing FIR spanning `[-3..+8]` with pulsatile motion and sharp damped transients crossing patch edges.
  - **`F5_clinical_apnea_bursts` (2 regimes)**:
    - `R09_apnea_hypopnea_lowfreq_pickup`: 85% apnea/hypopnea prevalence (`true RMS <= 0.25` vs recovery `>= 0.90`; 1,589 ordered airflow pairs) under heavy low-frequency (`0.14–1.8 Hz`) witness overlap and contact drift/steps.
    - `R10_arousal_bursts_boundary_crossing`: 90% boundary-crossing spindles, K-complexes, arousal bursts, REM eye movements, and phasic chin bursts under rapid contact steps and pulsatile transients.
  - **`F6_noise_switching_stress` (2 regimes)**:
    - `R11_high_sensor_noise_ceiling`: Elevated white sensor noise near the contract upper bound (`0.072–0.098`) with pickup and contact drift/steps.
    - `R12_skewed_switching_correlated_witness`: Skewed bank switching forcing minimal 2-patch support on one bank, partially correlated bank witnesses (`rho = 0.60`), negative-lag FIR, in-band chin/tones, and fast 0.74 Hz surge drift.
  - **`F7_pooled_sla_and_airflow_safeguard` (1 aggregate case)**:
    - Float64 arithmetic mean across all 12 regimes checked against all 5 pooled limits plus zero total airflow reversals (`0 / 7,308`).
- `tests/test.sh`: Executable bash entry point writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff `17/17` pass, else `0.0`).

*Calibration note*: On initial blind evaluation of `oracle`, `oracle` passed all 4 `F0` checks and 11/12 regimes (`0` reversals), missing pooled Neural/Chin/Contrast by 1.8%–7.0%. Spectral diagnostics revealed that our initial 4th-order Butterworth generator leaked 1.5% of clean EEG power above 30 Hz (`13x` sensor noise) and 1.1% of clean Chin burst sidebands below 14 Hz (`16x` sensor noise), contradicting `CONTRACT.md` physiological band containment. Tightening clean EEG (`<= 30 Hz`), frontal-cortical EOG (`<= 16 Hz`), and Chin (`16–38 Hz`) roll-offs and spanning the full `[0.60, 2.65]` pickup range brought all 5 pooled and max-regime continuous SLAs cleanly into the fair `>= 15%` headroom regime without weakening wrong-control rejection.

---

## 3. Discrimination Matrix — 7 Independent Wrong Controls (`B = 144`, Full Verifier)

All wrong controls live privately under `authoring/.../b-controls/` and were executed end-to-end through `/tests/test.sh` inside Docker (`--cpus=2`, thread-capped):

| Control | Description / Missing Mechanism | Reward | Pass / Total | Neural (<=0.00569) | Chin (<=0.00512) | Flow (<=0.00440) | Shape (<=0.0287) | Contrast (<=0.0306) | Elapsed | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter encoder (`patches @ synthesis()`) | **0.0** | 4 / 17 | 2.25257 | 2.28218 | 2.25001 | 4.14781 | 1.89539 | 27.6 s | 772 MiB |
| `ctrl2_standalone_bypass` | Prefix-preserving `PSG_Encoder.forward` monkey-patch bypass | **0.0** | 3 / 17 | N/A (blocked) | N/A | N/A | N/A | N/A | 22.3 s | 644 MiB |
| `ctrl3_decoupled_static` | Per-channel static 12-tap FIR OLS (no bank coupling, no `g_a(t)`) | **0.0** | 4 / 17 | 0.20889 | 0.20786 | 0.20962 | 0.88660 | 0.49877 | 43.2 s | 860 MiB |
| `ctrl4a_strong_joint_unwhitened` | **Strong baseline A**: Full bank-common 12-tap FIR + rank-1 SVD + Huber-TV edge-preserving `g_a(t)` + 5 ALS iters + DCT Wiener (missing spectral prewhitening) | **0.0** | 4 / 17 | 0.02875 | 0.02300 | 0.03561 | 0.15081 | 0.16234 | 195.1 s | 871 MiB |
| `ctrl4b_strong_static_joint_whitened` | **Strong baseline B**: Exact DCT-GLS spectral prewhitening + bank-common rank-1 FIR + DCT Wiener (missing time-varying `g_a(t)`) | **0.0** | 4 / 17 | 0.19386 | 0.19597 | 0.18645 | 0.80808 | 0.49026 | 94.7 s | 853 MiB |
| `ctrl4c_strong_patch_adapt_wiener` | **Strong baseline C**: Per-channel DCT-whitened FIR + patch-wise local gain adaptation + DCT Wiener (missing bank-common coupling & sub-patch tracking) | **0.0** | 4 / 17 | 0.13695 | 0.15820 | 0.11961 | 0.62521 | 0.37343 | 85.1 s | 861 MiB |
| `ctrl4d_strong_per_channel_whitened_smooth` | **Strong baseline D**: Exact physiological spectral weights + 12-tap FIR + cubic-spline smooth `g_{a,c}(t)` independently per channel (missing cross-channel bank-common sharing) | **0.0** | 4 / 17 | 0.01504 | 0.08557 | 0.00267 | 0.13067 | 0.12068 | 202.4 s | 810 MiB |

**All 7 wrong controls fail `reward = 0.0`**, proving that intact encoder integration, non-causal 12-tap FIR estimation, physiological spectral prewhitening, time-varying sensitivity tracking, and cross-channel bank-common coupling are each strictly necessary.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`)

Executed via native `harbor run -e docker` (0 Harbor exceptions on both runs):

- **Harbor `oracle`**: `reward.txt = 1.0`, `17 / 17` pass, `0` exceptions, `0 / 7,308` airflow reversals, verifier runtime **`51.405 s`** (`verifier.timeout_sec = 600.0 s` = **11.7x** oracle verify time), peak RSS **`815.29 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `4 / 17` pass (`13` fail), `0` exceptions, `1,299 / 7,308` airflow reversals, verifier runtime `21.454 s`, peak RSS `765.24 MiB`.

### Oracle Quantitative Metrics & Headroom Table

| Metric | Pooled Oracle | Pooled Limit | Pooled Headroom | Worst Single-Regime Oracle | Single-Regime Limit | Max-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **Neural MSE** | 0.00381 | 0.00569 | **33.10%** | 0.00676 (`R11`) | 0.01012 | **33.21%** |
| **Chin MSE** | 0.00383 | 0.00512 | **25.12%** | 0.00651 (`R11`) | 0.00915 | **28.80%** |
| **Flow MSE** | 0.00290 | 0.00440 | **34.16%** | 0.00574 (`R11`) | 0.00813 | **29.38%** |
| **Shape (`sim_loss`)** | 0.02023 | 0.02870 | **29.53%** | 0.03561 (`R11`) | 0.05000 | **28.78%** |
| **Contrast (`loss_cont`)** | 0.02463 | 0.03060 | **19.51%** | 0.03315 (`R11`) | 0.04240 | **21.81%** |
| **Airflow Reversals** | 0 / 7,308 | 0 | exact | 0 / 1,589 (`R09`) | 0 | exact |

### Per-Regime Oracle Breakdown (`B = 144` each)

| Regime | Status | Neural | Chin | Flow | Shape | Contrast | Reversals / Pairs | Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `R01_multistate_smooth_drift` | pass | 0.00309 | 0.00295 | 0.00227 | 0.0156 | 0.0226 | 0 / 424 | 7.16 s |
| `R02_high_pickup_asymmetric_banks` | pass | 0.00369 | 0.00336 | 0.00265 | 0.0188 | 0.0253 | 0 / 387 | 5.51 s |
| `R03_rapid_contact_steps` | pass | 0.00347 | 0.00333 | 0.00258 | 0.0181 | 0.0227 | 0 / 647 | 4.54 s |
| `R04_fast_drift_08hz_surge` | pass | 0.00381 | 0.00336 | 0.00284 | 0.0190 | 0.0254 | 0 / 372 | 4.87 s |
| `R05_colored_inband_neural_overlap` | pass | 0.00389 | 0.00327 | 0.00257 | 0.0191 | 0.0235 | 0 / 298 | 4.88 s |
| `R06_inband_chin_and_tones` | pass | 0.00324 | 0.00419 | 0.00244 | 0.0195 | 0.0207 | 0 / 480 | 2.88 s |
| `R07_negative_lag_multilobe_fir` | pass | 0.00345 | 0.00335 | 0.00264 | 0.0185 | 0.0229 | 0 / 326 | 3.44 s |
| `R08_ringing_fir_pulsatile_transients` | pass | 0.00313 | 0.00433 | 0.00253 | 0.0186 | 0.0199 | 0 / 467 | 4.28 s |
| `R09_apnea_hypopnea_lowfreq_pickup` | pass | 0.00373 | 0.00314 | 0.00284 | 0.0197 | 0.0300 | 0 / 1,589 | 2.95 s |
| `R10_arousal_bursts_boundary_crossing` | pass | 0.00374 | 0.00368 | 0.00276 | 0.0191 | 0.0253 | 0 / 1,023 | 3.37 s |
| `R11_high_sensor_noise_ceiling` | pass | 0.00676 | 0.00651 | 0.00574 | 0.0356 | 0.0332 | 0 / 591 | 2.63 s |
| `R12_skewed_switching_correlated_witness` | pass | 0.00368 | 0.00452 | 0.00291 | 0.0212 | 0.0240 | 0 / 704 | 4.31 s |

---

## 5. Verdict

**`ready_for_c`**: The task is authentic, leak-free, rigorously discriminative (7/7 wrong controls fail `0.0`, including 4 distinct strong competent baselines), and passes native Harbor 0.28.0 double baseline (`oracle = 1.0` with `19.5%–34.2%` headroom across all continuous SLAs and `11.7x` timeout headroom; `nop = 0.0`; `0` Harbor exceptions).
