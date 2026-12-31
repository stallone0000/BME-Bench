# Role B Blind Independent Verifier Report — `bme-260-iclr-physllm-harnessing-large-lang`

## 1. Pre-Check & Authenticity Audit
- **Blind Independence**: Read only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) before designing, calibrating, implementing, and freezing the complete hidden verifier under `tasks/bme-260-iclr-physllm-harnessing-large-lang/tests/`. Verified all 8 SHA-256 checksums match `PUBLIC-HANDOFF.md`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, authors, venues, DOIs, arXiv/GitHub links, usernames, hostnames, mirror URLs, or internal paths across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Docker Base & Runtime**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64` with default root user and CPU thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**: Verified authentic two-stage contactless rPPG reconstruction and instantaneous heart rate tracking rooted in the upstream PyTorch/PyWavelets `PulseSeries` (`coif6` 3-level DWT + EWMA $\alpha=0.8$ + `dwt_ratio=0.20` subband blend) and `post_process.py` (`_detrend` Whittaker smoother + FFT readout) modules. `CONTRACT.md` is unambiguous and mathematically exact.

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
Harbor 0.28.0 main-container layout (no `tests/Dockerfile`; `/tests/test.sh` is executed in the `main` container after agent exit, with `trap cleanup EXIT`, offline execution, and clean `/logs/verifier/results.json` + `/logs/verifier/reward.txt` output):

| File | Responsibility |
|---|---|
| `tests/test.sh` | Entrypoint (`chmod +x`), enforces 2-thread caps, manages temporary workspace with `trap cleanup EXIT`, guarantees valid `results.json` and `reward.txt`. |
| `tests/generator.py` | Deterministic 12-condition $\times$ 40-record = 480-record synthetic contactless rPPG simulator (`BASE_SEED=739100`), plus 3 boundary/numerical-stability probes and 24 clean Stage-2 independence probes. |
| `tests/stage1_runner.py` | Isolated Stage-1 subprocess executing `PulseSeries.recover(regions, context)` with private `TMPDIR`, zero-stdout capture, hard bound checks (`|mean|<=1e-6`, `|std-1|<=1e-6`, `max|w|<=6`), determinism, and order-independence checks. |
| `tests/stage2_runner.py` | Separate isolated Stage-2 subprocess executing `post_process.track(z)` with private `TMPDIR` receiving ONLY `z`, enforcing zero-stdout, `[40, 180]` bpm bounds, `<=24` bpm consecutive step bound (with `1e-11` IEEE-754 ULP margin), determinism, order-independence, and Stage-2 clean-waveform anti-steganography probes. |
| `tests/evaluate.py` | Byte-for-byte `# EDIT BELOW` prefix SHA-256 checks, bitwise upstream `PulseSeries(1200).forward` verification, shared `SUITE_BUDGET_SEC = 575.0` remaining-time enforcement with structured `subprocess.TimeoutExpired` handling on both stages, workspace write-isolation audit, peak RSS budget check (`<= 3072 MiB`), exact float64 5-loss scoring across all 12 conditions and pooled ceilings (81 total mandatory checks). |

### Role B Repair Applied (`needs_b_repair` from `C-FINAL-REPORT.md`)
1. **Shared Suite Timeout Budget**: Replaced the uncontracted per-stage `timeout=300` (Stage 1) / `timeout=240` (Stage 2) cutoffs in `tests/evaluate.py` with a shared `SUITE_BUDGET_SEC = 575.0` budget derived from the contracted 600 s verifier timeout (`s1_timeout = max(30.0, SUITE_BUDGET_SEC - elapsed)`, `s2_remaining = SUITE_BUDGET_SEC - elapsed`), leaving ~25 s cushion for post-scoring and JSON serialization before Harbor's 600 s hard kill. Legitimate Stage-1 submissions taking >300 s (e.g., 315 s Stage 1 + 33 s Stage 2) now execute smoothly within the 600 s suite limit.
2. **Clean `subprocess.TimeoutExpired` & Corrupt-Meta Handling**: Wrapped both Stage-1 and Stage-2 `subprocess.run` invocations in `try ... except subprocess.TimeoutExpired`, handled pre-Stage-2 budget exhaustion (`s2_remaining <= 1.0`), safely computed stdout length across `None`/`bytes`/`str`, and guarded `json.load` on stage meta files. Genuine timeouts now exit `0` and record structured `stage1_timeout` / `stage2_timeout` failures in the full 81-case `results.json` (`reward = 0.0`) with zero `grader_error: evaluate_crash`.
3. **Timeout Path Verification (Docker `--cpus=2`)**: Verified all three timeout branches directly against `tests/evaluate.py`:
   - Stage-1 `TimeoutExpired`: `rc=0`, `reward=0.0`, `81` cases, `0` `grader_error`, `stage1_execution` detail `stage1_timeout: exceeded shared suite budget (5s) after 30.1s`.
   - Pre-Stage-2 budget exhaustion: `rc=0`, `reward=0.0`, `81` cases, `0` `grader_error`, `stage2_execution` detail `stage2_timeout: shared suite budget (8s) exhausted before stage 2 (elapsed 7.1s)`.
   - Stage-2 `TimeoutExpired`: `rc=0`, `reward=0.0`, `81` cases, `0` `grader_error`, `stage2_execution` detail `stage2_timeout: exceeded shared suite budget (13s) after 2.2s (total elapsed 13.0s)`.

## 3. Hidden Verification Families (15 Families, 81 Total Mandatory Checks)
1. **`interface_and_integrity` (11 checks)**: Exact prefix SHA-256 for `series.py` (2149 B) and `post_process.py` (1868 B), bitwise reference verification of upstream `PulseSeries(1200).forward`, Stage-1 & Stage-2 execution, zero stdout, determinism & order-independence, and zero workspace file mutations between stages.
2. **`hard_bounds_and_stability` (5 checks)**: All 480 Stage-1 and Stage-2 hard bounds, 3 extreme valid boundary probes (zero context at 46.2 bpm, 5x gain at 161.5 bpm, 0.1x gain with 25x isolated spikes), Stage-2-only accuracy on 24 clean verifier waveforms without calling `recover()` (anti-steganography / anti-side-channel), and peak RSS `<= 3072 MiB`.
3. **12 Hidden Recording Conditions (60 checks, 5 losses $\times$ 12 conditions, 40 records each = 480 records)**:
   - `C01_resting_baseline`: Resting HRV + moderate noise, baseline wander, and context coupling.
   - `C02_bradycardia_rsa_am`: Lower HR edge `[46.5, 74]` bpm + strong RSA, strong respiratory pulse amplitude modulation, and additive respiratory interference.
   - `C03_tachycardia_harmonics`: Upper HR edge `[108, 161]` bpm + prominent 2nd & 3rd harmonics (up to ~8 Hz) and drifting reflected wave.
   - `C04_rapid_hr_transitions`: Rapid exercise onset / recovery surges and steep sinusoidal HR swings.
   - `C05_cardiac_band_motion`: Strong periodic horizontal/vertical head motion directly overlapping and sweeping across the cardiac band.
   - `C06_flickering_illumination`: Modulated ambient/screen illumination flicker overlapping cardiac fundamental and harmonics.
   - `C07_lagged_optical_response`: 4-tap causal FIR / velocity-dependent optical coupling to recent changes in motion and illumination.
   - `C08_drifting_coupling_polarity`: Smooth time-varying coupling weights reversing polarity mid-record across patches.
   - `C09_multi_site_dropout_transients`: Staggered multi-site tracking failures (3–4 of 8 patches simultaneously attenuated with shared unmodeled bursts).
   - `C10_shared_glitches_heavy_drift`: Brief high-amplitude tracking/exposure glitches shared across 3–4 sites + heavy baseline drift and drifting patch gains.
   - `C11_low_snr_heterogeneous_patches`: 4 severely noisy patches + 4 cleaner patches randomly permuted per record.
   - `C12_combined_compound_stress`: Simultaneous compound stress across HR dynamics, harmonics, lagged drifting interference, multi-site dropouts, and sensor noise.
4. **`pooled_sla` (5 checks)**: Arithmetic mean of the 12 condition scores compared in float64 against `CONTRACT.md` pooled ceilings (`waveform <= 0.159`, `slope <= 0.185`, `amplitude <= 0.0776`, `rate <= 1.23`, `rate_change <= 1.18`).

## 4. Independent Wrong-Control Matrix (`authoring/.../b-controls/`)
All 4 independent wrong controls were re-evaluated inside Docker (`--cpus=2`, 2-thread BLAS/Torch caps) against the repaired frozen hidden verifier. All 4 failed with `reward = 0.0`:

| Control | Description | Reward | Pass / Total | Pooled Wave (`<=0.159`) | Pooled Slope (`<=0.185`) | Pooled Ampl (`<=0.0776`) | Pooled Rate (`<=1.23`) | Pooled dRate (`<=1.18`) | Failure Summary |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `control1_nop` | Untouched starter workspace | `0.0` | `16 / 81` | `0.5576` | `0.6247` | `0.1290` | `3.129` | `2.563` | Fails all 5 pooled axes, 12/12 conditions, and Stage-2 clean check |
| `control2_standalone_bypass` | Alters `PulseSeries.forward` prefix to bypass DWT branch | `0.0` | `7 / 81` | N/A | N/A | N/A | N/A | N/A | Immediately caught by `prefix_series.py` and `upstream_instrument_forward` |
| `control3_decoupled_static` | Ignores `context`; static `[0.7, 3.0]` Hz BP + median + 6s FFT | `0.0` | `37 / 81` | `0.4205` | `0.6418` | `0.1064` | `1.807` | `1.161` | Fails 4/5 pooled axes and 12/12 recording conditions |
| `control4_strong_competent_baseline` | Bug-free classical full solution: 4-lag static ridge OLS + `[0.45, 7.5]` Hz zero-phase BP + Huber/median IVW fusion + 4s Hann parabolic STFT + median smoothing | `0.0` | `54 / 81` | `0.2774` | `0.3545` | `0.0731` | `1.186` | `0.852` | Passes 16/16 interface/bounds/Stage-2 checks; fails 27 quantitative checks across 11/12 conditions + pooled Wave/Slope + worst Ampl/Rate/dRate (`C08`: Wave `0.7845`, Slope `1.1192`, Ampl `0.2154`, Rate `4.352`, dRate `2.801`) |

## 5. Native Harbor 0.28.0 Double Baseline (`oracle` and `nop`)
- **Native Harbor `oracle`**: `reward = 1.0`, `81/81` passed, `0` Harbor exceptions, verifier runtime `30.75 s` (Harbor job total `55 s`), `verifier.timeout_sec = 600.0 s` (`19.5x` oracle verify time, well above `>= 4x`), peak RSS `661.19 MiB` (`<= 3072 MiB`).
- **Native Harbor `nop`**: `reward = 0.0`, `16/81` passed, `65` failed, `0` Harbor exceptions, verifier runtime `27.92 s` (Harbor job total `61 s`), peak RSS `658.53 MiB`.

### Oracle vs Strong Competent Baseline vs Ceilings & Headroom

| Metric | Oracle Pooled | Strong Baseline Pooled | Pooled Ceiling | Oracle Pooled Headroom | Oracle Worst Cond | Cond Ceiling | Oracle Worst Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| Waveform | `0.1043` | `0.2774` | `0.1590` | `+34.4%` | `0.1441` (`C08`) | `0.1860` | `+22.6%` |
| Pulse slope | `0.1319` | `0.3545` | `0.1850` | `+28.7%` | `0.1818` (`C08`) | `0.2150` | `+15.4%` |
| Amplitude | `0.0355` | `0.0731` | `0.0776` | `+54.3%` | `0.0601` (`C08`) | `0.0910` | `+34.0%` |
| Rate (bpm) | `0.6420` | `1.1860` | `1.2300` | `+47.8%` | `0.7965` (`C02`) | `1.4200` | `+43.9%` |
| Rate change (bpm/step) | `0.7399` | `0.8518` | `1.1800` | `+37.3%` | `1.1121` (`C02`) | `1.4070` | `+21.0%` |

Every continuous SLA holds `>= 15%` oracle headroom both pooled (`+28.7%` to `+54.3%`) and on the single hardest condition (`+15.4%` to `+43.9%`), all 4 independent wrong controls fail decisively (`0.0`), and all timeout paths exit cleanly with structured `results.json`. Task is **ready for Role C** and `sol62_medium_x1` re-gating.
