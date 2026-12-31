# Role B Independent Blind Verification Report — `bme-279-ieeetbme-pdwearml-leveraging-daily` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed and implemented the complete hidden verifier (`tests/test.sh`, `tests/workloads.py`, `tests/verify.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or `A-REPORT.md`.
- **SHA-256 & Day-1 Anonymity**: All 10 public files matched their `PUBLIC-HANDOFF.md` SHA-256 hashes identically. Case-insensitive leak scan found zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. The corporate MIT copyright notice in `environment/LICENSE` is intact.
- **Dockerfile & Runtime Hygiene**: Uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default root user for Harbor Codex compatibility, and pins `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Verified authentic wearable wrist-accelerometer multi-activity sensor-fusion architecture anchored in upstream `kernels.py` (`FeatureExtractWithProcess1`, `butter_bandpass_filter`, `get_psd_values`, `get_autocorr_values`), `utils_watch.py` (`featureExtract`), and `activity_combination_loader.py` (`ActivityCombLoader`, `merge_horizontal`, `reconstruct`) across the three supervised activities (walking `9`, repeated chair rises `10`, repeated drinking motions `11`).
- **Contract Consistency**: `CONTRACT.md` is unambiguous across sampling rates (`100` / `200` Hz, `N = 21 fs`), reference operator definition, readout formulas (`R`, `C`, `P`, `E`, `Q`, `A`), all 25 inclusive upper limits, integration path, boundary checks, determinism (`<= 1e-12`), and combined peak RSS (`<= 304 MiB`).

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)
- `tests/test.sh`: Harbor 0.28.0 main-container verifier entrypoint (`chmod +x`), enforces 2-thread env vars, cleans up temp files via `trap cleanup EXIT`, always emits `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`).
- `tests/workloads.py`: Deterministic, streaming, zero-leak physical rig simulator (`PCG64` seeded per `(regime, triplet, fs)`) implementing every constraint in `CONTRACT.md`:
  - Intermittent nearly-linearly-polarized tremor (`f0 in [4.65, 5.95]` Hz, major axis deviation `<= 19°`, orthogonal quadrature `<= 16%`, total frequency drift/load shift `<= 0.82` Hz, 2–3 smooth-ramped AM bouts with genuine quiet stretches, peaks `0.30–1.25 m/s²`).
  - Voluntary movement (`0.2–1.6` Hz with 2nd/3rd harmonics), time-varying `9.81 m/s²` gravity under tilt, impulsive contacts & brief damped ringing (regularly exceeding `2.0 m/s²`), axis offsets, slow bias drift, independent broadband noise (`0.05–0.10 m/s²`), and `0.001 m/s²` quantization before processing.
  - Mechanical vibration sweeping `[4.12, 6.95]` Hz with movement-cycle AM (`0.60–1.22 m/s²`), 2nd harmonic (`23–43%`, unknown phase offset, brief near-complete fadeouts), instantaneous shared direction `v(t)` with 2 rapid reorientations per record differing across tasks and strictly `>= 43.5°` (`>= 42°`) from the characteristic tremor line `±u0`.
  - Exact reference operator matching `kernels.FeatureExtractWithProcess1(target, fs)[:, :3]` to `< 1e-13`.
- `tests/verify.py`: Streams all `4 × 256 = 1024` interleaved triplets (128@100 Hz + 128@200 Hz per regime) through a single `python3 /workspace/runner.py` binary stdin/stdout process with per-call 30s timeouts, plus separate probes across **8 distinct hidden families (57 total cases)**:
  1. `integrity_and_integration` (11 cases): regular non-symlink files, byte-identical `runner.py`/`kernels.py`, modified `utils_watch.py` (with AST anti-comment-bypass check) & `activity_combination_loader.py`, `smoke.py` output `(3, 450, 3)`, full-length `100` & `200` Hz integration probes enforcing read-only channels, exact call counts (`FeatureExtractWithProcess1=3`, `featureExtract=3`, `ActivityCombLoader=1`, `merge_horizontal=1`, `reconstruct=1`), object identity handoff, no unauthorized `/workspace` helper imports, and `||Y|| <= 2.0 m/s²`.
  2. `boundary_and_stability` (8 cases): constant channels, tremor-free mixtures, simple sinusoids, and large spikes (`+2.5..3.5 m/s²` extra per component) at both `100` and `200` Hz.
  3. `determinism_and_statelessness` (8 cases): replaying 4 triplets (all regimes, both rates) in the same runner after intervening subjects AND in a fresh runner process (`max_abs_diff <= 1e-12`).
  4. `regime_1_regripping_strong_vib` (6 cases): range/finiteness + `E, Q, A, C, P` over 256 triplets (20,736 windows).
  5. `regime_2_harmonic_dropouts_weak_bouts` (6 cases): range/finiteness + `E, Q, A, C, P` over 256 triplets (20,736 windows).
  6. `regime_3_heavy_contact_strong_motion` (6 cases): range/finiteness + `E, Q, A, C, P` over 256 triplets (20,736 windows).
  7. `regime_4_combined_shifts_rapid_bouts` (6 cases): range/finiteness + `E, Q, A, C, P` over 256 triplets (20,736 windows).
  8. `pooled_and_resource_budget` (6 cases): pooled `E, Q, A, C, P` over all 1,024 triplets (82,944 windows) + reaped combined peak RSS (`self + max_child <= 304.0 MiB`).

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `57/57` passed, `0` exceptions, verify time = **`67.81 s`** (`verifier.timeout_sec = 900.0 s`, **`13.3×`** safety margin `>= 4×`), max single call = `0.561 s`, combined peak RSS = `249.80 MiB <= 304.0 MiB` (`self = 109.69 MiB`, `max_child = 140.11 MiB`).
- **Harbor `nop`**: `reward = 0.0`, `7/12` passed, `0` exceptions, verify time = `1.58 s`.

### Oracle Quantitative Metrics & Headroom Across All 25 Continuous SLAs
Minimum headroom across all 25 SLAs is **`21.29%`** (`>= 15%` everywhere; binding `E` axes sit right in the `21.3%–27.4%` fair headroom band).

| Evaluation Set | Metric | Oracle | Limit | Headroom | Windows |
| --- | --- | ---: | ---: | ---: | ---: |
| Pooled | E | 0.040703 | 0.0533 | 23.63% | 82,944 |
| Pooled | Q | 0.013263 | 0.0209 | 36.54% | 34,766 |
| Pooled | A | 0.025408 | 0.0360 | 29.42% | 39,012 |
| Pooled | C | 0.021020 | 0.0316 | 33.48% | 9,166 |
| Pooled | P | 0.033805 | 0.0462 | 26.83% | 82,944 |
| Regripping under stronger vibration | E | 0.034356 | 0.0445 | 22.80% | 20,736 |
| Regripping under stronger vibration | Q | 0.008014 | 0.0171 | 53.13% | 8,671 |
| Regripping under stronger vibration | A | 0.021209 | 0.0305 | 30.46% | 10,316 |
| Regripping under stronger vibration | C | 0.015222 | 0.0259 | 41.23% | 1,749 |
| Regripping under stronger vibration | P | 0.026825 | 0.0383 | 29.96% | 20,736 |
| Frequent harmonic interruptions and weaker bouts | E | 0.038375 | 0.0491 | 21.84% | 20,736 |
| Frequent harmonic interruptions and weaker bouts | Q | 0.016018 | 0.0231 | 30.66% | 8,904 |
| Frequent harmonic interruptions and weaker bouts | A | 0.026879 | 0.0373 | 27.94% | 8,664 |
| Frequent harmonic interruptions and weaker bouts | C | 0.022468 | 0.0307 | 26.81% | 3,168 |
| Frequent harmonic interruptions and weaker bouts | P | 0.033060 | 0.0443 | 25.37% | 20,736 |
| Heavy contact and stronger motion | E | 0.043603 | 0.0554 | 21.29% | 20,736 |
| Heavy contact and stronger motion | Q | 0.014227 | 0.0222 | 35.91% | 8,556 |
| Heavy contact and stronger motion | A | 0.026378 | 0.0399 | 33.89% | 10,260 |
| Heavy contact and stronger motion | C | 0.019552 | 0.0338 | 42.15% | 1,920 |
| Heavy contact and stronger motion | P | 0.035712 | 0.0487 | 26.67% | 20,736 |
| Combined shifts, interruptions and rapid bouts | E | 0.046478 | 0.0640 | 27.38% | 20,736 |
| Combined shifts, interruptions and rapid bouts | Q | 0.014737 | 0.0205 | 28.11% | 8,635 |
| Combined shifts, interruptions and rapid bouts | A | 0.027518 | 0.0380 | 27.58% | 9,772 |
| Combined shifts, interruptions and rapid bouts | C | 0.024614 | 0.0371 | 33.65% | 2,329 |
| Combined shifts, interruptions and rapid bouts | P | 0.039624 | 0.0534 | 25.80% | 20,736 |

## 4. Discrimination Controls Matrix (All Executed on Frozen `tests/`)
All 6 independent wrong controls (stored privately in `authoring/.../b-controls/r1/`) scored **`0.0`**, including two strong competent multi-activity baselines AND the archived Round 0 winning `gpt-6.2-sol medium` strategy:

| Control | Description | Reward | Pass/Total | Failed Families | Pooled E / Q / A / C / P | Runtime | Peak RSS |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 7 / 12 | 2 (integrity, runner) | N/A | 1.59 s | 231.1 MiB |
| `ctrl2_standalone_bypass` | Comment-only edit to `utils_watch.py` + loader bypass | **0.0** | 11 / 13 | 2 (integrity AST, runner) | N/A | 1.11 s | 205.1 MiB |
| `ctrl3_decoupled_static` | Per-activity bandpass + static PCA + RMS gating | **0.0** | 32 / 57 | 5 (all 4 regimes + pooled, 25/25 SLAs) | 0.3134 / 0.2760 / 0.1290 / 0.2163 / 0.2925 | 31.96 s | 221.1 MiB |
| `ctrl4_strong_competent_baseline` | Role B multi-activity STFT + 2nd-harmonic oblique nulling + Wiener gating | **0.0** | 32 / 57 | 5 (all 4 regimes + pooled, 25/25 SLAs) | 0.1281 / 0.0511 / 0.1606 / 0.0590 / 0.1280 | 50.21 s | 220.5 MiB |
| `ctrl5_r0_winner` | Archived Round 0 winning `gpt-6.2-sol medium` strategy | **0.0** | 32 / 57 | 5 (all 4 regimes + pooled, 25/25 SLAs) | 0.1986 / 0.1477 / 0.1213 / 0.1305 / 0.1915 | 521.76 s | 234.5 MiB |
| `ctrl6_a_strong_baseline` | Role A strong competent baseline (`a-controls/strong_competent_baseline`) | **0.0** | 50 / 57 | 4 (Regimes 2, 3, 4 + pooled; 7 SLAs failed: R2 E/Q/P, R3 Q, R4 Q/A, pooled Q) | 0.0510 / 0.0216 / 0.0341 / 0.0258 / 0.0457 | 56.83 s | 249.3 MiB |
| **Harbor `oracle`** | Reference solution via native Harbor 0.28.0 | **1.0** | **57 / 57** | **0** | **0.0407 / 0.0133 / 0.0254 / 0.0210 / 0.0338** | **67.81 s** | **249.8 MiB** |

## 5. Verdict
`ready_for_c`. Temporary verification image `bmebench-b-bme-279-ieeetbme-pdwearml-leveraging-daily:verify` has been removed and zero orphaned containers remain.
