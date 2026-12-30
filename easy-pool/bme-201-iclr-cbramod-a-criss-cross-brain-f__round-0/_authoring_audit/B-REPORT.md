# Role B Independent Verification Report — `bme-201-iclr-cbramod-a-criss-cross-brain-f`

## 1. Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, and validated the entire hidden verifier (`tests/test.sh`, `tests/run_grader.py`, `tests/hidden_suite.py`, `tests/crlb.py`) and all discrimination controls strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to inspecting `solution/`. Preserved `tests/NOTICE` unchanged.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified `instruction.md`, `task.toml`, and every file under `environment/` match all SHA-256 hashes in `PUBLIC-HANDOFF.md`, with zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, usernames, hostnames, internal paths, or mirror URLs.
- **Docker & Base Image Hygiene**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, and pins `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Confirmed the task operates directly on the real criss-cross spatial-temporal EEG transformer architecture (`stripes.py`: split spatial/temporal multihead self-attention `TransformerEncoderLayer`/`TransformerEncoder`; `instrument.py`: dual time-domain Conv2d+GroupNorm+GELU & `rfft`-magnitude spectral `PatchEmbedding` with 2D depthwise `(19, 7)` asymmetric conditional positional encoding and `ArrayModel`), requiring exact reverse-mode calibration (`pullback`, `transfer`) and joint sparse rank-1 cortical dipole recovery with simultaneous ocular/muscle nuisance separation and faulty-line rejection (`recover`).
- **Contract Clarity**: `CONTRACT.md` has zero ambiguities, contradictions, or undocumented tie-breaks.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Implemented in `tasks/bme-201-iclr-cbramod-a-criss-cross-brain-f/tests/` (retaining `tests/NOTICE`):
- `test.sh`: Harbor 0.28.0 main-container entrypoint; creates `/logs/verifier`, traps temp cleanup on `EXIT`, enforces `TORCH_NUM_THREADS=1` and bounded BLAS threads, executes `run_grader.py` under a `570 s` guard timeout, and guarantees valid `results.json` and `reward.txt` (`0.0` on crash/timeout).
- `crlb.py`: Exact machine-precision block-decomposed local Cramér-Rao unit-noise responses `||L J^+||_F` on the rank-1 dipole tangent space (verified against brute-force full-space SVD to `4.7e-16` relative difference) and exact hard-check evaluators.
- `hidden_suite.py`: Deterministic synthetic EEG phantom generator (upper-hemisphere scalp electrodes, 3-axis common-average-referenced spherical cortical dipole leadfields, ERP/evoked waveforms, frontal ocular EOG & temporal muscle EMG nuisances, 1/f+alpha CAR background EEG pilots, missing-patch masks, orthogonal missing-patch readouts, and independently differentiated float32->float64 reference calibration).
- `run_grader.py`: Fresh isolated evaluation across **9 families (21 total checks)**:
  1. `integrity_and_boundary` (4 cases): byte-for-byte SHA-256 verification of protected prefixes of `stripes.py` (5068 B), `instrument.py` (3541 B), full `bench.py` (622 B), and untouched forward methods.
  2. `calibration_adversarial` (3 cases): direct `pullback`/`transfer` anti-bypass probe using an independent synthetic `cotangent` unrelated to `readout` plus unmasked exact-zero-spectrum patches (`<= 3e-5`), masked-only perturbation zero-leakage invariance (`<= 3e-5`), and determinism rerun (`<= 1e-6`).
  3. Six distinct adversarial clinical/physical recording regimes (**12 equally weighted recordings**, 2 per regime, spanning the full contract ranges `C∈[12,20]`, `P∈[3,8]`, `M∈[48,96]`, `K∈[128,256]`, `G∈[80,256]`, `H∈[3,9]`):
     - `correlated_shared_waveforms` (`F1_corr_shared_01`, `F1_corr_shared_02`): strongly correlated trial drives (`ρ=0.90–0.92`) and identical transient waveforms shared across distinct cortical sites.
     - `overloaded_rank1_geometry` (`F2_overloaded_r1_01`, `F2_overloaded_r1_02`): dense active sources (`S=14, M=52, R=5, H=6` and `S=15, M=56, R=6, H=7`) where `3S + H > M - R` (unconstrained 3-DoF block OLS is strictly underdetermined) while `S + R + H < M` is well-conditioned under the rank-1 manifold model.
     - `extreme_ocular_muscle_nuisance` (`F3_extreme_nuis_01`, `F3_extreme_nuis_02`): dominant EOG/EMG nuisances (`H=8–9`, nuisance-correlated neural drives `0.65–0.70`) coupled with faulty lines placed on highest-leverage rows of `B`.
     - `stealth_and_lowrank_faults` (`F4_stealth_faults_01`, `F4_stealth_faults_02`): high fault count (`R=8–9`) combining strong bursty corruptions with moderate stealth (`5σ`) and low-rank drift faults correlated with signal/nuisance profiles.
     - `heavy_missing_fast_transients` (`F5_mask_fast_zero_01`, `F5_mask_fast_zero_02`): minimum-scale boundary (`C=12, M=48, K=128, G=80, H=3`) and short high-lead boundary (`C=20, P=3`), 38% contiguous channel/block dropout, sharp high-frequency gamma/spike transients stressing `fast_changes`, and unmasked exact-zero-spectrum patches.
     - `large_scale_high_coherence` (`F6_large_coherence_01`, `F6_large_coherence_02`): maximum-scale stress (`C=20, P=8, M=96, K=256, G=256, H=9, D=777`) with closely spaced cortical dipole pairs.
  4. `aggregate_sla_and_resources` (2 cases): 12-recording arithmetic mean `<= 1.22` on all 5 readouts, peak RSS `<= 3072 MiB`, and elapsed time `<= 600 s`.

## 3. Independent Discrimination Controls Matrix
All private control scripts and logs are stored strictly under `authoring/bme-201-iclr-cbramod-a-criss-cross-brain-f/b-controls/`.

| Control | Description | Reward | Pass / Total | Failed Families | Max Mean Ratio | Elapsed (s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `5 / 21` | `8 / 9` | `Inf` | `31.25` | `1257.6` |
| `ctrl2_standalone_bypass` | Bypassed `pullback` + truncated FD `transfer` + blind `recover` | `0.0` | `6 / 21` | `8 / 9` | `26295.6` | `44.05` | `1292.6` |
| `ctrl3_decoupled_naive` | Exact `pullback`/`transfer` + raw row-norm fault drop + correlation screen + 3-DoF OLS->SVD | `0.0` | `8 / 21` | `7 / 9` | `8.03e7` | `39.65` | `1275.8` |
| `ctrl4a_strong_huber_3dof` | **Strong Competent Baseline A**: Exact `pullback`/`transfer` + Huber-IRLS low-rank fault rejection + 3-DoF Block-OMP + 3-DoF OLS + SVD rank-1 truncation + `U` refit | `0.0` | `8 / 21` | `7 / 9` (all 6 clinical regimes + SLA) | `33.84` | `49.97` | `1277.3` |
| `ctrl4b_strong_pb_rank1_omp` | **Strong Competent Baseline B**: Exact `pullback`/`transfer` + full-row `P_{B^\perp}` SVD fault drop + greedy rank-1 OMP + exact rank-1 ALS polish | `0.0` | `12 / 21` | `6 / 9` (5 clinical regimes + SLA) | `30.89` | `38.24` | `1288.3` |
| `ctrl5_blind_independent_oracle` | Role B independent blind solver (coupled IRLS fault exclusion + MUSIC + swap + rank-1 ALS) | `1.0` | `21 / 21` | `0 / 9` | `1.0081` | `46.73` | `1279.6` |

All 5 wrong controls (including two strong, bug-free competent baselines) score `0.0` and fail across 6–8 hidden families.

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
Executed via native `harbor run -e docker` with proxies unset:
- **Harbor `oracle`**: `reward.txt == 1.0`, `21 / 21` passed, `0` exceptions, `oracle_verify_sec = 61.14 s` (vs `verifier.timeout_sec = 600.0 s`, **9.8x** timeout margin), peak RSS `1332.17 MiB` (vs `3072 MiB` limit, **56.6%** memory headroom).
- **Harbor `nop`**: `reward.txt == 0.0`, `5 / 21` passed, `0` exceptions, `15.53 s`, peak RSS `1252.91 MiB`.

### Continuous SLA Headroom Table (Harbor `oracle`)

| Continuous Metric | SLA Limit | Harbor Oracle | Headroom | Independent Blind Oracle | Strong Baseline 4A | Strong Baseline 4B |
|---|---:|---:|---:|---:|---:|---:|
| `pullback` max relerr | `<= 3.00e-5` | `0.00e+00` | `100.0%` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `transfer` max relerr | `<= 3.00e-5` | `1.62e-06` | `94.6%` | `1.62e-06` | `1.62e-06` | `1.62e-06` |
| Mean `missing_voltage` | `<= 1.22` | `1.0057` | `17.6%` | `1.0057` | `16.897` | `13.167` |
| Mean `fast_changes` | `<= 1.22` | `1.0013` | `17.9%` | `1.0013` | `16.851` | `12.918` |
| Mean `source_components` | `<= 1.22` | `1.0049` | `17.6%` | `1.0045` | `33.838` | `30.893` |
| Mean `nuisance_separation` | `<= 1.22` | `0.9999` | `18.0%` | `0.9999` | `14.211` | `5.723` |
| Mean `clean_neural_telemetry` | `<= 1.22` | `1.0081` | `17.4%` | `1.0081` | `21.924` | `8.619` |
| Max `missing_voltage` | `<= 1.29` | `1.0527` | `18.4%` | `1.0527` | `70.141` | `51.541` |
| Max `fast_changes` | `<= 1.29` | `1.0416` | `19.3%` | `1.0415` | `67.793` | `45.531` |
| Max `source_components` | `<= 1.29` | `1.0383` | `19.5%` | `1.0383` | `173.063` | `203.702` |
| Max `nuisance_separation` | `<= 1.29` | `1.0203` | `20.9%` | `1.0203` | `70.946` | `12.408` |
| Max `clean_neural_telemetry` | `<= 1.29` | `1.0371` | `19.6%` | `1.0371` | `106.550` | `29.158` |

Every continuous metric sits squarely inside the `17.4%–20.9%` fair oracle headroom sweet spot, all 12 recordings pass all hard checks (`HC1=1, HC2=1, HC3=1`), and all verification Docker artifacts have been cleaned up. Verdict: **`ready_for_c`**.
