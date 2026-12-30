# BME-Bench v1.0 — Role B Blind Independent Verifier Report (`bme-186-miccai-melon-multimodal-mixture-of`, Round 1)

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible task files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited strictly prior to designing and freezing the hidden verifier (`tasks/bme-186-miccai-melon-multimodal-mixture-of/tests/test.sh` and `hidden_bench.py`). `solution/` was never read during verifier design or calibration.

- **Day-1 Anonymity & Provenance Leak Check**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Only official GPLv3 FSF license text remains in `COPYING` and anonymous GPL notice in `NOTICE`.
- **Base Image & Harbor Compatibility**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, retains the default `root` user, sets `OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""`, and matches `task.toml` (`cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`).
- **Real-BME-Systems Authenticity**: The task operates directly on the upstream sparse mixture-of-experts and multimodal temporal/spectral fusion architecture (`experts.py`: `InputEmbedding`, `RMSNorm`, `TemporalBlock`, `SparseExpertsLayer`; `readout.py`: `Temporal`, `Spectrum`, `Fusion` with whole-shift `MultiheadAttention` and 4 mobility classifiers; `preprocess.py` & `model.py`) paired with a coupled biomedical wrist-accelerometer / wireless-bed-witness restoration inverse problem.
- **Contract Clarity**: `environment/CONTRACT.md` is complete and unambiguous across timing equations (`k[j] in {0,1,2,3}`, `f[j] in [0.10, 0.90]`, cross-epoch tap carry), 12-channel piecewise-linear gain knots (`0, 1200, ..., N`), nonlinear clean-motion contact/loading states (`m[t], c[t]`), disturbance/packet-loss rules, float64 view/spectrogram specifications, runtime instrumentation rules, and all 6 mean/individual acceptance ceilings.

## 2. Independent Hidden Verifier Architecture (`tests/`)

- **`tests/test.sh`**: Harbor 0.28.0 main-container entrypoint (`chmod +x`), caps CPU threads to 2, cleans temporary files via `trap cleanup EXIT`, enforces a `555 s` outer timeout wrapper around `hidden_bench.py`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written even on candidate crash/timeout.
- **`tests/hidden_bench.py`**: Completely independent synthetic generator and grader written strictly from `CONTRACT.md`, totaling **17 mandatory cases** across **8 families**:
  1. **`structural_and_determinism` (4 cases)**:
     - `frozen_files_sha256`: Verifies byte-exact SHA-256 of `/workspace/experts.py` (`fc681668...`) and `/workspace/readout.py` (`dbeacc4e...`) prior to import.
     - `pre_structural_probe` (`B=2, N=2400`): Runtime instrumentation proving `preprocess.restore` is called once with matching inputs and returns `X` matching output within `1e-12`, `preprocess.compute_window_features` and `preprocess.create_spectrogram` are called at least once each, frozen `readout.Fusion` runs in `eval()` mode with unmodified `state_dict` and receives CPU `float32` tensors equal to `(A, D)` on its last call returning `P` within `1e-12`, zero monkeypatching of frozen `experts`/`readout` methods, Euclidean norm in `[0.25, 2.5]` g, and independent recomputation checks (`A <= 1e-7`, `D <= 1e-5`, `P <= 2e-6`).
     - `post_structural_probe_and_determinism` (`B=2, N=2400`): Re-runs identical probe after all 12 shifts and enforces exact structural compliance plus `<= 1e-12` max abs diff against pre-probe on all four arrays `(X, A, D, P)`.
     - `runtime_and_memory_budget`: Enforces total elapsed time `<= 540 s` and Linux `VmHWM` peak RSS `<= 1280 MiB`.
  2. **`timing_jumps` (2 shifts, `B=24, N=7200`)**:
     - `R01_rapid_clock_hops`: Forced integer `k[j]` jumps across epochs with extreme fractional delays near `0.10–0.24` / `0.76–0.90` and rich broadband witness excitation (`noise=0.0028`).
     - `R02_boundary_tap_carry`: Strong delayed taps (`U[t-1], U[t-2]`), rapid clock hops, and damped shocks straddling epoch boundaries (`t = 600*j ± 5`) stressing exact cross-epoch tap carry (`noise=0.0030`).
  3. **`nonlinear_coupling` (2 shifts)**:
     - `R03_posture_sweeps`: Continuous 3D wrist re-orientation sweeping elevation and azimuth across each burst, exciting orientation-dependent `0.65 m[t] (m[t]^T F[t])` normal coupling (`noise=0.0031`).
     - `R04_bursty_loading_hysteresis`: Intermittent vigorous activity bouts (`1.10–2.55 Hz`) with sudden stops into quiet rest, stressing `c[t]` loading buildup and `0.982` IIR decay hysteresis (`noise=0.0033`).
  4. **`gain_nonlinearity` (2 shifts)**:
     - `R05_steep_gain_ramps`: Steep piecewise-linear gain drift with sign reversals across knots `0..7200`, correlated witness axes (`0.55–0.78`), and drifting in-band tones (`noise=0.0029`).
     - `R06_strong_quadratic_shocks`: Frequent high-amplitude damped bed shocks (`0.24–0.46 g`) with strong quadratic gains on `U|U|/0.1` (`noise=0.0032`).
  5. **`disturbance_loss` (2 shifts)**:
     - `R07_clustered_glitches`: High density (`34–52`/burst) of `0.08–0.48 g` electronic disturbances including adjacent 2–3 sample glitch clusters, gap-bordering glitches, and coinciding losses (`noise=0.0034`).
     - `R08_active_long_gaps`: High density (`16–24`/burst) of 3–5 sample internal NaN runs concentrated on curved active bouts (`1.15–2.55 Hz`) with bordering disturbances (`noise=0.0030`).
  6. **`denoising_bandwidth` (2 shifts)**:
     - `R09_high_noise_quiet_heavy`: Maximum contract read noise (`noise=0.0040 g`) on quiet-heavy shifts (`~82%` quiet) with gentle respiratory excursions, stressing Quiet RMS and `-75 dB` spectrogram floor.
     - `R10_fast_cadence_harmonics`: Fast cadence (`1.65–2.65 Hz`) with strong 2nd harmonics (`3.3–5.3 Hz`) and overlapping drifting witness tones (`noise=0.0035 g`), stressing Active `ΔE` preservation.
  7. **`combined_stress` (2 shifts)**:
     - `R11_mixed_shift_extremes`: Mixed burst intensities (sedated to vigorous) activating all 4 frozen `Fusion` mobility channels under simultaneous posture sweeps, clock hops, gain sign flips, shocks, and clustered glitches (`noise=0.0037`).
     - `R12_adversarial_coincident`: Simultaneous high read noise (`0.0039 g`), bursty loading hysteresis, posture sweeps, boundary shocks, steep gain ramps, strong quadratic pickup, clustered/bordering glitches, and long active gaps.
  8. **`aggregate_means` (1 case)**:
     - `aggregate_12_shift_means`: Enforces every unweighted 12-shift arithmetic mean `<=` its `CONTRACT.md` mean ceiling without rounding.

## 3. Discrimination Control Matrix (6 Independent Wrong Controls)

All controls were run inside the clean task container (`--rm --cpus=2`, thread caps `=2`) against the frozen verifier (`/tests/test.sh`). Every single wrong control — including two strong R1 classical/decoupled baselines and the archived Round 0 winning `gpt-6.2-sol medium` submission — scored **`0.0`**, failing all 6 competing metric axes and 7–8 families.

| Control | Description | Reward | Cases Pass/Total | Families Failed | `quiet_rms` mean (`<=0.00134`) | `active_de` mean (`<=0.123`) | `loss_rms` mean (`<=0.55`) | `a_mae` mean (`<=0.0209`) | `d_rms` mean (`<=1.64`) | `p_mae` mean (`<=0.0021`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `2/17` | `8/8` | N/A (NotImplemented) | N/A | N/A | N/A | N/A | N/A |
| `ctrl2_bypass` | Standalone bypass skipping `restore`, views, and `Fusion` | `0.0` | `2/17` | `8/8` | N/A (Instrumentation fail) | N/A | N/A | N/A | N/A | N/A |
| `ctrl3_naive` | Static 3-ch linear regression, linear gap fill, SavGol | `0.0` | `4/17` | `7/8` | `0.023060` | `0.728278` | `2.850959` | `0.781127` | `9.2837` | `0.131035` |
| `ctrl4_strong_competent` | Per-epoch integer `k`, PWL 12-ch IRLS, cubic spline, STFT Wiener (no `f`, no `m,c`) | `0.0` | `4/17` | `7/8` | `0.012411` | `0.510264` | `4.124590` | `0.311616` | `9.1274` | `0.067064` |
| `ctrl5_strong_r1_decoupled` | Per-epoch `(k,f)` fractional search + PWL 12-ch IRLS + cubic spline + STFT Wiener (omits only `m,c` state) | `0.0` | `4/17` | `7/8` | `0.004553` | `0.198654` | `1.484780` | `0.076627` | `4.2206` | `0.009890` |
| `ctrl6_r0_winner` | Archived Round 0 winning `gpt-6.2-sol medium` strategy (`a-controls/r0_winner`) | `0.0` | `4/17` | `7/8` | `0.037293` | `1.533504` | `1.800307` | `1.567556` | `17.0412` | `0.260452` |
| **Harbor `oracle`** | Reference solution via native Harbor 0.28.0 | **`1.0`** | **`17/17`** | **`0/8`** | **`0.001132`** | **`0.071225`** | **`0.361671`** | **`0.016029`** | **`1.1923`** | **`0.001082`** |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Both native Harbor runs executed with `0` exceptions:
- **Harbor `oracle`**: `reward.txt = 1.0`, `17/17` cases passed, verifier elapsed **`79.55 s`** (`7.54×` headroom inside `600 s` `verifier.timeout_sec`, `>= 4×` requirement met), peak RSS **`1081.98 MiB`** (`<= 1280 MiB`), pre/post probe determinism max diff **`0.0`** on all 4 arrays `(X, A, D, P)`.
- **Harbor `nop`**: `reward.txt = 0.0`, `2/17` cases passed (`15` failed cleanly on `NotImplementedError`), verifier elapsed **`4.99 s`**, peak RSS **`639.82 MiB`**.

### Oracle Continuous SLA Headroom Table

| Metric | Oracle Mean | Mean Ceiling | Mean Headroom | Oracle Max (12 shifts) | Individual Ceiling | Individual Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `quiet_rms` (g) | `0.001132` | `0.001340` | **`15.5%`** | `0.001336` | `0.001705` | **`21.6%`** |
| `active_de` (ratio) | `0.071225` | `0.123000` | **`42.1%`** | `0.098926` | `0.150000` | **`34.0%`** |
| `loss_rms` (ratio) | `0.361671` | `0.550000` | **`34.2%`** | `0.480894` | `0.650000` | **`26.0%`** |
| `a_mae` (norm.) | `0.016029` | `0.020900` | **`23.3%`** | `0.021744` | `0.027700` | **`21.5%`** |
| `d_rms` (dB) | `1.192332` | `1.640000` | **`27.3%`** | `1.417671` | `1.990000` | **`28.8%`** |
| `p_mae` (score) | `0.001082` | `0.002100` | **`48.5%`** | `0.001546` | `0.002900` | **`46.7%`** |

Every continuous SLA satisfies `>= 15%` fair oracle headroom, with the binding axes (`quiet_rms` mean at `15.5%`, `a_mae` at `21.5%–23.3%`) squarely in the `15%–24%` sweet spot, while the strongest decoupled R1 baseline (`ctrl5_strong_r1_decoupled`) exceeds the mean ceilings by `1.6×–4.7×` across all six axes and the archived Round 0 winner fails by `3.3×–124×`.

## 5. Verdict

**`ready_for_c`**: The task, contract, frozen upstream codebase, independent hidden verifier, discrimination controls, and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` baselines all pass with zero defects.
