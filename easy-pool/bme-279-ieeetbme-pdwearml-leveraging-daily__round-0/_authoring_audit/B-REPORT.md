# Role B Blind Verification Report — `bme-279-ieeetbme-pdwearml-leveraging-daily`

## 1. Pre-Check Audit (Strict Blind Independence)
- **Day-1 Anonymity & Provenance Leak Audit**: Audited `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` prior to inspecting `solution/`. Zero leaks of paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal storage paths, or mirror URLs. Upstream MIT license copyright notice is intact.
- **Dockerfile & Container Compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user (Harbor Codex compatible), and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Verified genuine biomedical wearable multi-activity wrist accelerometer signal separation integrated directly into upstream `utils_watch.py` (`featureExtract`) and `activity_combination_loader.py` (`ActivityCombLoader.merge_horizontal` + `reconstruct`), executed through immutable `kernels.py` (`FeatureExtractWithProcess1`) and `runner.py`.
- **Contract Clarity**: `CONTRACT.md` unambiguously defines the 3-activity triplet protocol (walking=9, chair rises=10, drinking=11), `N = 21 * fs` at `fs in {100, 200}` Hz, additive mixture physics, exact reference operator, exact windowed readout definitions (`E`, `Q`, `A`, `C`, `P`), and all pooled and per-regime acceptance limits.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Files under `tasks/bme-279-ieeetbme-pdwearml-leveraging-daily/tests/`:
- `test.sh` (executable Harbor main-container entrypoint; `mkdir -p /logs/verifier`, `trap cleanup EXIT`, crash-safe fallback writing `results.json` and `reward.txt`).
- `workloads.py` (deterministic hidden 16-regime physical workload generator + boundary cases, strictly obeying every physical assumption in `CONTRACT.md`, 50/50 sample-rate balance across `fs=100` and `fs=200` Hz, quantized to `0.001` m/s²).
- `verify.py` (fresh isolated verifier driving `/workspace/runner.py` as a single persistent Python process over binary stdin/stdout IPC, verifying exact vectorized readout equivalence `< 1e-14` against the scalar `CONTRACT.md` specification).

### 8 Hidden Verification Families (33 Mandatory Cases, 512 Hidden Triplets = 41,472 Windows)
1. **`integration_and_anti_bypass` (4 cases)**: `regular_files_only` (rejects symlinks), `immutable_harness_hashes` (SHA-256 byte-identity of `runner.py` and `kernels.py`), `both_modules_modified` (both `utils_watch.py` and `activity_combination_loader.py` changed from starter), `upstream_call_path_and_readonly` (traces `FeatureExtractWithProcess1` x3 -> `featureExtract` x3 with read-only arrays -> `merge_horizontal` x1 -> `reconstruct` x1).
2. **`physical_and_contract_invariants` (6 cases)**: `smoke_short_record`, `no_cross_call_state` (A -> B -> A invariance `<= 1e-12`), `cross_process_determinism` (`<= 1e-12`), `boundary_zero_variance_channel` (constant Z axis = 9.81 m/s²), `boundary_high_amp_spike_cap` (`||Y||_2 <= 2.0` under 1.24 m/s² tremor + 4.5 m/s² spikes), `boundary_pure_quiet_no_crash`.
3. **`individual_stress_vibration_and_spectral` (5 regimes, 160 triplets)**: `R01_nominal_mix`, `R02_crossing_vibration`, `R03_quiet_decoy_vibration`, `R04_close_axis_vibration`, `R07_band_edge_freq` (`C <= 0.0344`).
4. **`individual_stress_nonstationary_tremor` (4 regimes, 128 triplets)**: `R05_axis_deviation` (up to `19.5°` wander + ellipticity), `R06_wide_freq_wander` (up to `±0.58` Hz FM drift), `R10_weak_intermittent`, `R11_high_amp_dynamic` (up to `1.24` m/s² with sharp smooth ramps) (`C <= 0.0344`).
5. **`individual_stress_artifacts_and_noise` (3 regimes, 96 triplets)**: `R08_impulsive_damped` (heavy impacts + damped ringing in arbitrary directions), `R09_strong_voluntary` (vigorous movement harmonics & gravity tilt swings), `R12_high_noise_drift` (high broadband sensor noise `sigma=0.068-0.098` + drift) (`C <= 0.0344`).
6. **`combined_stress_regimes` (4 regimes, 128 triplets)**: `R13_comb_vib_wander`, `R14_comb_impulses_vol`, `R15_comb_weak_noise_decoy`, `R16_comb_full_stress` (`C <= 0.0365`).
7. **`pooled_sla_accuracy` (6 cases)**: Exact pooled `E <= 0.0494`, `Q <= 0.0157`, `A <= 0.0317`, `C <= 0.0250`, `P <= 0.0363`, plus `global_norm_cap_2.0`.
8. **`resource_and_memory_budget` (1 case)**: Combined peak RSS of verifier + persistent `runner.py` child `<= 3072 MiB` (3 GiB).

## 3. Independent Wrong-Control Discrimination Matrix (`b-controls/`)
All 5 private wrong controls (stored outside `tasks/` in `authoring/.../b-controls/`) were executed cleanly against `/tests/test.sh` in fresh containers (`--rm --cpus=2`) and **all 5 scored `0.0`**:

| Control | Description | Pass / Total | Regimes Failed | Pooled `E` (`<=0.0494`) | Pooled `Q` (`<=0.0157`) | Pooled `A` (`<=0.0317`) | Pooled `C` (`<=0.0250`) | Pooled `P` (`<=0.0363`) | Reward |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `ctrl1_nop` | Untouched starter workspace | 3 / 12 | aborted | — | — | — | — | — | **0.0** |
| `ctrl2_standalone_bypass` | Overwrites `runner.py` bypassing `utils_watch` & `ActivityCombLoader` | 7 / 33 | 16 / 16 | 0.2805 | 0.4026 | 0.1080 | 0.2226 | 0.2712 | **0.0** |
| `ctrl3_decoupled_per_activity` | Per-activity zero-phase BP + per-activity PCA + RMS gate | 12 / 33 | 16 / 16 | 0.2934 | 0.3658 | 0.0964 | 0.2095 | 0.2608 | **0.0** |
| `ctrl4_strong_competent_baseline` | Cross-activity geometric-mean PSD `f_hat` + normalized cov SVD `u_hat` + despiker + zero-phase NB + soft gate | 12 / 33 | 16 / 16 | 0.1447 | 0.1867 | 0.0552 | 0.1113 | 0.1350 | **0.0** |
| `ctrl5_overtone_oblique_baseline` | Strong classical overtone-band (7.5–15.5 Hz) SVD + oblique nulling + consensus `f_hat`/`u_hat` + despiker + soft gate | 28 / 33 | 4 / 16 (`R04,R13,R15,R16`) | 0.0372 | 0.0107 | **0.0425** | 0.0232 | 0.0270 | **0.0** |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `33 / 33` checks passed, **0 Harbor exceptions**, verifier runtime **`41.85 s`** (`verifier.timeout_sec = 600.0 s` -> **14.3x margin**, well above `>= 4x`), total peak RSS **`255.5 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `3 / 12` checks passed, **0 Harbor exceptions**, verifier runtime **`3.10 s`**.

### Oracle Quantitative Performance & Headroom Table
- **Minimum continuous SLA headroom across all 69 continuous SLAs (5 pooled + 64 per-regime)**: **`+17.5%`** (`R16_comb_full_stress: A+0.3Q = 0.0412 <= 0.0500`), strictly satisfying `>= 15%` fair oracle headroom on every continuous SLA.

| Pooled Metric | Oracle | Limit | Headroom |
| --- | ---: | ---: | ---: |
| `E` (vector error) | 0.02471 | 0.0494 | **+50.0%** |
| `Q` (quiet leakage) | 0.00929 | 0.0157 | **+40.8%** |
| `A` (active amplitude error) | 0.02475 | 0.0317 | **+21.9%** |
| `C` (periodicity error) | 0.01423 | 0.0250 | **+43.1%** |
| `P` (spectral error) | 0.01731 | 0.0363 | **+52.3%** |

| Regime | `E` (`<=0.0725`) | `A+0.3Q` (`<=0.0500`) | `C` (`<=0.0344/0.0365`) | `P` (`<=0.0500`) | Min Headroom | Status |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `R01_nominal_mix` | 0.0207 | 0.0201 | 0.0106 | 0.0142 | +59.8% | PASS |
| `R02_crossing_vibration` | 0.0193 | 0.0213 | 0.0105 | 0.0129 | +57.4% | PASS |
| `R03_quiet_decoy_vibration` | 0.0169 | 0.0194 | 0.0096 | 0.0115 | +61.1% | PASS |
| `R04_close_axis_vibration` | 0.0244 | 0.0352 | 0.0173 | 0.0190 | +29.6% | PASS |
| `R05_axis_deviation` | 0.0346 | 0.0389 | 0.0189 | 0.0213 | +22.2% | PASS |
| `R06_wide_freq_wander` | 0.0201 | 0.0213 | 0.0103 | 0.0126 | +57.4% | PASS |
| `R07_band_edge_freq` | 0.0210 | 0.0217 | 0.0113 | 0.0137 | +56.7% | PASS |
| `R08_impulsive_damped` | 0.0303 | 0.0298 | 0.0176 | 0.0237 | +40.4% | PASS |
| `R09_strong_voluntary` | 0.0202 | 0.0207 | 0.0110 | 0.0137 | +58.5% | PASS |
| `R10_weak_intermittent` | 0.0169 | 0.0191 | 0.0096 | 0.0109 | +61.8% | PASS |
| `R11_high_amp_dynamic` | 0.0379 | 0.0332 | 0.0184 | 0.0253 | +33.7% | PASS |
| `R12_high_noise_drift` | 0.0233 | 0.0223 | 0.0123 | 0.0164 | +55.4% | PASS |
| `R13_comb_vib_wander` | 0.0298 | 0.0376 | 0.0189 | 0.0217 | +24.7% | PASS |
| `R14_comb_impulses_vol` | 0.0268 | 0.0277 | 0.0150 | 0.0183 | +44.5% | PASS |
| `R15_comb_weak_noise_decoy` | 0.0213 | 0.0289 | 0.0146 | 0.0166 | +42.1% | PASS |
| `R16_comb_full_stress` | 0.0319 | 0.0412 | 0.0217 | 0.0250 | +17.5% | PASS |

## 5. Verdict
`ready_for_c`. Temporary verification image `bmebench-b-bme-279-ieeetbme-pdwearml-leveraging-daily:verify` has been removed and zero stray containers remain.
