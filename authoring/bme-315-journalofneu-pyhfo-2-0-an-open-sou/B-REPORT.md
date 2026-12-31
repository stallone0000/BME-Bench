# Role B Independent Verification Report — `bme-315-journalofneu-pyhfo-2-0-an-open-sou`

## 1. Blind Pre-Check, Repair Audit & Authenticity Verification
- **Strict Blind Independence**: Evaluated and updated the hidden verifier (`tests/test.sh`, `tests/evaluate.py`, `tests/synth_regimes.py`, `tests/verify_integration.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Role A Repair Verification (`utils_feature.py` / `compute_spectrum`)**:
  - Verified Role A restored `import math` in `environment/utils_feature.py` (`starter_sha256 = 42d00b303896ff34cc9372997891e2adc833bfb7f7018ef65c25ee8b76128864`, `prefix_len = 1686`, `prefix_sha256 = d949a7a7e85af6cc52db231ad7798a55b5169cfbb60fc45f83be08e6142ecc78`), matching `PUBLIC-HANDOFF.md` and `tests/verify_integration.py` to the exact byte.
  - Verified `environment/smoke.py` passes cleanly (`interface OK`) inside `bmebench-base-neuro-signal:arm64` including `utils_feature.compute_spectrum(a[0, 0], ps_FreqSeg=8)`.
  - Added an explicit runtime regression check inside `tests/verify_integration.py` (`probe_script`) invoking `utils_feature.compute_spectrum(raw1[0, 0], ps_FreqSeg=8)` on a read-only input slice and verifying shape `(8, 512)` and finiteness, ensuring the upstream helper remains intact and runnable on any submitted solution.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero matches for publication identifiers, author names, venues, DOIs, repository URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
- **Base Image & Runtime**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Confirmed authentic intracranial EEG HFO detection, multi-channel depth-contact spatial unmixing, artifact rejection (widespread bursts, focal sharp spike filter ringing, contact pops, decaying oscillatory ringing, broadband bursts, modulated line harmonics), spike-HFO co-occurrence classification, Gaussian support `[L, R)` recovery, and signed oscillatory waveform `v(t)` reconstruction integrated directly into the upstream detector/filter/feature codebase (`utils_detector.py`, `utils_feature.py`, `utils_filter.py`, `frontend.py`, `pipeline.py`).
- **Contract Clarity**: `CONTRACT.md` specifies exact editable boundaries, immutable files, acquisition pipeline, signal physics, output column schema/bounds, unrounded float64 metrics, and exact ceilings for pooled, 6 standard regimes, and 6 stress regimes.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-315-journalofneu-pyhfo-2-0-an-open-sou/tests/`)
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), enforces 2-thread BLAS/OMP/Torch env vars, `trap cleanup EXIT`, runs `/tests/evaluate.py`, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 19/19 mandatory checks pass, else `0.0`).
- `tests/verify_integration.py`: Verifies byte-identical SHA-256 of immutable files (`utils_filter.py`, `frontend.py`, `pipeline.py`), exact prefix byte-preservation + modified suffix + preserved AST signatures of `HFOThresholdDetector.resolve(self, raw, band)` and `utils_feature.review(features)`, zero dependency shadowing, read-only array handling, `dict` return contract, intact `utils_feature.compute_spectrum` runtime execution, `N=1` & `N=4` numerical boundary/edge-case stability, input sensitivity (anti-bypass), cross-process determinism (`atol=1e-12`), and zero workspace mutation across runs.
- `tests/synth_regimes.py`: Deterministic independent synthetic neurophysiology phantom generator running directly through `/workspace/frontend.py:acquire` across **12 regimes** (6 standard + 6 stress, total **8,640** retained clips; batch sizes `640`, `960`, and `1280`, all `<= 1920`). Covers realistic $1/f^\beta$ ($\beta \in [2.25, 2.35]$) intracranial LFP, slow drift, nonstationary broadband noise, 50/60 Hz harmonic combs, unknown depth-contact dipole & sloped common-mode spatial mixing, chirped Gaussian HFO packets (`105–445 Hz`, `8.2–22 ms`, `7–24 uV`), focal biphasic associated spikes, non-focal/off-center/slow background deflections, coexisting widespread bursts, and 6 artifact mechanisms (`A1` widespread bursts, `A2a` focal sharp spike ringing, `A2b` contact pop transients, `A3` decaying contact ringing, `A4` localized broadband noise bursts, `A5` modulated line-harmonic bursts).
- `tests/evaluate.py`: Invokes `/workspace/pipeline.py` in a fresh isolated subprocess per regime (`90 s` per-batch timeout, `3072 MiB` peak RSS monitor via `/proc/<pid>/status`, `600 s` total budget), enforces exact output schema and unrounded float64 ceilings from `CONTRACT.md` across **8 families** (`19` total checks).

### Hidden Families (8 Families, 19 Mandatory Checks)
1. `integration_and_contract` (6 checks): immutable files, editable prefixes/signatures, no dependency shadowing, read-only/edge/compute_spectrum/anti-bypass call graph, determinism & statelessness, total time budget.
2. `canonical_and_chirp_regimes` (2 checks): `std_01_canonical_ripple` (N=640), `std_02_fast_ripple_chirp` (N=640).
3. `spike_confounded_regimes` (2 checks): `std_03_spike_rich_zone` (N=640), `str_03_heavy_spike_confound` (N=640).
4. `spatial_widespread_regimes` (2 checks): `std_04_widespread_pickup` (N=640), `str_02_coexisting_widespread` (N=640).
5. `ringing_and_timing_regimes` (2 checks): `std_05_ringing_transients` (N=640), `str_05_extreme_chirp_timing` (N=640).
6. `line_harmonic_and_noise_regimes` (2 checks): `std_06_line_and_broadband` (N=960), `str_04_strong_line_harmonics` (N=640).
7. `low_snr_and_weak_dipole_regimes` (2 checks): `str_01_low_snr_nonstationary` (N=640), `str_06_weak_dipole_large_batch` (N=1280).
8. `pooled_aggregate_sla` (1 check): concatenated 8,640-clip pooled SLA across all 12 regimes.

## 3. Wrong-Control Discrimination Matrix (5 Independent Controls Re-Verified Post-Repair)
All private control workspaces (rebuilt against the repaired `environment/utils_feature.py` prefix) and logs are stored strictly under `authoring/bme-315-journalofneu-pyhfo-2-0-an-open-sou/b-controls/`.

| Control | Description | Reward | Pass / Fail | Pooled Miss (<=.282) | Pooled Art (<=.199) | Pooled Spk (<=.355) | Pooled Bnd (<=.154) | Pooled Src (<=.288) | Pooled BER | Failure Summary |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 4 / 15 | 1.0000 | 0.0000 | 0.7087 | 0.6612 | 1.0000 | 0.5000 | Fails editable check, sensitivity, all 12 regimes, pooled |
| `ctrl2_bypass` | Modified `pipeline.py` bypassing `resolve` | **0.0** | 3 / 16 | 0.5000 | 0.5000 | 0.5000 | 0.4133 | 1.0994 | 0.5000 | Fails immutable/editable/call-graph checks + all 12 regimes + pooled |
| `ctrl3_decoupled` | Single-channel (contact 0) classical Hilbert + bandpass | **0.0** | 6 / 13 | 0.2310 | 0.8520 | 0.3921 | 0.3377 | 0.6603 | 0.4934 | Passes all 6 integration checks; fails all 12 regimes + pooled on Art/Spk/Bnd/Src/BER |
| `ctrl4_strong_baseline` | Multi-channel per-clip ch2-OLS + FFT notch + Hilbert Gaussian + dipole/symmetry/impulse + focal spike | **0.0** | 6 / 13 | 0.2134 | 0.5799 | 0.2046 | 0.2330 | 0.4250 | 0.2240 | Passes all 6 integration checks + pooled Miss & Spk; fails all 12 regimes + pooled on Art/Bnd/Src/BER |
| `ctrl5_tuned_baseline` | Batch-adaptive ch2-OLS + batch comb notch + dipole-enhanced Hilbert + calibrated multi-feature logistic | **0.0** | 6 / 13 | 0.1972 | 0.4493 | 0.1559 | 0.1243 | 0.3116 | 0.1606 | Passes all 6 integration checks + pooled Miss/Spk/Bnd; fails all 12 regimes + pooled on Art, Src, and BER (10/12 regimes) |

Both strong classical multi-channel baselines (`ctrl4_strong_baseline` and `ctrl5_tuned_baseline`) pass all 6 integration/prefix/`compute_spectrum` checks and fail decisively (`reward = 0.0`) across all 12 regimes and pooled metrics on multiple competing axes (`artifact_score`, `source`, `ber`, and `boundary` for `ctrl4`).

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`** (`bme-315-journalofneu-pyhfo-2-0-a__LrbWesG`): `reward = 1.0`, `0` exceptions, `19/19` checks passed, verifier elapsed = **`32.014 s`** (`18.7×` headroom under `verifier.timeout_sec = 600.0 s`), max per-batch runtime = **`1.789 s`** (`50.3×` under `90 s`), peak RSS = **`332.8 MiB`** (`9.2×` under `3072 MiB`).
- **Harbor `nop`** (`bme-315-journalofneu-pyhfo-2-0-a__Vmxgpow`): `reward = 0.0`, `0` exceptions, `4/19` checks passed, verifier elapsed = **`42.295 s`**.

### Oracle Headroom Table (Pooled & Worst Per-Regime by Group)

| Scope | Metric | Oracle | Ceiling | Headroom | Status |
|---|---|---:|---:|---:|---|
| **Pooled (8,640 clips)** | Miss score | 0.2179 | 0.282 | **+22.7%** | PASS |
| **Pooled (8,640 clips)** | Artifact score | 0.1313 | 0.199 | **+34.0%** | PASS |
| **Pooled (8,640 clips)** | Spike score | 0.2735 | 0.355 | **+23.0%** | PASS |
| **Pooled (8,640 clips)** | Boundary error | 0.0682 | 0.154 | **+55.7%** | PASS |
| **Pooled (8,640 clips)** | Source error | 0.1446 | 0.288 | **+49.8%** | PASS |
| **Worst Standard (6 regimes)** | Miss score (`std_05`) | 0.2095 | 0.425 | **+50.7%** | PASS |
| **Worst Standard (6 regimes)** | Artifact score (`std_04`) | 0.1517 | 0.185 | **+18.0%** | PASS |
| **Worst Standard (6 regimes)** | Spike score (`std_03`) | 0.2906 | 0.347 | **+16.3%** | PASS |
| **Worst Standard (6 regimes)** | Boundary error (`std_05`) | 0.0605 | 0.164 | **+63.1%** | PASS |
| **Worst Standard (6 regimes)** | Source error (`std_05`) | 0.1144 | 0.314 | **+63.6%** | PASS |
| **Worst Standard (6 regimes)** | Balanced error rate (`std_05`) | 0.0375 | 0.122 | **+69.3%** | PASS |
| **Worst Stress (6 regimes)** | Miss score (`str_02`) | 0.3206 | 0.425 | **+24.6%** | PASS |
| **Worst Stress (6 regimes)** | Artifact score (`str_05`) | 0.1566 | 0.281 | **+44.3%** | PASS |
| **Worst Stress (6 regimes)** | Spike score (`str_02`) | 0.3425 | 0.519 | **+34.0%** | PASS |
| **Worst Stress (6 regimes)** | Boundary error (`str_02`) | 0.0966 | 0.199 | **+51.5%** | PASS |
| **Worst Stress (6 regimes)** | Source error (`str_03`) | 0.2235 | 0.362 | **+38.3%** | PASS |
| **Worst Stress (6 regimes)** | Balanced error rate (`str_02`) | 0.0625 | 0.122 | **+48.8%** | PASS |

### Per-Regime Oracle Breakdown

| Regime | Group | N | Miss | Art | Spike | Boundary | Source | BER | Runtime (s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `std_01_canonical_ripple` | standard | 640 | 0.0841 | 0.1415 | 0.2792 | 0.0487 | 0.1075 | 0.0172 | 1.208 | 215.5 |
| `std_02_fast_ripple_chirp` | standard | 640 | 0.1532 | 0.1467 | 0.2535 | 0.0515 | 0.1084 | 0.0250 | 0.965 | 218.8 |
| `std_03_spike_rich_zone` | standard | 640 | 0.1250 | 0.1069 | 0.2906 | 0.0534 | 0.1089 | 0.0156 | 0.713 | 215.1 |
| `std_04_widespread_pickup` | standard | 640 | 0.1570 | 0.1517 | 0.2667 | 0.0497 | 0.1066 | 0.0328 | 1.090 | 217.9 |
| `std_05_ringing_transients` | standard | 640 | 0.2095 | 0.1363 | 0.2634 | 0.0605 | 0.1144 | 0.0375 | 1.789 | 215.6 |
| `std_06_line_and_broadband` | standard | 960 | 0.1341 | 0.1223 | 0.2296 | 0.0441 | 0.1006 | 0.0187 | 1.429 | 274.7 |
| `str_01_low_snr_nonstationary` | stress | 640 | 0.2595 | 0.1523 | 0.2804 | 0.0934 | 0.2041 | 0.0516 | 1.514 | 216.3 |
| `str_02_coexisting_widespread` | stress | 640 | 0.3206 | 0.0871 | 0.3425 | 0.0966 | 0.2038 | 0.0625 | 0.870 | 218.0 |
| `str_03_heavy_spike_confound` | stress | 640 | 0.2298 | 0.1420 | 0.2733 | 0.0830 | 0.2235 | 0.0437 | 1.035 | 216.0 |
| `str_04_strong_line_harmonics` | stress | 640 | 0.2832 | 0.0888 | 0.2779 | 0.0628 | 0.1335 | 0.0578 | 1.520 | 216.2 |
| `str_05_extreme_chirp_timing` | stress | 640 | 0.2606 | 0.1566 | 0.2708 | 0.0891 | 0.1728 | 0.0563 | 1.360 | 216.3 |
| `str_06_weak_dipole_large_batch` | stress | 1280 | 0.2534 | 0.1271 | 0.2667 | 0.0829 | 0.1586 | 0.0539 | 1.279 | 332.8 |

## 5. Verdict
**`ready_for_c`**: Role A's `import math` repair in `environment/utils_feature.py` is verified end-to-end (including an explicit `compute_spectrum` runtime probe in `tests/verify_integration.py`). All integration/anti-bypass/determinism checks, 5/5 wrong controls (`0.0`), Harbor `oracle` (`1.0`, `0` exceptions, `>= 16.3%` headroom on every binding axis, `18.7×` timeout headroom), Harbor `nop` (`0.0`, `0` exceptions), Day-1 anonymity checks, and Docker hygiene checks passed cleanly.
