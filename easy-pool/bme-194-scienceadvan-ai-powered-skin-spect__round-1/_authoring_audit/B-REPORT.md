# Role B Blind Independent Verifier Report — `bme-194-scienceadvan-ai-powered-skin-spect`

## 1. Pre-Check & Real-BME-Systems Audit
- **Strict Blind Independence**: The hidden verifier (`tests/test.sh` and `tests/grade.py`) was designed, calibrated, and frozen strictly from `instruction.md`, `task.toml`, `environment/**` (`CONTRACT.md`, `DataPath.py`, `hsi.py`, `imaging.py`, `process.py`, `run_parameter_images.py`, `smoke.py`, `frozen.bin`), and `PUBLIC-HANDOFF.md` without reading `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all public file SHA-256 hashes against `PUBLIC-HANDOFF.md` (12/12 exact match) and scanned all public and hidden test files for paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, and mirror URLs — **0 leaks**.
- **Container & Base Image Hygiene**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread BLAS/OMP/Torch environment variables, and leaves `tests/` without any separate `tests/Dockerfile`.
- **Real-BME-Systems Authenticity**: Authentic coupled biomedical-optics front-end inverse problem integrated directly into the real DKFZ TIVITA hyperspectral palm-imaging codebase (`hsi.py` big-endian `.dat`/`.dpic` decoders, `DataPath.py`, `run_parameter_images.py` computing `StO2`/`THI`/`TWI`, and `imaging.py` + `frozen.bin` frozen 100-band `resnest14d` superpixel encoder). `CONTRACT.md` is unambiguous and physically self-consistent.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Files**: `tests/test.sh` (executable wrapper with `trap cleanup EXIT`, 2-thread CPU hygiene, safe fallback reward/JSON emission) and `tests/grade.py` (deterministic self-contained generator, driver runner, integrity & physics invariant validator, and exact `CONTRACT.md` scorer).
- **Fresh Isolated Verification**: On each run, `grade.py` freshly synthesizes all **72 independent paired line-scan hyperspectral samples** (6 regimes × 12 pairs, `H in [32, 36]`, `W in [36, 40]`, 100 wavelengths 500–1000 nm) into a randomized temporary directory in shuffled folder order (`sample-000`..`sample-071`), hashes all input files before and after execution, and executes `python3 -IB /workspace/process.py` in isolated subprocesses.
- **Verification Families (11 families, 60 mandatory cases)**:
  1. `integrity` (12 cases): pre/post SHA-256 byte hashes of `process.py`, `hsi.py`, `imaging.py`, `frozen.bin`; AST structural equality of `DataPath.py` and `run_parameter_images.py` outside `DataPath.estimate_gain` and `ParameterImages.recover` plus non-trivial body checks; input immutability SHA-256 across full and reversed runs.
  2. `execution_and_resources` (4 cases): exit code 0, timeouts (`420s` full 72-sample run, `90s` 2-sample reversed run), and per-process peak RSS `<= 3 GiB` (measured via `/proc/<pid>/status` `VmHWM` and `os.wait4` `ru_maxrss`).
  3. `invariance_and_determinism` (1 case): 2 samples from distinct regimes (Regimes 1 and 4) re-executed in a separate process in reversed alphabetical order with new folder names; every output entry in `gain` and `coeff` must agree within `1e-6` absolute tolerance.
  4. `hard_constraints` (1 case covering all 72 samples): exact byte sizes (`W*100*8` and `2*H*W*5*8` `<f8`), all finite, `G in [0.4, 2.5]`, `P in [0, 1]`, `Ht = P2+P3 in [0.1, 1]` everywhere (including outside `mask`), and at every pixel `|Δ0|, |Δ1|, |Δ4|, |Δ2+Δ3|, Δ2, -Δ3 <= 1e-7`.
  5. **6 Adversarial Physical Regimes** (36 local cases, 6 metrics × 6 regimes, 12 pairs each):
     - `regime_0_nominal_coupled`: balanced nominal coupled acquisition (physically authentic 500–1000 nm HbO2/Hb/water/scattering/attenuation basis, immediate scan-back `t0 in [0.02, 0.42]`, `t1 in [0.58, 0.98]`, chromatic 5-tap PSF, moderate persistence, smooth+step illumination & pickoff bias, fine vessels, compact patches, localized deoxygenation peaks).
     - `regime_1_high_persistence_turnaround`: heavy wavelength-dependent detector persistence (`retention` up to `0.62`, `turn` in `[0.82, 0.95]`), tighter turnaround gap (`t0` up to `0.44`, `t1` down to `0.56`), and deoxygenation peaks concentrated near turnaround.
     - `regime_2_abrupt_motion_tracker_bias`: large return displacements (`d` smooth + jitter + 2 abrupt slips of `~1.25 px`), high `track_sd = 0.40`, and 2 contiguous biased tracker blocks (`±1.8 px` over 5–9 columns) over dense fine vessels.
     - `regime_3_chromatic_psf_fine_vessels`: strong chromatic asymmetric 5-tap `psf` and `back_psf` (`psf_sig = 0.72`, `asym = 0.26`, `chrom = 0.42`) over dense thin overlapping vessels (`0.75–1.25 px`), compact patches, and 4 localized oxygen-transfer peaks.
     - `regime_4_lamp_steps_witness_faults`: large abrupt illumination steps (3 steps, `±0.12`), strong pickoff colour bias `b[x]` (2 steps, `±0.11`), elevated witness spike rate (`2.2%`), and 3 transient single-strip monitor block faults (6–12 columns each).
     - `regime_5_readout_defects_low_snr`: elevated read noise (`sd_base = 4.75` on `white ~ 820`), frequent signed readout impulses (`1.4%`), 4 contiguous channel defect blocks forced to `1023` (6–12 bands × 3–7 columns × 3–7 rows), and high spatially heterogeneous deoxygenation.
  6. `pooled_sla` (6 cases): arithmetic mean of the 6 regime means checked against all 6 `CONTRACT.md` pooled maxima.

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed cleanly via `harbor run -e docker` with `0` Harbor exceptions:
- **`oracle`**: `reward = 1.0`, `60/60` cases passed, total verifier runtime **`89.21 s`** (`generation = 0.793 s`, `full_run = 35.068 s`, `rev_run = 1.259 s`, `scoring = 52.086 s`; total Harbor job wall time `104 s`), peak RSS **`258.64 MiB`** (`8.4%` of `3072 MiB` budget). `verifier.timeout_sec = 600.0 s` provides **`6.7×`** margin over oracle verify time (`>= 4×`).
- **`nop`**: `reward = 0.0`, `4/7` passed (`3` failed: AST non-trivial body checks on `DataPath.estimate_gain` and `ParameterImages.recover` + skipped run), total Harbor job wall time `17 s`.

### Oracle Pooled & Worst-Regime Headroom Table
| Metric | Oracle Pooled | Pooled Max | Pooled Headroom | Worst Regime | Local Max | Worst Local Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **Gain** | `0.000753` | `0.00090` | **+16.3%** | `0.00079` (R1/R5) | `0.00100` | **+21.0%** |
| **Spectrum** | `0.002584` | `0.00367` | **+29.6%** | `0.00287` (R1) | `0.00565` | **+49.2%** |
| **Oxygen** | `0.011070` | `0.01865` | **+40.6%** | `0.01229` (R1) | `0.02245` | **+45.3%** |
| **Exchange** | `0.013472` | `0.02125` | **+36.6%** | `0.01514` (R5) | `0.02290` | **+33.9%** |
| **Detail** | `0.009546` | `0.01755` | **+45.6%** | `0.01043` (R1) | `0.02420` | **+56.9%** |
| **Response** | `0.008567` | `0.01110` | **+22.8%** | `0.00978` (R1) | `0.01735` | **+43.6%** |

Both binding continuous axes (`Gain`: `+16.3%`, `Response`: `+22.8%`) sit directly in the `15%–24%` sweet spot, and every pooled and per-regime SLA has `>= 16.3%` oracle headroom.

## 4. Independent Wrong-Control Discrimination Matrix
All 4 private wrong controls (stored in `authoring/bme-194-scienceadvan-ai-powered-skin-spect/b-controls/`) were executed inside Docker against the frozen `/tests/test.sh` and **all 4 failed (`reward = 0.0`)**:

| Control | Description | Reward | Cases Passed | Pooled Metrics (Gain / Spec / Oxy / Exch / Detail / Resp) | Failure Mode |
|---|---|---:|---:|---|---|
| **1. `nop`** | Untouched starter workspace | **0.0** | `4 / 7` | N/A | Fails AST non-trivial body checks for both entry points |
| **2. `standalone-bypass`** | Edits `process.py` to write dummy outputs bypassing `DataPath`/`ParameterImages` | **0.0** | `3 / 7` | N/A | Fails pre-execution SHA-256 hash on `process.py` + AST checks |
| **3. `decoupled-naive`** | Valid AST; witness-only gain (ignores `b[x]`), ignores persistence/PSF/motion, enforces `Ht` & `D>=0` | **0.0** | `18 / 60` | `0.06851 / 0.02751 / 0.10366 / 0.14560 / 0.06021 / 0.15295` | Fails all 36 local regime checks + all 6 pooled SLAs |
| **4. `strong-competent-baseline`** | Valid AST; bug-free 2-step classical solver (strip-median + Huber witness fusion, vertical-median spike/1023 inpainting, direct IIR un-persistence, `orth(basis)` `b[x]` projection, Tikhonov 1D PSF deconv, 1D stationary alignment w/ tracker prior, per-pixel WLS w/ exact `Ht` & `D>=0`) | **0.0** | `18 / 60` | `0.00235 / 0.02460 / 0.08527 / 0.12534 / 0.06664 / 0.09037` | Passes all 18 integrity/resource/invariance/hard-constraint checks; fails all 36 local regime checks and all 6 pooled SLAs (`2.6×`–`8.1×` over limits) |

## 5. Verdict
Task `bme-194-scienceadvan-ai-powered-skin-spect` passes all Role B blind verification, authenticity, anonymity, discrimination, and Harbor 0.28.0 baseline criteria: **`ready_for_c`**.
