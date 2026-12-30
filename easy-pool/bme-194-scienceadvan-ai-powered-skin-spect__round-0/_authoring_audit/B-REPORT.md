# Role B Independent Verification Report — `bme-194-scienceadvan-ai-powered-skin-spect`

## 1. Strict Blind Pre-Check & Authenticity Audit
- **Blind Protocol**: All hidden phantom generators (`tests/phantoms.py`), verifier logic (`tests/verify.py`), entrypoint (`tests/test.sh`), and calibration controls (`b-controls/`) were designed, implemented, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/` or prior test artifacts.
- **Day-1 Anonymity & Zero Provenance Leaks**: Automated scan across `instruction.md`, `task.toml`, `environment/**` (including `frozen.bin`), and `tests/**` confirmed **0** matches for paper title, author surnames, venue, DOI, arXiv, GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. All public file SHA-256 digests match `PUBLIC-HANDOFF.md`.
- **Docker / Environment Check**: `environment/Dockerfile` uses authorized base `bmebench-base-physics-robotics:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and runs cleanly offline on CPU.
- **Real-BME-Systems Authenticity**: Task operates directly inside the upstream DKFZ hyperspectral palm-imaging pipeline (`hsi.py`, `DataPath.py`, `run_parameter_images.py`, `imaging.py`, `frozen.bin` ResNeSt-14d encoder) and requires solving a coupled multi-physics optical inverse problem (subspace-constrained robust illumination recovery across 3 monitor strips + nonlinear Beer-Lambert unmixing through a wavelength- and field-varying 5-tap horizontal PSF under heteroscedastic detector noise, intermittent impulses, contiguous saturated channel blocks, ADC quantization/clipping, and strict physiological parameter bounds).
- **Contract Clarity**: `CONTRACT.md` is complete, unambiguous, and internally consistent.

## 2. Independent Hidden Verifier Design (`tests/`)
No `tests/Dockerfile` is used; Harbor 0.28.0 mounts `tests/` at `/tests/` inside the `main` container and runs `/tests/test.sh`. All 48 hidden scans are generated freshly inside a temporary directory (cleaned on exit) with fixed deterministic seeds (`BASE_SEED = 710400`) and evaluated offline with `python3 -IB /workspace/process.py`.

### Verification Families (86 Total Mandatory Checks)
1. **`integrity_and_anti_bypass` (4 checks)**:
   - Exact SHA-256 verification of immutable `/workspace/process.py`, `hsi.py`, `imaging.py`, `frozen.bin`.
   - Parsed AST comparison of `DataPath.py` (with `DataPath.estimate_gain` body removed) and `run_parameter_images.py` (with `ParameterImages.recover` body removed), plus non-stub verification.
   - Post-execution SHA-256 verification that all 192 generated input files (`scan.dat`, `white.dat`, `dark.dpic`, `optics.npz`) remain unmodified.
2. **`runtime_and_resource_budget` (2 checks)**:
   - Single `python3 -IB /workspace/process.py` invocation exits with status `0` within `420s`.
   - Peak RSS monitored via `/proc/<pid>/status` (`VmHWM`/`VmRSS`) + `resource.getrusage` stays `<= 3 GiB`.
3. **`output_validity_and_bounds` (1 check across all 48 scans)**:
   - Exact file byte sizes (`W*100*8`, `H*W*5*8`), 100% finite values, inclusive zero-tolerance bounds `0.4 <= G <= 2.5`, `0 <= P <= 1`, `0.1 <= P2 + P3 <= 1` everywhere (including outside the circular mask).
4. **`determinism_and_independence` (1 check)**:
   - Re-executes `process.py` on 2 scans (`R02` & `R12`) renamed (`sample-a0`, `sample-z9`) and reversed in order; requires `max_abs_diff <= 1e-6` against main run.
5. **12 Distinct Hidden Instrument & Tissue Regimes (`R01`–`R12`, 4 independent scans each = 48 scans, 72 checks)**:
   - `R01_nominal_coupled`: Baseline coupled multi-physics (smooth+step lamp drift, chromatic 5-tap PSF, vessels, patches, impulses, saturated blocks).
   - `R02_abrupt_lamp_steps`: Large abrupt lamp jumps (`step_amp=0.45`) + elevated uncorrelated column jitter.
   - `R03_heavy_witness_faults`: High monitor noise (`ref=0.0175`), 12% sparse gross errors, and non-overlapping single-strip transient glitches.
   - `R04_strong_chromatic_psf`: Strongly wavelength-dependent 5-tap PSF width & chromatic lateral shift across steep vessels.
   - `R05_asymmetric_field_psf`: Spatially varying asymmetric coma & chromatic centroid shift across scan columns.
   - `R06_dense_vessel_network`: High-density fine (`0.65–1.08 px`) steep/curved vessel ridges with deoxy dominance and `0.25*dHt` scattering coupling.
   - `R07_hypoxic_edematous_patches`: Multiple sharp compact oxygen-poor, water-rich lesions.
   - `R08_saturated_channel_blocks`: 7 large contiguous saturated (`1023`) spectral-spatial blocks targeting Hb Q-bands, deoxy 758 nm, and water 972 nm.
   - `R09_impulse_burst_noise`: 3.5% large positive/negative impulses + strongly heteroscedastic spectral-edge detector noise.
   - `R10_dark_low_snr_quantized`: High-attenuation, lower-white/lower-gain dark tissue stressing low-count quantization & nonlinearity.
   - `R11_bright_high_gain_clipping`: Pale/low-perfusion (`Ht` approaching `0.115`) tissue + high gain triggering natural NIR 1023 clipping and boundary constraints.
   - `R12_edge_mask_and_coupled_stress`: Off-center circular mask near sensor edges (testing replicate endpoint PSF padding) + simultaneous lamp steps, witness faults, coupled chromatic-field PSF, impulses, and large saturated blocks.
6. **`pooled_slas` (6 checks)**:
   - Arithmetic mean of all 12 regime averages evaluated against all 6 inclusive pooled limits from `CONTRACT.md`.

## 3. Discrimination Control Matrix (Private `b-controls/`)

| Control | Description | Checks Passed | Failed Checks / Families | Reward |
|---|---|---:|---|---:|
| **Control 1: `nop`** | Untouched starter workspace | 1 / 3 | `ast_datapath`, `ast_parameter_images` (unimplemented stubs) | **0.0** |
| **Control 2: `standalone-bypass`** | Replaces `process.py` bypassing upstream `DataPath`/`ParameterImages` | 0 / 3 | `immutable_hashes`, `ast_datapath`, `ast_parameter_images` | **0.0** |
| **Control 3: `decoupled-no-psf`** | Valid AST + robust witness IRLS gain + pixel-wise robust nonlinear Beer-Lambert ignoring PSF | 54 / 86 | **32 fails** across **11 regimes** (`R02`–`R12`) and **4 pooled metrics** (`spectrum` `-61.5%`, `loads` `-49.7%`, `detail` `-10.0%`, `response` `-116.0%`) | **0.0** |
| **Control 4: `strong-competent-baseline`** | Valid AST + bug-free full 2-stage solver: robust witness IRLS + spectral-median outlier/saturation masking + per-band Tikhonov 1D deconvolution of exact wavelength-dependent PSF + pixel-wise robust nonlinear Beer-Lambert Gauss-Newton + light spatial smoothing + constraint projection | 74 / 86 | **12 fails** across **4 regimes** (`R04`, `R05`, `R06`, `R12`) and **2 pooled metrics** (`spectrum` `0.00476 > 0.00440` `-8.2%`, `response` `0.01759 > 0.01385` `-27.0%`; max-regime `spectrum` `-51.4%`, `loads` `-31.5%`, `response` `-62.2%`) | **0.0** |
| **Control 5 (extra): `strong-coupled-avg-psf`** | Full coupled nonlinear L-BFGS-B solver approximating PSF with wavelength-averaged PSF (and naive L2-midpoint projection) | 6 / 8 | `output_validity_and_bounds` (zero-tolerance `Ht >= 0.1` boundary violation from float rounding) | **0.0** |
| **Independent Blind Oracle** | Role B's blind coupled nonlinear count-space Cauchy/Huber MAP solver + Huber-TV prior (built strictly from `CONTRACT.md`) | **86 / 86** | 0 fails (pooled headroom: `gain +24.3%`, `spectrum +16.3%`, `oxygen +25.3%`, `loads +29.0%`, `detail +18.0%`, `response +21.1%`) | **1.0** |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward = 1.0`, `86/86` passed, `0` Harbor exceptions.
  - Candidate driver runtime: `42.30s` (peak RSS `760.5 MiB <= 3072.0 MiB`).
  - Determinism / permutation check: `max_abs_diff = 0.000e+00` (bit-exact).
  - Total verifier runtime: `70.30s` vs `verifier.timeout_sec = 600.0s` (**`8.53× >= 4×`** timeout safety margin).
- **Harbor `nop`**: `reward = 0.0`, `1/3` passed (`ast_datapath` & `ast_parameter_images` fail), `0` Harbor exceptions, `18s` total runtime.

### Oracle Pooled & Max-Regime Headroom vs Strong Baseline & Contract Limits

| Metric | Contract Pooled Limit | Harbor Oracle Pooled | Oracle Pooled Headroom | Strong Baseline Pooled | Contract Regime Limit | Harbor Oracle Max-Regime (Worst Regime) | Oracle Max-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gain** | 0.00240 | 0.001792 | **+25.3%** | 0.001817 | 0.00360 | 0.002374 (`R03`) | **+34.0%** |
| **Spectrum** | 0.00440 | 0.003224 | **+26.7%** | 0.004761 (FAIL) | 0.00581 | 0.004752 (`R04`) | **+18.2%** |
| **Oxygen** | 0.02520 | 0.016293 | **+35.3%** | 0.020550 | 0.03340 | 0.021550 (`R11`) | **+35.5%** |
| **Loads** | 0.01295 | 0.007966 | **+38.5%** | 0.012790 | 0.01660 | 0.012036 (`R04`) | **+27.5%** |
| **Detail** | 0.02080 | 0.014057 | **+32.4%** | 0.018990 | 0.02670 | 0.017173 (`R04`) | **+35.7%** |
| **Response** | 0.01385 | 0.010191 | **+26.4%** | 0.017593 (FAIL) | 0.01990 | 0.015101 (`R04`) | **+24.1%** |

### Harbor Oracle Per-Regime Breakdown (4 Scans Averaged Per Regime)

| Regime | Gain | Spectrum | Oxygen | Loads | Detail | Response |
|---|---:|---:|---:|---:|---:|---:|
| `R01_nominal_coupled` | 0.00171 | 0.00256 | 0.01307 | 0.00650 | 0.01118 | 0.00744 |
| `R02_abrupt_lamp_steps` | 0.00169 | 0.00258 | 0.01564 | 0.00615 | 0.01258 | 0.00777 |
| `R03_heavy_witness_faults` | 0.00237 | 0.00316 | 0.01583 | 0.00739 | 0.01303 | 0.00994 |
| `R04_strong_chromatic_psf` | 0.00159 | 0.00475 | 0.01636 | 0.01204 | 0.01717 | 0.01510 |
| `R05_asymmetric_field_psf` | 0.00168 | 0.00348 | 0.01583 | 0.00848 | 0.01472 | 0.01096 |
| `R06_dense_vessel_network` | 0.00179 | 0.00367 | 0.01653 | 0.00983 | 0.01552 | 0.01097 |
| `R07_hypoxic_edematous_patches` | 0.00170 | 0.00263 | 0.01409 | 0.00645 | 0.01219 | 0.00862 |
| `R08_saturated_channel_blocks` | 0.00167 | 0.00290 | 0.01582 | 0.00709 | 0.01331 | 0.00914 |
| `R09_impulse_burst_noise` | 0.00182 | 0.00334 | 0.01632 | 0.00846 | 0.01416 | 0.01084 |
| `R10_dark_low_snr_quantized` | 0.00170 | 0.00259 | 0.01360 | 0.00697 | 0.01163 | 0.00738 |
| `R11_bright_high_gain_clipping` | 0.00165 | 0.00278 | 0.02155 | 0.00587 | 0.01622 | 0.00992 |
| `R12_edge_mask_and_coupled_stress` | 0.00213 | 0.00425 | 0.02088 | 0.01037 | 0.01697 | 0.01423 |

## 5. Verdict
`ready_for_c` — All strict blind checks, anti-bypass/integrity checks, discrimination controls (`4+` wrong controls failed `0.0`), independent blind oracle (`1.0`), and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` baselines pass cleanly with fair `>= 18.2%` headroom on every continuous SLA and `8.53×` verifier timeout margin.
