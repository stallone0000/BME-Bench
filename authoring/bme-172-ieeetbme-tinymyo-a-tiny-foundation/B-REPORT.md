# Role B Blind Independent Grader & Verification Report (`bme-172-ieeetbme-tinymyo-a-tiny-foundation`)

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified SHA-256 checksums of all 9 public files (`instruction.md`, `task.toml`, `environment/*`) against `PUBLIC-HANDOFF.md` and scanned all filenames and UTF-8 contents. Zero paper title, author, venue, DOI, arXiv, GitHub, username, hostname, internal path, or mirror leaks found.
- **Container & Base Image Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets deterministic single-thread math defaults (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), and copies only clean public files into `/workspace/`.
- **Real-BME-Systems Authenticity**: Verified `environment/receiver.py` contains the genuine upstream 40,820-parameter RoPE multichannel masked EMG transformer (`RotaryPositionalEmbeddings`, `PatchEmbedWaveformKeepChans`, `PatchingModule`, `RotarySelfAttentionBlock`, `RotaryTransformerBlock`, `PatchReconstructionHead`, `Receiver`) loaded with real pretrained float32 weights (`environment/params`) via `device.load_device(Receiver)`. The task requires joint nonlinear Bayesian MAP recovery of 5 stochastic forearm muscle drives + 2 nuisance traces (movement + 50/60 Hz mains pickup) across 12–16 electrodes under contact blanking, all-channel radio blackouts, delayed MIMO volume conduction, and a nonlinear companion telemetry stream `self.telemetry(U, case)` within a strict 256 patch-embedded window budget.
- **Contract Clarity**: `environment/CONTRACT.md` specifies exact tensor shapes/dtypes, AR(2) zero-initial dynamics, 5-tap MIMO transfer (`device.electrodes`), float32 companion stream definition, DFT PSD (`P`) and patch RMS (`E`) formulas, redundancy factor `q = 9/(n-5)`, binary pooled + per-regime thresholds, physical bounds (`<= 2 mV`, `raw_rms <= 1.25`, exact zero padded slots), determinism, and resource limits (`<= 3 GiB`, `600 s`, 2 single-thread workers).

## 2. Independent Hidden Verifier Architecture (`tests/test.sh` + `tests/verify.py`)
Designed and implemented independently from `CONTRACT.md` (with no separate `tests/Dockerfile`, executing natively inside Harbor's main container under `--network=none` and `trap cleanup EXIT`):

- **16 Verification Families (`72` Mandatory Checks, `96` Hidden Windows)**:
  - `F0_integrity_and_antibypass` (4 checks): Exact SHA-256 verification of `/workspace/device.py`, `/workspace/params`, and the frozen 586-line prefix of `/workspace/receiver.py` up through `    # Receiver extension\n`; bytecode identity check of `__post_init__`, `prepare_tokens`, `forward`, and `telemetry` against a pristine reference class compiled strictly from the verified prefix; eval mode, `requires_grad == False`, and no instance method overrides.
  - `F01`–`F12` (12 distinct hidden physical regimes × 8 windows = 96 windows, 5 axes per regime = 60 checks):
    1. `R01_nominal_mid_blackout` (`n=14`, `q=1.000`, DCT bank, mid-window 2-patch all-channel radio blackout `p=4,5`, 50 Hz mains).
    2. `R02_sparse_array_crosstalk` (`n=12`, `q=1.286`, rotated passband bank, minimal 12-electrode coverage + broad spatial crosstalk, blackout `p=4`).
    3. `R03_dense_long_blackout` (`n=16`, `q=0.818`, localized wavelet passband bank, tightest `0.818×` regime limits, 2-patch consecutive blackout `p=4,5` + isolated drops).
    4. `R04_boundary_blackouts` (`n=14`, `q=1.000`, rotated DCT bank, window-edge all-channel blackouts `p=0,9` + 60 Hz mains, testing AR(2) zero-init and zero-lookahead edges).
    5. `R05_persistent_contact_outage` (`n=15`, `q=0.900`, rotated DCT bank, 3 channels with 6-patch persistent contact blanking `blank=True` + blackout `p=5`).
    6. `R06_heavy_motion_artifact` (`n=14`, `q=1.000`, DCT bank, strong low-frequency movement pickup + spatial gradient + multi-tap coupling).
    7. `R07_severe_mains_60hz` (`n=13`, `q=1.125`, rotated DCT bank, strong high-Q 60 Hz powerline interference inside the 20–450 Hz scoring band).
    8. `R08_rapid_recruitment_bursts` (`n=15`, `q=0.900`, rotated DCT bank, sharp non-stationary recruitment bursts during 2-patch blackout `p=4,5`).
    9. `R09_broadband_low_damping` (`n=16`, `q=0.818`, rotated passband bank, fast-twitch broadband 85–255 Hz lower-damping EMG + 5-tap propagation delays `max_delay=4`).
    10. `R10_heterogeneous_impedance` (`n=13`, `q=1.125`, DCT bank, 3.4× per-channel readout noise SD mismatch `0.022–0.074 mV` + split blackouts `p=2,7`).
    11. `R11_high_raw_noise_tight_link` (`n=14`, `q=1.000`, rotated DCT bank, elevated raw readout noise `0.050–0.068 mV` paired with precise companion telemetry `tau=0.00056`).
    12. `R12_compound_adversarial_stress` (`n=12`, `q=1.286`, rotated passband bank, minimal 12-channel array + persistent contact blanking + 2-patch blackout + 5-tap propagation + strong motion/mains + heterogeneous noise).
    - Every regime also plants statistically valid exact delivered `0.0` readings on kept samples (`|U| < 0.25 sd`) to enforce `case['keep']` semantics.
  - `F13_pooled_slas` (5 checks): Arithmetic means across all 96 windows for `lost <= 0.070`, `recv <= 0.058`, `spec <= 0.052`, `act <= 0.0248`, `comp <= 0.625`.
  - `F14_physical_and_budget_invariants` (1 aggregate check covering all 96 windows): Per-window return contract (`cpu`, `float64`, `(200, 7)`, finite), zero padded slots in `U_hat`/`X_hat`, `max(|U_hat|, |X_hat|) <= 2.0 mV`, `raw_rms <= 1.25`, forward-hook anti-bypass verification (`net_calls >= 1`, `1 <= embed_wins <= 256`, `proj_wins == embed_wins`, `blk0_wins == net_wins`, `head_wins <= embed_wins`, hooks intact), and bitwise parameter/buffer immutability.
  - `F15_determinism_independence_and_memory` (2 checks): Re-evaluation of `(R12, w0)` and `(R01, w0)` in reverse order inside a fresh isolated worker process (`max_abs_diff <= 1e-10`) and aggregate peak RSS across parent + 2 worker processes `<= 3072 MiB`.

## 3. Discrimination Control Matrix (`5` Independent Wrong Controls vs Native Harbor Oracle)
All wrong-control installers are stored privately under `authoring/bme-172-ieeetbme-tinymyo-a-tiny-foundation/b-controls/` and executed offline (`--network=none`, `--cpus=2`, `--memory=4g`, `--rm`).

| Candidate | Reward | Cases Passed | Failed Families | Pool Lost (`<=0.070`) | Pool Recv (`<=0.058`) | Pool Spec (`<=0.052`) | Pool Act (`<=0.0248`) | Pool Comp (`<=0.625`) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` (Harbor `nop`) | **0.0** | 5 / 72 | 15 / 16 | — | — | — | — | — | `NotImplementedError` on all 96 windows |
| `ctrl2_standalone_bypass` | **0.0** | 6 / 72 | 14 / 16 | 1.0452 | 1.2727 | 2.5279 | 1.0123 | 402.547 | Caught by anti-bypass hooks (`no_complete_device_eval`, `forward_bypass(net=0,blk0=1)`) + physical/SLA failures |
| `ctrl3_decoupled_linear` | **0.0** | 7 / 72 | 13 / 16 | 0.6602 | 0.1491 | 0.3903 | 0.2907 | 90.730 | Exact AR(2)+MIMO linear MAP + 1 telemetry call; passes hooks/physics, fails all 5 axes & 12 regimes |
| `ctrl4_strong_lbfgs` | **0.0** | 57 / 72 | 13 / 16 | 0.0655 | **0.0597** | 0.0247 | 0.0120 | **1.483** | Exact sparse banded-Cholesky whitening + full-MAP L-BFGS-B (240 evals); fails `pool_recv`, `pool_comp`, `R09_recv`, and all 12 regimes on `comp` |
| `ctrl5_strong_gncg` | **0.0** | 30 / 72 | 13 / 16 | **0.2193** | **0.0711** | **0.0644** | **0.0422** | **4.021** | Damped Gauss-Newton with H0-preconditioned Krylov CG (forward-AD JVP + reverse VJP, ~200 evals); fails all 5 pooled axes & 12 regimes |
| **Harbor `oracle`** | **1.0** | **72 / 72** | **0 / 16** | **0.0593** | **0.0442** | **0.0202** | **0.0099** | **0.503** | Zero exceptions, zero violations, bitwise deterministic |

## 4. Native Harbor 0.28.0 Double Baseline & Headroom Summary
- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `72/72` checks passed, verifier runtime `118.85 s` (`5.05×` margin under `verifier.timeout_sec = 600.0 s`), aggregate peak RSS `1698.7 MiB <= 3072 MiB`, patch-embedded windows `193–206 <= 256` (`+19.5%` budget headroom), peak `raw_rms = 1.0177 <= 1.25` (`+18.6%` headroom), peak `|U_hat|, |X_hat| = 1.1541 <= 2.0 mV`.
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `5/72` checks passed (67 failed), runtime `23 s`.

### Pooled SLA Headroom (`oracle`)
| Axis | Oracle Mean | Pool Limit | Headroom |
|---|---:|---:|---:|
| Lost waveform | 0.059266 | 0.0700 | **+15.33%** |
| Received waveform | 0.044239 | 0.0580 | **+23.73%** |
| Spectral power | 0.020155 | 0.0520 | **+61.24%** |
| Activation | 0.009917 | 0.0248 | **+60.01%** |
| Companion discrepancy | 0.503153 | 0.6250 | **+19.50%** |

### Per-Regime Summary (`oracle`, all 12 regimes pass all 5 axes)
| Regime | `n` | Lost (Headroom) | Recv (Headroom) | Spec (Headroom) | Act (Headroom) | Comp (Headroom) |
|---|---:|---:|---:|---:|---:|---:|
| `R01_nominal_mid_blackout` | 14 | 0.0638 (+29.8%) | 0.0433 (+43.4%) | 0.0212 (+69.0%) | 0.0110 (+66.6%) | 0.471 (+31.8%) |
| `R02_sparse_array_crosstalk` | 12 | 0.0630 (+46.2%) | 0.0503 (+48.8%) | 0.0233 (+73.6%) | 0.0108 (+74.5%) | 0.354 (+48.7%) |
| `R03_dense_long_blackout` | 16 | 0.0482 (+35.2%) | 0.0359 (+42.7%) | 0.0182 (+67.5%) | 0.0090 (+66.5%) | 0.597 (+13.5%) |
| `R04_boundary_blackouts` | 14 | 0.0571 (+37.2%) | 0.0376 (+50.8%) | 0.0154 (+77.5%) | 0.0080 (+75.9%) | 0.526 (+23.8%) |
| `R05_persistent_contact_outage` | 15 | 0.0490 (+40.1%) | 0.0387 (+43.8%) | 0.0152 (+75.3%) | 0.0080 (+73.0%) | 0.605 (+12.3%) |
| `R06_heavy_motion_artifact` | 14 | 0.0745 (+18.1%) | 0.0532 (+30.4%) | 0.0253 (+63.0%) | 0.0122 (+62.9%) | 0.599 (+13.2%) |
| `R07_severe_mains_60hz` | 13 | 0.0629 (+38.6%) | 0.0480 (+44.2%) | 0.0212 (+72.5%) | 0.0102 (+72.4%) | 0.453 (+34.3%) |
| `R08_rapid_recruitment_bursts` | 15 | 0.0606 (+26.0%) | 0.0396 (+42.5%) | 0.0192 (+68.9%) | 0.0101 (+66.0%) | 0.613 (+11.2%) |
| `R09_broadband_low_damping` | 16 | 0.0384 (+48.5%) | 0.0354 (+43.4%) | 0.0157 (+71.9%) | 0.0066 (+75.6%) | 0.444 (+35.6%) |
| `R10_heterogeneous_impedance` | 13 | 0.0544 (+46.9%) | 0.0447 (+48.0%) | 0.0173 (+77.6%) | 0.0091 (+75.6%) | 0.438 (+36.5%) |
| `R11_high_raw_noise_tight_link` | 14 | 0.0650 (+28.5%) | 0.0450 (+41.2%) | 0.0206 (+69.9%) | 0.0110 (+66.7%) | 0.592 (+14.2%) |
| `R12_compound_adversarial_stress` | 12 | 0.0742 (+36.6%) | 0.0592 (+39.9%) | 0.0292 (+66.8%) | 0.0130 (+69.5%) | 0.346 (+49.9%) |

## 5. Docker Hygiene
Temporary image `bmebench-b-bme-172-ieeetbme-tinymyo-a-tiny-foundation:verify` was removed after completing control runs (`docker rmi -f`), all containers ran with `--rm`, and `tests/__pycache__` was purged. Verdict: **`ready_for_c`**.
