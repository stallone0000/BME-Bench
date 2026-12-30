# Role B Independent Blind Verification Report — `bme-168-miccai-tfusoperator-operator-learn`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict Blindness**: Designed, implemented, and froze `tests/test.sh` and `tests/verify.py`, and executed all independent wrong controls strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`) and `PUBLIC-HANDOFF.md` without inspecting `solution/`.
- **Provenance & Anonymity**: Verified all 15 public SHA-256 digests against `PUBLIC-HANDOFF.md`; grep scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper title, author, venue, DOI/arXiv/GitHub URL, local username, hostname, or private path leaks.
- **Container Contract**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64` and retains the default root user required by Harbor 0.28.0.
- **Authenticity**: Genuine biomedical physics & systems engineering task extending a real frozen 3D transcranial focused-ultrasound neural operator (`FieldModel`, `DualEncoder`, `CTEncoder`, `ConditioningModule`, `LatentProcessor`, `Decoder` + `bank.f32`) to perform 3D skull/focal ROI registration, carrier phase assembly, coupled multi-frequency magnitude-only array calibration under circular burst slips, linear electronic baselines, and adjacent impulsive corruptions, and 3D coherent field synthesis.
- **Contract Clarity**: All geometry conventions, tolerances (`2e-6`, `3e-6`, `5e-6`), physical bounds, acquisition noise/nuisance models, and scoring ceilings in `CONTRACT.md` are unambiguous and mutually consistent.
- **Tests Hygiene**: Removed three leftover unused Role-A placeholder files (`cases.py`, `frozen.json`, `grade.py`) from `tasks/bme-168-miccai-tfusoperator-operator-learn/tests/`, leaving only the independently authored `test.sh` and `verify.py`.

## 2. Independent Verifier Architecture (`tests/test.sh`, `tests/verify.py`)
1. **Static Integrity & Anti-Bypass (`static_integrity`, 13 checks)**:
   - Verifies exact SHA-256 of all 9 immutable supplied files (`bank.f32`, `bank.py`, `run.py`, `smoke.py`, `CONTRACT.md`, `models/__init__.py`, `models/conditioning.py`, `models/latent_processor.py`, `models/LICENSE`).
   - Verifies exact prefix bytes up to and including `    # Extension point\n` and `<= 4,000,000` byte cap on `models/encoder.py`, `models/model.py`, and `models/decoder.py`.
   - Verifies world-readability / directory traversability for `uid 65534` and absence of escaping symlinks.
   - Builds an isolated trusted reference `FieldModel` directly from verified immutable prefix bytes + `bank.f32` inside a root-only (`0700`) temp directory so any monkey-patching of the neural operator forward pass is caught via `K` (`<= 3e-6` MPa) across all 288 unseen phantoms.
2. **Isolated Unprivileged Execution**:
   - Locks `/tests` to `chmod 700` (root-only) and spawns the candidate worker as `uid=65534, gid=65534` via `python3 -I -c "import sys; sys.path.insert(0, '/workspace'); import run; run.worker()"` on CPU (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`).
   - Monitors worker RSS/HWM (`<= 3072 MiB`), enforces a `540 s` soft timeout budget inside the `600 s` Harbor verifier timeout, handles worker crashes cleanly without crashing the grader, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
3. **12 Adversarial Clinical/Physical Hidden Regimes (24 Phantoms Each = 288 Phantoms; 72 Regime Checks + 5 Pooled Checks)**:
   - `R01_nominal_hemispherical`: Standard 16-sector two-ring cap, trilayer skull CT, moderate delays/baselines (`P=300, B=64, Q=4, fs=0.0024`).
   - `R02_severe_delay_wrapping`: Extreme multi-cycle skull delays spanning up to `6.68 µs` (>1.6 cycles at 250 kHz, >3.3 cycles at 500 kHz).
   - `R03_bimodal_hemisphere_jump`: Split-hemisphere bimodal delay topology (`±2.9 µs` clusters, `~6.3 µs` jump) adversarial to local/graph unwrapping.
   - `R04_extreme_atten_hyperostosis`: Alternating thick hyperostotic bone (`ct` up to `0.92`) and thin temporal windows with `a ∈ [-0.61, 0.37]`.
   - `R05_extreme_baseline_drift`: Severe per-burst linear electronic baseline (`|u| ∈ [0.018, 0.030]`, `|r| ∈ [0.006, 0.010]`) causing negative readings.
   - `R06_adversarial_wrap_impulses`: Contract-max pilot impulse rate (`0.12`), strictly nonzero burst slips `h ∈ {1..6}`, extreme baselines, and adversarial burst outlier pairs concentrated on wraparound `(6, 0)` and ramp-mimicking boundaries `(0, 1)/(5, 6)`.
   - `R07_muted_apodized_channels`: 14% randomly muted sectors + variable apodization (`|w_s| ∈ [0.038, 1/16]`) + OAR-sparing muted held-out drives.
   - `R08_noisy_pilot_burst_critical`: High coarse noise (`ps = [0.013, 0.015, 0.016]` MPa, 11% impulses) forcing coarse-to-fine burst utilization.
   - `R09_freq_skewed_noise`: Strongly non-uniform band noise (`fs = [0.0015, 0.0024, 0.0034]` MPa, reversed on second half) testing inverse-variance band weighting.
   - `R10_high_precision_low_fs`: Low `fs = [0.0017, 0.0018, 0.0019]` MPa tightening regime ceilings by `0.72×` to expose systematic bias.
   - `R11_min_budget_P240_B48_Q2`: Exact lower-bound acquisition budget (`P=240, B=48, Q=2`).
   - `R12_max_scale_tilted_Q10`: Exact upper-bound scale (`P=360, B=80, Q=10`) with arbitrarily rotated 3D array geometry and 10 diverse clinical drives.
4. **Fresh Anti-Statefulness Check (`fresh_isolation`, 2 checks)** & **Resource Budget (`resource_budget`, 1 check)**:
   - Launches a second fresh `uid 65534` worker and replays 2 phantoms (`R12` then `R02`) in reverse order to verify zero cross-case state reliance.
   - Enforces peak RSS `<= 3072 MiB`.

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)
All wrong control scripts are stored privately under `authoring/bme-168-miccai-tfusoperator-operator-learn/b-controls/` (never inside `tasks/`).

| Control | Description | Reward | Checks Pass/Total | Pooled Delay RMS (ceil 0.00221) | Pooled Log-tx RMS (ceil 0.00580) | Pooled Rel Field (ceil 0.00518) | Pooled FWHM (ceil 0.00540) | Pooled Peak (ceil 0.00219) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **C1: `nop`** | Untouched starter workspace | **0.0** | 14 / 92 | N/A (`NotImplementedError`) | N/A | N/A | N/A | N/A |
| **C2: `standalone-bypass`** | Valid frames/compound, ignores frozen `FieldModel` `raw` (uses `ff` directly) | **0.0** | 14 / 93 | 1.69225 | 0.22420 | 0.86886 | 0.80406 | 0.69866 |
| **C3: `pilot-only`** | Exact `frames`/`carriers`/`compound`, multi-band spectral + unwrap + Huber-GN on pilots only (ignores bursts) | **0.0** | 25 / 93 | 0.03980 | 0.01958 | 0.01810 | 0.01948 | 0.00586 |
| **C4: `strong-competent-baseline`** | Exact `frames`/`carriers`/`compound`, multi-band pilot init + burst slip search `h∈{0..6}` + Huber-IRLS linear baseline + joint Huber-GN (without exact combinatorial adjacent-pair exclusion) | **0.0** | 25 / 93 | 0.03770 | 0.01628 | 0.01502 | 0.01600 | 0.00494 |
| **C5: `strong-exact-no-ramp`** | Exact `frames`/`carriers`/`compound`, multi-band pilot init + exact `7×7` combinatorial `(h, k)` slip & adjacent-pair exclusion + constant offset `u` projection (omitting linear ramp `r`) + joint GN | **0.0** | 25 / 93 | 0.03964 | 0.02223 | 0.01999 | 0.02080 | 0.00785 |

All 5 wrong controls (including two strong competent full baselines) fail cleanly (`reward = 0.0`), failing all 5 pooled ceilings and all 12 hidden regimes.

## 4. Native Harbor 0.28.0 Double Baseline Results
- **Harbor `oracle`**: `reward = 1.0`, `0` exceptions, `93/93` checks PASS, verifier runtime = **`26.481 s`** (`22.7×` below `600 s` timeout, well above `>= 4×` requirement), peak RSS = **`538.16 MiB`** (`<= 3072 MiB`), overall mean `fs = 0.002436 MPa`.
- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `14/92` checks PASS, verifier runtime = `8.653 s`.

### Oracle Pooled Scores & Headroom
| Metric | Oracle Value | Pooled Ceiling | Headroom |
|---|---:|---:|---:|
| Delay RMS (µs) | 0.001678 | 0.002210 | **+24.09%** |
| Log transmission RMS | 0.004542 | 0.005800 | **+21.69%** |
| Relative field error | 0.003915 | 0.005180 | **+24.41%** |
| Half-maximum loss | 0.003967 | 0.005400 | **+26.53%** |
| Relative peak error | 0.001539 | 0.002190 | **+29.71%** |

### Oracle Per-Regime Scores & Headroom (All 60 Regime SLAs Pass with `>= 19.3%` Headroom)
| Regime | Mean `fs` (MPa) | Delay RMS (hdr) | Log-tx RMS (hdr) | Rel Field (hdr) | FWHM Loss (hdr) | Rel Peak (hdr) |
|---|---:|---:|---:|---:|---:|---:|
| `R01_nominal_hemispherical` | 0.00240 | 0.00176 (+29.9%) | 0.00422 (+33.4%) | 0.00390 (+33.9%) | 0.00395 (+35.2%) | 0.00147 (+43.1%) |
| `R02_severe_delay_wrapping` | 0.00240 | 0.00160 (+36.2%) | 0.00464 (+26.7%) | 0.00388 (+34.3%) | 0.00366 (+39.8%) | 0.00164 (+36.6%) |
| `R03_bimodal_hemisphere_jump` | 0.00250 | 0.00166 (+36.4%) | 0.00479 (+27.4%) | 0.00394 (+35.9%) | 0.00364 (+42.6%) | 0.00145 (+46.3%) |
| `R04_extreme_atten_hyperostosis` | 0.00230 | 0.00153 (+36.4%) | 0.00437 (+28.1%) | 0.00317 (+44.0%) | 0.00342 (+41.4%) | 0.00136 (+44.9%) |
| `R05_extreme_baseline_drift` | 0.00240 | 0.00163 (+34.9%) | 0.00455 (+28.2%) | 0.00398 (+32.5%) | 0.00365 (+40.1%) | 0.00161 (+37.8%) |
| `R06_adversarial_wrap_impulses` | 0.00240 | 0.00162 (+35.5%) | 0.00464 (+26.8%) | 0.00398 (+32.6%) | 0.00355 (+41.6%) | 0.00180 (+30.2%) |
| `R07_muted_apodized_channels` | 0.00240 | 0.00202 (+19.3%) | 0.00506 (+20.1%) | 0.00462 (+21.8%) | 0.00474 (+22.1%) | 0.00169 (+34.5%) |
| `R08_noisy_pilot_burst_critical` | 0.00230 | 0.00152 (+36.8%) | 0.00447 (+26.4%) | 0.00382 (+32.4%) | 0.00394 (+32.5%) | 0.00160 (+35.5%) |
| `R09_freq_skewed_noise` | 0.00243 | 0.00151 (+40.4%) | 0.00407 (+36.6%) | 0.00349 (+41.7%) | 0.00363 (+41.2%) | 0.00124 (+52.6%) |
| `R10_high_precision_low_fs` | 0.00180 | 0.00126 (+32.9%) | 0.00331 (+30.4%) | 0.00295 (+33.3%) | 0.00309 (+32.3%) | 0.00115 (+40.5%) |
| `R11_min_budget_P240_B48_Q2` | 0.00300 | 0.00209 (+33.2%) | 0.00545 (+31.1%) | 0.00486 (+34.1%) | 0.00556 (+27.0%) | 0.00176 (+45.4%) |
| `R12_max_scale_tilted_Q10` | 0.00290 | 0.00194 (+36.1%) | 0.00493 (+35.6%) | 0.00439 (+38.5%) | 0.00479 (+34.9%) | 0.00171 (+45.3%) |

## 5. Verdict
**`ready_for_c`**: The task is authentic, leak-free, cleanly isolated, strongly discriminating against competent baselines, and passes native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` with `21.7%–29.7%` pooled headroom and `26.5 s` verify runtime. Temporary verification image `bmebench-b-bme-168-miccai-tfusoperator-operator-learn:verify` has been removed.
