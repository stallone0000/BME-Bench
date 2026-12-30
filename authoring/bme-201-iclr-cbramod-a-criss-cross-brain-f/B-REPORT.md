# Role B Blind Independent Verification Report — `bme-201-iclr-cbramod-a-criss-cross-brain-f`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, unit-tested, and froze the entire hidden verifier (`tests/b_crlb.py`, `tests/b_suite.py`, `tests/b_grader.py`, `tests/test.sh`) strictly from agent-visible public files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/` or any prior Role A verifier scripts.
- **Public Handoff Integrity**: All 8 SHA-256 checksums in `PUBLIC-HANDOFF.md` verified byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, or internal path leaks across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. `tests/NOTICE` preserved untouched.
- **Container Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Verified authentic upstream neural-signal transformer architecture (`PatchEmbedding` with 3× Conv2d+GroupNorm+GELU + rFFT spectral projection + depthwise Conv2d positional encoding; criss-cross spatial `self_attn_s` and temporal `self_attn_t` `TransformerEncoderLayer`; `ArrayModel`) coupled to a causal multi-trigger differential EEG phantom inverse problem with rank-1 3D cortical dipoles, common-average reference (CAR), bilinear spatial contact-impedance loading, decaying ocular/muscle relaxation memory, correlated readout line noise, and whole-line telemetry faults.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- `tests/b_crlb.py`: Exact block-arrow / Schur-complement computation of the prefix Cramér–Rao local noise scale `||L'_r J^+||_F` across triggers `0..e` for all 5 nominal readouts (`missing_voltage`, `fast_changes`, `source_components`, `nuisance_separation`, `clean_neural_telemetry`). Verified against central finite-difference dense `np.linalg.pinv(J)` to `1.30e-10` relative error.
- `tests/b_suite.py`: Independent 3D spherical dipole head-phantom generator (CAR-referenced leadfields, shared waveform template pools, frontal ocular & lateral/occipital muscle fields + decaying relaxation tails, rotating SPD line covariances, abruptly jumping orthonormal zero-mean contact modes, adversarial crosstalk/burst/colored line faults) and independent float32-autograd / float64-contraction reference differentiator.
- `tests/b_grader.py` & `tests/test.sh`: Harbor 0.28.0 main-container grader (`timeout 580s`, `trap cleanup EXIT`, `torch.set_num_threads(1)`) enforcing **8 distinct verification families (92 total hidden checks)**:
  1. `integrity_and_anti_bypass` (5 cases): Exact SHA-256 of `bench.py` and protected prefixes of `stripes.py` & `instrument.py` up through `    # EXTENSION\n`; live weight-perturbation sensitivity test on `self_attn_s`, `self_attn_t`, `proj_in`, `spectral_proj`, `positional_encoding` proving execution genuinely runs through the upstream PyTorch operators; input/parameter immutability, frozen `eval()` mode, and single Torch thread verification.
  2. `calibration_standalone_and_edge` (4 cases): Standalone `pullback` and `transfer` without `model.frame` at `C=12, P=3, M=24, D=30` with an explicitly zeroed unmasked patch (testing exact zero-spectrum `rfft` magnitude derivative), masked-only basis zero-transfer check (`<= 3e-5`), and `M=1` / all-unmasked / nominal frame-invariance boundary test.
  3. `regime_synchronous_drives` (10 cases = 2 sessions × 5 triggers): Strongly correlated replay drives (`w_corr = 0.86–0.88`), shared cortical waveforms, neural-nuisance correlation (`0.52–0.55`).
  4. `regime_contact_dropout` (10 cases): Large abruptly jumping contact loading (`max |h_e| ∈ [0.27, 0.31] <= 0.32`), `L_e = 7–8` spatial modes, 35%–36% masked patch dropout, strong bilinear contact coupling on `B X_e + O U_e + TAIL V_{e-1}`.
  5. `regime_ocular_memory` (10 cases): High relaxation decay (`ρ_e ∈ [0.89, 0.93]`), strong `TAIL` fields (`2.35–2.45×`), persistent nuisance drives coupling triggers `0..e`.
  6. `regime_crowded_fast_transients` (10 cases): Maximum crowding (`G = 152–156, S = 20–21, H = 7–8, R = 6, M_e = 37–38`, tightest margin `M_e - R - S - H = 3`), fast biphasic/high-frequency spike transients on masked patches.
  7. `regime_correlated_line_interference` (10 cases): Severely ill-conditioned rotating line noise covariance (`cond(Σ_e) ∈ [185, 236] <= 241`) with `R = 6–7` adversarial corrupt lines per trigger.
  8. `determinism_global_slas_and_budget` (33 cases): Full 5-trigger session determinism replay on a fresh instrument (`rel_diff <= 1e-6` on all 4 tensors per trigger), 5 global 50-trigger arithmetic mean SLAs (`<= 1.22`), 25 per-regime 10-trigger max SLAs (`<= 1.255`), peak process RSS budget (`<= 3072 MiB`), and runtime guard (`<= 570 s`).

## 3. Discrimination Control Matrix & Blind Reference Verification

All 4 independent Role B wrong controls (plus 3 archived Round-0 / Role A controls including the Round-0 winning strategy `r0_winner`) were evaluated against the frozen hidden verifier inside fresh CPU-throttled (`--cpus=2`) Docker containers:

| Variant | Origin | Pass / Total | Reward | Global Mean Ratios (limit `<= 1.22`) | Worst Regime Max (limit `<= 1.255`) | Primary Failure Modes |
|---|---|---:|---:|---|---|---|
| **`blind_ref` (Independent VarPro-MLE)** | Role B (blind) | **92 / 92** | **1.0** | `1.0003–1.0019` | `1.0275` | None (100% pass, `0.00e+00` determinism) |
| **Control 1: `nop`** | Role B | 5 / 89 | **0.0** | N/A | N/A | `NotImplementedError` across all calibration & replay families |
| **Control 2: `bypass`** | Role B | 7 / 92 | **0.0** | `15.72–131.13` | `232.07` | Fails weight-perturbation anti-bypass, standalone calibration, all 5 regimes |
| **Control 3: `decoupled`** | Role B | 22 / 92 | **0.0** | `229.52–586.43` | `3517.96` | Ignores contact loading, ocular tail, `Σ_e`, and prefix coupling |
| **Control 4: `strong_seq`** (GLS + contact ALS + RLS `W` + plug-in `Vhat_{e-1}`) | Role B | 28 / 92 | **0.0** | `2.38–4.04` | `63.04` (ocular), `3.10` (contact), `2.96` (corr), `2.08` (crowded), `1.73` (sync) | Bug-free strong classical sequential solver fails ALL 5 regimes & ALL 5 global means due to plug-in `Vhat_{e-1}` & lack of full joint prefix coupling |
| **Archived `r0_winner`** (Round-0 winning strategy) | Round 0 archive | 22 / 92 | **0.0** | `140.79–231.70` | `603.21` | Fails ALL 5 regimes (`e >= 1`) and all global/regime SLAs |
| **Archived `short_memory`** | Role A archive | 42 / 92 | **0.0** | `12.37–14.70` | `62.73` | Truncated prefix memory fails ALL 5 regimes |
| **Archived `strong_competent_baseline`** (Prefix OLS without `Σ_e` whitening) | Role A archive | 68 / 92 | **0.0** | `1.1281–1.2139` | `1.6714` (corr), `1.2936` (crowded), `1.2861` (sync), `1.2803` (ocular) | Fails 4 of 5 regimes (`> 1.255`) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` (offline, `cpus=2`, `memory_mb=4096`, `gpus=0`):

| Harbor Run | Reward | Exceptions | Pass / Total | Verify Elapsed | Timeout Margin (`600s`) | Peak RSS (limit `3072 MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **`1.0`** | `0` | **92 / 92** | **`64.31 s`** (job total `79 s`) | **`9.3×`** (`>= 4×`) | **`1332.49 MiB`** (`43.4%`) |
| **`nop`** | **`0.0`** | `0` | 5 / 89 | `27.65 s` (job total `43 s`) | — | `1288.73 MiB` |

### Oracle Continuous SLA Headroom Table (Harbor `oracle` Run)

| Readout | Global 50-Trigger Mean | Limit | Mean Headroom | Worst Regime Max (Regime) | Limit | Max Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `missing_voltage` | `1.00160` | `1.220` | **17.90%** | `1.02119` (`ocular_memory`) | `1.255` | **18.63%** |
| `fast_changes` | `1.00066` | `1.220` | **17.98%** | `1.02753` (`correlated_line_interference`) | `1.255` | **18.13%** |
| `source_components` | `1.00187` | `1.220` | **17.88%** | `1.02081` (`ocular_memory`) | `1.255` | **18.66%** |
| `nuisance_separation` | `1.00030` | `1.220` | **18.01%** | `1.02595` (`ocular_memory`) | `1.255` | **18.25%** |
| `clean_neural_telemetry` | `1.00132` | `1.220` | **17.92%** | `1.01589` (`contact_dropout`) | `1.255` | **19.05%** |

Every single continuous SLA sits squarely in the ideal **17.9%–19.1%** oracle headroom band (well inside the `15%–24%` sweet spot), while both our independent `strong_seq` baseline and Role A's archived `strong_competent_baseline` and `r0_winner` decisively fail `0.0`.

## 5. Verdict
`ready_for_c` — All blind independence, anonymity, authenticity, discrimination, Harbor double-baseline, timeout-margin, RSS, and headroom requirements are fully satisfied.
