# Role B Blind Independent Verifier Report (`bme-181-ieeetbme-eegdm-learning-eeg-repres`)

## 1. Pre-Check & Strict Blind Independence Audit
- **Strict Blindness**: Designed and froze the complete hidden verifier (`tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests/`) and an independent exact Bayesian reference solver strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`, without inspecting `solution/`, `A-REPORT.md`, or `a-controls/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 9 public payload files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte with zero symlinks, hidden files, paper identifiers, authors, URLs, hostnames, usernames, or private paths. Also verified `tests/` is 100% clean of provenance/anonymity leaks.
- **Container & Authenticity**: `environment/Dockerfile` uses the authorized `bmebench-base-neuro-signal:arm64` base image and preserves the default `root` user. The task authentically extends upstream `PCAEmbedder.encode_views` and `GaussianDiffusion.condition` executed across two isolated persistent worker processes (`worker.py source` and `worker.py target`) with frozen `engine.reverse` diffusion decoding.
- **Contract Consistency**: `CONTRACT.md` is unambiguous and mathematically self-consistent across all coordinates, coupled dual-clock HSMM transition/renewal rules, irregular-gap AR(1) + shared rank-4 artifact observation physics, hard invariants, perturbation susceptibility checks, and 6 quantitative scoring rules.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Implemented in `tests/test.sh`, `tests/run_verifier.py`, and `tests/regimes.py` (**7 verification families, 125 total hidden checks**):

1. **`F01_integrity_and_antibypass` (6 checks)**: Verifies frozen SHA-256 digests for `engine.py` and `worker.py`, frozen prefix bytes up to `# BEGIN SUBMISSION\n` in `model.py` and `gaussian_diffusion.py`, upstream class method exposure, and zero side-channel file writes in `/workspace` or isolated worker `TMPDIR`s.
2. **`F02_interface_determinism_and_code_reuse` (4 checks)**: Tests short-horizon (`P=3`) with dropped entire electrodes at `t=0`, high-noise boundary (`P=5`, `t=950`), interleaved out-of-order `code` evaluation, determinism (`<= 1e-12`), and `code` reuse across distinct `(x, t)` inputs.
3. **`F03_hard_invariants_576_records` (12 regime checks covering all 576 records)**: Enforces shapes, `float64` dtypes, finiteness, subspace span (`<= 1e-7`), zero-sum scalp average reference (`<= 1e-5 uV`), `H >= -1e-10`, `|sum(H) - 1| <= 1e-8`, joint countdown mass conservation (`H[p,i,j] <= H[p+1,i-1,j-1] + 1e-8`), `S` symmetry (`<= 1e-7`), and pairwise block PSD `min_eig(G[p], UPLO='L') >= -1e-7`.
4. **`F04_perturbation_susceptibility` (24 checks, 2 records per regime)**: Reuses `code` and `t` on interior patch perturbations `x± = x ± 0.0001 F v` and verifies exponential-family mean-covariance consistency (`|r[i-1] - L[i-1]v|`, `|r[i] - S[i]v|`, `|r[i+1] - L[i]^T v| <= 0.0002`) plus extra-prediction hard invariants.
5. **`F05_waveform_and_spectral_fidelity` (52 checks)**: Inclusive pooled and per-regime ceilings on `Voltage`, `Detail`, `Noise`, and `Spectrum` across 12 hidden regimes × 48 independent 30-second records (`P=30`).
6. **`F06_uncertainty_and_timing_calibration` (26 checks)**: Inclusive pooled and per-regime ceilings on `Uncertainty` (matrix proper score on adjacent patch pairs) and `Timing` (25-cell Brier score on remaining neural/contact durations).
7. **`F07_memory_and_runtime_budget` (1 check)**: Verifies combined peak RSS across `source` worker + `target` worker + verifier harness is `<= 3072 MiB` (`3.0 GiB`).

### 12 Independent Adversarial Hidden Regimes (48 records × 30 s each = 576 records)
- `R01_alpha_beta_coupled_clocks`: Resting alpha/beta basis with strongly coupled dual-clock renewals and positive AR(1) drift.
- `R02_interictal_sharp_spikes`: Sharp epileptiform transients (elevated first-difference energy), lead swaps, and asymmetric delays.
- `R03_heavy_temporal_erasure_ar1`: Heavy burst time-masking (up to 50%), entire dropped electrodes, and strong positive AR(1) (`rho in [0.72, 0.88]`).
- `R04_strong_shared_eog_emg`: High-amplitude shared rank-4 ocular/myogenic artifact with contact-dependent coloring `color[b]`.
- `R05_negative_ar1_odd_even_gaps`: Strong negative AR(1) correlation (`rho in [-0.82, -0.62]`) testing signed `rho^gap` parity across irregular gaps.
- `R06_large_asymmetric_delays`: Large positive and negative inter-view delays (`[-14, +14]` samples) with zero-padding boundaries and amplitude scaling.
- `R07_simultaneous_clock_expiry`: Bimodal durations with frequent simultaneous neural+contact renewals using old opposite labels.
- `R08_bridged_lead_mixing`: Poorly conditioned / partially bridged electrode mixing matrices `mix[b, v]`.
- `R09_high_diffusion_t_source_fusion`: Higher diffusion timestep `t in [640, 658]` emphasizing accurate multi-view source fusion.
- `R10_low_diffusion_t_noise_weight`: Lower diffusion timestep `t in [606, 622]` with short-duration bias and elevated `Noise` sensitivity.
- `R11_anisotropic_burst_suppression`: High-anisotropy burst-suppression / sleep-spindle prior spectra across neural regimes.
- `R12_full_compound_stress`: Compound multi-mechanism stress combining mixed-sign AR(1), electrode drops, strong shared artifacts, large delays, and bimodal coupled renewals.

## 3. Independent Wrong-Control Matrix (`b-controls/run_controls.py`)
All 5 independent wrong controls scored **`0.0`** against the frozen verifier inside `bmebench-b-bme-181-ieeetbme-eegdm-learning-eeg-repres:verify`:

| Control | Description | Pass / Total | Fail | Reward | Key Failing Families / Axes |
| --- | --- | ---: | ---: | ---: | --- |
| `01_nop` | Untouched starter workspace | 8 / 101 | 93 | `0.0` | `F02` (3), `F03` (12), `F05` (52), `F06` (26) |
| `02_standalone_bypass` | Tampered `engine.py` bypass | 4 / 5 | 1 | `0.0` | `F01_integrity_and_antibypass` (1; aborted immediately) |
| `03_decoupled_static` | Exact per-patch AR(1)+Woodbury mixture, no HSMM (`L=0`, static `H`) | 111 / 125 | 14 | `0.0` | `F05` (`spectrum=0.1786 > 0.177`), `F06` (`timing=1.7625 >> 0.119`, 12/12 regimes) |
| `04_strong_competent_white_noise` | Full coupled 400-state HSMM + Woodbury + exact `S,L,H` (24/24 susceptibility pass), classical white-noise `rho=0` | 90 / 125 | 35 | `0.0` | **All 6 pooled metrics** (`F05` 19 fails, `F06` 16 fails): `volt=4.63`, `detail=0.616`, `noise=0.00849`, `spec=0.208`, `unc=4.02`, `tim=0.213` |
| `05_strong_competent_indep_clocks` | Full exact AR(1) + Woodbury + HSMM + exact `S,L,H` (24/24 susceptibility pass), decoupled independent clocks | 118 / 125 | 7 | `0.0` | `F06` (`timing=0.1849 > 0.119`, `-55.4%`; fails 6 individual hidden regimes up to `0.2349 > 0.174`) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom
Executed with native Harbor 0.28.0 (`harbor run -e docker`):
- **Harbor `oracle`**: `reward.txt = 1.0`, `125/125` passed, `0` Harbor exceptions, verifier runtime **`65.323 s`** (`9.19×` margin below `verifier.timeout_sec = 600.0 s`, total job `1m 23s`), peak combined RSS **`1724.75 MiB`** (`1.68 GiB <= 3.0 GiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `8/101` passed (`93` failed), `0` Harbor exceptions, verifier runtime `45.282 s` (total job `1m 4s`).
- **Independent Reference Convergence**: Role B's independent blind reference solver matched Role A's Harbor `oracle` identically to 5 decimal places on all 6 pooled losses and all 12 regime means, confirming exact mathematical uniqueness and zero ambiguity.

| Loss | Independent Ref | Harbor Oracle | Pooled Ceiling | Pooled Headroom | Oracle Max Regime | Regime Ceiling | Max-Regime Headroom |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Voltage** | `2.83478` | `2.83478` | `3.50` | **+19.0%** | `3.36310` | `4.90` | **+31.4%** |
| **Detail** | `0.37866` | `0.37866` | `0.467` | **+18.9%** | `0.44958` | `0.619` | **+27.4%** |
| **Noise** | `0.00520` | `0.00520` | `0.00626` | **+16.9%** | `0.00693` | `0.00842` | **+17.7%** |
| **Spectrum** | `0.14160` | `0.14160` | `0.177` | **+20.0%** | `0.17472` | `0.239` | **+26.9%** |
| **Uncertainty** | `2.85369` | `2.85369` | `3.45` | **+17.3%** | `3.06594` | `3.96` | **+22.6%** |
| **Timing** | `0.09971` | `0.09971` | `0.119` | **+16.2%** | `0.11481` | `0.174` | **+34.0%** |

All 6 pooled continuous SLAs sit squarely in the `16.2%–20.0%` fair headroom sweet spot (`>= 15%`), all 12 per-regime maxima have `>= 17.7%` headroom, all 5 wrong controls fail `0.0`, and temporary Docker verification images have been removed. Status: **`ready_for_c`**.
