# Role B Blind Independent Verifier Report — `bme-176-iclr-autoregressive-visual-decodin`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, calibrated, and froze the entire hidden verifier (`tests/test.sh` and `tests/verify.py`) exclusively from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 13 public file SHA-256 digests against `PUBLIC-HANDOFF.md`; scanned all public text files and `instrument.npy` binary header (`<f4`, shape `(76049,)`, 304,324 bytes) with zero paper title, author, venue, DOI, arXiv, GitHub, local username, hostname, or internal path leaks.
- **Dockerfile & Container Contract**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded BLAS/OMP environment variables, and matches `task.toml` CPU-only resources (`cpus=2`, `memory_mb=4096`, `gpus=0`, `verifier.timeout_sec=600.0`).
- **Real-BME-Systems Authenticity**: Confirmed genuine biomedical EEG-to-visual autoregressive decoding integrating:
  1. Multi-run RSVP EEG inverse problem with overlapping evoked responses (`isi=20..40`, 200 Hz, 1000 ms ERP), stationary AR(1) temporally colored + spatially correlated background noise, 29 shared nuisance modes (DC offsets, polynomial drifts, frontal EOG blinks/saccades, posterior alpha/central beta oscillations, 50/60 Hz line pickup), run-varying lead dropout (`live`) and impedance gain (`gain`), inter-run target neural scatter (`scatter`), and non-stationary Markov slot transitions (`initial`, `transition`);
  2. Multi-scale autoregressive visual rendering through the frozen `VAREEG` transformer (`AdaLNSelfAttn`, `AdaLNBeforeHead`) and `VectorQuantizer2` (`get_next_autoregressive_input` / `embed_to_fhat`).
- **Contract Clarity**: All equations, shapes, dtypes, consistency tolerances (`<= 2e-4`), and binary grading thresholds in `CONTRACT.md` are mathematically consistent and unambiguous.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Files**: `tasks/bme-176-iclr-autoregressive-visual-decodin/tests/test.sh` (`chmod +x`) and `tasks/bme-176-iclr-autoregressive-visual-decodin/tests/verify.py`.
- **Fresh Isolated Staging**: Verifies exact SHA-256 of all six frozen files plus the byte-identical prefix of `models/var_eeg.py` up to `# Extension point. Keep this line and all preceding lines unchanged.`, then stages ONLY the verified frozen files plus `inverse.py` and `models/var_eeg.py` into a temporary directory (cleaned up via `trap cleanup EXIT`).
- **Runtime Anti-Bypass Monitoring**:
  - Registers forward hooks on every `VAREEG.blocks[i]` (`AdaLNSelfAttn`) and wraps `quant.get_next_autoregressive_input` and `quant.embed_to_fhat` to verify genuine backbone execution on every `render` call.
  - Enforces the exact masked `forward` consistency check (`max_abs <= 2e-4`) over **all** rendered entries across all 12 regimes (23,040 conditions, 92,160 scale maps) plus synthetic edge batches.
  - Runs a cloned-model weight-perturbation sensitivity test (`head.bias += linspace(-15, 15, 17)`) verifying output shift (`> 0.1`) while preserving clone consistency (`<= 2e-4`).
  - Checks KV cache clearing (`caching is False`, `cached_k is None`, `cached_v is None`), `eval()` mode, input immutability, and model parameter/buffer immutability.

### Hidden Families (10 Families, 36 Mandatory Checks)
| Family | Cases | Clinical / Physical Stress Tested |
|---|---:|---|
| `rapid_rsvp` | 2 | Ultra-short ISI (`20`, `22` samples = 100–110 ms SOA), heavily overlapping multi-phasic ERPs, cyclic & anti-sticky zero-diagonal transitions |
| `colored_noise` | 2 | Severe AR(1) temporal coloration (`rho=0.88`, `0.91`), strong volume-conduction spatial covariance (`spatial_corr=0.78..0.84`), heterogeneous lead impedance |
| `severe_nuisance` | 2 | High-amplitude 29-mode artifacts (`nuisance_scale=5.0..6.0`: frontal EOG blinks/saccades, slow drifts, alpha/beta oscillations, 50/60 Hz line pickup) |
| `dropout_gain` | 2 | Shifting lead dropout (3–4 dead leads/run), wide impedance gain swings (`0.30..1.90`), attenuated run-0 gain testing cross-run `M[n,j]` conditioning |
| `scatter_markov` | 2 | High target neural variability (`scatter=0.60`, `0.64`) with strong SNR so jitter dominates sensor noise, non-stationary sparse-support transitions, max `isi=40` |
| `combined_stress` | 2 | Simultaneous short ISI (`21`, `25`), high `rho` (`0.82`, `0.85`), strong spatial cov, large nuisance, shifting dropout, uneven gain, elevated scatter, anti-drift & uniform priors |
| `pooled_sla` | 6 | Exact float64 pooled mean over all 12 regimes (after per-regime square roots) for all 6 CONTRACT metrics |
| `integrity_and_antibypass` | 11 | 6 frozen SHA-256 checks, `inverse.py` presence, `var_eeg.py` prefix SHA-256, clean staged import, cloned-model render perturbation sensitivity, final model immutability |
| `boundary_and_stability` | 5 | `N=1` + `rho=0.0` (`0^0=1`) + `isi=20`; negligible `initial=1e-12`; 1 live lead + `scatter=0.92`; `scatter=0.02`; extreme render conditions & batch sizes `B=1, 7, 96` + render determinism |
| `resource_and_determinism` | 2 | `infer` exact repeat determinism (`max_diff <= 1e-6`), peak RSS memory `< 3072 MiB` |

## 3. Discrimination Control Matrix (All 5 Independent Wrong Controls Failed `0.0`)
Controls stored privately under `authoring/bme-176-iclr-autoregressive-visual-decodin/b-controls/` and evaluated inside `bmebench-b-bme-176-iclr-autoregressive-visual-decodin:verify` (`--rm --network=none --cpus=2 --memory=4g`, image removed after verification).

| Control | Description | Reward | Pass / Total | Failed Families | Pooled `coord` / `brier` / `logloss` / `contrast` / `loc` / `false` |
|---|---|---:|---:|---|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `11/31` | All 10 families | N/A (raises `NotImplementedError`) |
| `ctrl2_standalone_bypass` | Exact Bayes `infer`, but `VAREEG.render` bypasses backbone via `calibration.screen` | `0.0` | `12/31` | `integrity_and_antibypass`, `boundary_and_stability`, all 6 acquisition families, `pooled_sla` | N/A (blocked by `RenderMonitor`, consistency & perturbation checks) |
| `ctrl3_decoupled_naive` | Valid `VAREEG.render` + decoupled per-flash ridge regression + cosine similarity softmax | `0.0` | `18/36` | All 6 acquisition families + `pooled_sla` | `7.365` / `1.629` / `20.448` / `0.861` / `0.859` / `0.583` |
| `ctrl4_strong_vb_hmm` | **Strong Competent Baseline**: valid `VAREEG.render` + exact AR(1)/spatial whitening + exact Woodbury nuisance + 6-flash deconvolution + exact live/gain/scatter + 20-step Mean-Field VB with exact HMM forward-backward | `0.0` | `21/36` | **All 6 acquisition families (12/12 regimes)** + `pooled_sla` (`brier`, `logloss`, `false`) | `0.637` / **`0.547`** / **`1.821`** / `0.406` / `0.458` / **`0.243`** |
| `ctrl5_strong_ablation_trans_scatter` | Valid `VAREEG.render` + exact $6^6$ Bayes + whitening + Woodbury + deconvolution, ignoring `transition` & `scatter` | `0.0` | `28/36` | 5/6 acquisition families (6/12 regimes) + `pooled_sla` (`brier`, `logloss`) | `0.584` / **`0.478`** / **`1.114`** / `0.364` / `0.439` / `0.187` |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward.txt = 1.0`, `36/36` passed, `0` exceptions, `runtime_sec = 90.983s` (`verifier.timeout_sec = 600.0s` = **6.59×** oracle verify time, exceeding the `>= 4×` requirement), `peak_rss_mib = 847.95 MiB` (`< 3072 MiB`), `antibypass_render_sensitivity` delta `= 4.3992` (`base_consist = 5.36e-7`, `clone_consist = 2.38e-6`, `max_regime_consistency = 3.70e-6 <= 2e-4`).
- **Harbor `nop`**: `reward.txt = 0.0`, `11/31` passed (`20` failed), `0` exceptions, `runtime_sec = 3.145s`, `peak_rss_mib = 709.10 MiB`.

### Oracle vs Strong Competent Baseline (`ctrl4_strong_vb_hmm`) vs CONTRACT Limits
| Metric | Oracle Pooled | Strong VB+HMM Pooled | Pooled Limit | Oracle Pooled Headroom | Oracle Worst Regime | Regime Limit | Oracle Worst Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neural coordinates (`coord`) | `0.5109` | `0.6374` | `0.660` | **+22.6%** | `0.5453` | `0.705` | **+22.7%** |
| Event Brier (`brier`) | `0.3074` | **`0.5469` (FAIL)** | `0.385` | **+20.2%** | `0.3568` | `0.459` | **+22.3%** |
| Event log loss (`logloss`) | `0.6014` | **`1.8211` (FAIL)** | `0.755` | **+20.3%** | `0.6913` | `0.893` | **+22.6%** |
| Contrast (`contrast`) | `0.3197` | `0.4061` | `0.416` | **+23.1%** | `0.3422` | `0.438` | **+21.9%** |
| Localized contrast (`loc`) | `0.3835` | `0.4575` | `0.480` | **+20.1%** | `0.4134` | `0.509` | **+18.8%** |
| False attribution (`false`) | `0.1513` | **`0.2425` (FAIL)** | `0.187` | **+19.1%** | `0.1679` | `0.204` | **+17.7%** |

Every single pooled and per-regime continuous SLA sits cleanly inside the `15%–24%` golden headroom sweet spot (`17.7%–23.1%`), all 5 independent wrong controls fail `0.0`, and native Harbor `oracle=1.0` / `nop=0.0` passed with zero exceptions. Status: **`ready_for_c`**.
