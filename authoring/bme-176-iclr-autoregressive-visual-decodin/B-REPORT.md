# Role B Blind Independent Verifier Report — `bme-176-iclr-autoregressive-visual-decodin` (Round 2)

## 1. Strict Blind Pre-Check & Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were inspected before designing or writing the hidden verifier (`tests/test.sh` and `tests/run_verify.py`). `solution/` was NOT read until after the hidden verifier had been independently built, frozen, and executed blind against Harbor `oracle`.

- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, or internal path leaks found in `instruction.md`, `task.toml`, `environment/**`, `environment/instrument.npy` header (`<f4`, `(76049,)`), or `tests/**`.
- **Docker Base & Runtime Hygiene**: `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-thread BLAS/OMP env vars (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), and runs strictly CPU-only (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`) with `allow_internet = false`.
- **Real-BME-Systems Authenticity**: Confirmed authentic biomedical systems task coupling the real upstream `VAREEG` multi-scale autoregressive visual decoder (`models/var_eeg.py`, `models/basic_var.py`, `models/quant.py`, `models/helpers.py`, frozen 76,049-parameter `instrument.npy` calibrated to 8-dimensional DCT contrast fields with 0.0264 perfect-condition RMSE) with a physically grounded 6-run counterphase visual EEG + optical reference + shared 4D electrical interference + within-run neural adaptation + recurring foil + AR(1)/29-mode-nuisance Bayesian inverse problem (`inverse.infer`).
- **Contract Clarity**: `CONTRACT.md` is unambiguous and mathematically self-consistent across all dimensions, acquisition equations, two-deadline isolation, gauge-invariance symmetry, masked render consistency, and pooled/per-regime risk ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/test.sh`, `tests/run_verify.py`)

The verifier executes inside Harbor 0.28.0's main container (`allow_internet = false`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`), stages **only** verified frozen files plus `/workspace/inverse.py` and `/workspace/models/var_eeg.py` into an isolated `mktemp -d` directory (cleaned via `trap cleanup EXIT`), enforces zero input mutation (via zero-copy `blake2b` digests), and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.

### Hidden Test Families (10 Families, 81 Mandatory Checks)

1. **`F0_submission_boundary` (4 checks)**:
   - Exact SHA-256 verification of all 6 frozen files (`calibration.py`, `instrument.npy`, `models/__init__.py`, `models/basic_var.py`, `models/helpers.py`, `models/quant.py`).
   - Exact byte-length (`6448`) and SHA-256 verification of the frozen prefix of `models/var_eeg.py` through `# Extension point. Keep this line and all preceding lines unchanged.`.
   - Isolated module staging and clean instrument hygiene check (`eval`, `prog_si == -1`, disabled/empty attention KV caches).

2. **`F1_render_contract` (7 checks)**:
   - Batches `B in {1, 7, 32, 96}` including zero inputs, standard normal inputs, and large signed conditions up to `|x| = 12.0`.
   - Exact masked teacher-forcing consistency check (`max |out - ref| <= 0.0002`), output bounds (`<= 10.0`, CPU `float32`, finite), input immutability, and post-call model hygiene/parameter immutability.
   - Forward-hook monitoring verifying **every** `model.blocks[i]` runs with full batch size `B`, and wrapper monitoring verifying `get_next_autoregressive_input` or `embed_to_fhat` runs with batch size `B`.
   - Repeatability (`<= 1e-6`).
   - Second evaluation instance with `head.bias += torch.linspace(-15, 15, 17)` meeting the full render contract AND producing `max |Δ| > 0.1` on 8 standard normal conditions (`oracle: 3.8487`).
   - Dedicated quantizer reconstruction-path perturbation probe proving `get_next_autoregressive_input` or `embed_to_fhat` genuinely drives the output (`oracle: 0.2500`).

3. **`F2_interface_symmetry_probes` (9 checks)**:
   - Singleton (`N=1`) paired gauge-invariance check under `l = (+1, -1, -1, +1, -1, +1)` relabeling of `polarity`, `mixing`, `diode`, and `flip` at both `seen=4` and `seen=6` (`<= 1e-5`; `oracle: dP=3.33e-16, dM=6.66e-16`).
   - Repeatability (`<= 1e-6`) and two-deadline isolation (`seen=4` before vs after `seen=6`).
   - One live lead per run (rotating across runs), `rho=0 / depth=0 / decay=0 / isi=20`, `depth=1.0 / decay=0.95 / isi=40 / rho=0.85`, near-zero initial mass (`1e-12`) with unreachable slots across runs (`<= 1e-7`), deterministic `flip in {0, 1}`, and extreme `scatter in {0.02, 0.92}`.

4. **Six Independent Quantitative Biomedical Regimes (`F_regime_R0`–`F_regime_R5`, 54 checks; 8,960 independent groups total)**:
   Every regime freshly synthesizes EEG + optical observations from the exact `CONTRACT.md` Phantom Law with realistic 12-lead posterior-to-anterior visual ERPs, centroparietal P300 attention potentials, spatially correlated AR(1) background noise, 29 physiological nuisance modes (DC/polynomial drift, frontal blinks, alpha/theta/beta rhythms, 50/60 Hz line harmonics, muscle), command-locked shared 4D electrical interference `z`, and marginally consistent `pair_transition` + state-dependent `flip`. Each regime tests strict two-deadline isolation (`seen=4` saved by value before `seen=6` is constructed), ordered chunked rendering (`chunk <= 96`) through the single shared `VAREEG` instance, and all 6 per-regime ceilings:
   - `R0_standard_nominal` (`Standard`, `N=1280`): balanced counterphase visual EEG (`isi=30, rho=0.60, scatter=0.42, depth=0.55, decay=0.65`, 12 live leads).
   - `R1_dropout_leads` (`Dropout`, `N=1280`): severe rotating electrode dropout (`6–8` live leads per run, `isi=28, rho=0.66, scatter=0.40`).
   - `R2_restricted_markov` (`Restricted`, `N=1280`): sparse target transition matrix with exact zeros and unreachable initial slot (`isi=26, rho=0.55, scatter=0.38, depth=0.58, decay=0.70`).
   - `R3_low_scatter_foil` (`Low scatter`, `N=1280`): low scatter (`scatter=0.28 <= 0.33`, `a=0.960`) recurring-foil confusion regime with strong foil persistence/swapping (`isi=34, rho=0.62`).
   - `R4_heavy_adapt_overlap` (`Standard`, `N=1280`): tight short-ISI temporal overlap (`isi=21`), strong neural adaptation (`depth=0.85, decay=0.82`), and strong temporal correlation (`rho=0.82`).
   - `R5_pickup_phase_large` (`Standard`, `N=2560`): large-batch (`N=2560`) severe shared electrical interference (`||mixing|| ~ 2.8–3.1`) and counterphase reversal stress (`isi=32, rho=0.65, scatter=0.40`).

5. **`F9_pooled_and_resources` (7 checks)**:
   - All 6 pooled ceilings (equal-weight arithmetic mean of the 6 regimes after square roots).
   - Peak resident memory budget (`max(VmHWM, ru_maxrss) <= 3072.0 MiB`).

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

| Harbor Run | Reward | Exceptions | Cases Passed | Verifier Runtime | Peak RSS | Timeout Ratio (`600s / t`) |
|---|---:|---:|---:|---:|---:|---:|
| `oracle` | **1.0** | 0 | **81 / 81** | **69.50 s** | **1672.8 MiB** | **8.6x** (`>= 4x` OK) |
| `nop` | **0.0** | 0 | 5 / 34 | 22.64 s | 1279.0 MiB | — |

### Oracle Quantitative Performance & Fair Headroom Table

| Regime (Category, N) | Init Coord (Ceil / Hd) | Final Coord (Ceil / Hd) | Root Brier (Ceil / Hd) | Event Log Loss (Ceil / Hd) | Contrast (Ceil / Hd) | Loc Contrast (Ceil / Hd) |
|---|---:|---:|---:|---:|---:|---:|
| `R0` (Standard, 1280) | 0.5437 (0.701 / **+22.4%**) | 0.3693 (0.497 / **+25.7%**) | 0.3755 (0.498 / **+24.6%**) | 0.2986 (0.410 / **+27.2%**) | 0.2234 (0.314 / **+28.8%**) | 0.2709 (0.358 / **+24.3%**) |
| `R1` (Dropout, 1280) | 0.5950 (0.749 / **+20.6%**) | 0.4140 (0.535 / **+22.6%**) | 0.3979 (0.510 / **+22.0%**) | 0.3421 (0.428 / **+20.1%**) | 0.2507 (0.336 / **+25.4%**) | 0.3073 (0.381 / **+19.3%**) |
| `R2` (Restricted, 1280) | 0.5055 (0.695 / **+27.3%**) | 0.3597 (0.476 / **+24.4%**) | 0.3334 (0.483 / **+31.0%**) | 0.2430 (0.392 / **+38.0%**) | 0.2251 (0.298 / **+24.5%**) | 0.2590 (0.329 / **+21.3%**) |
| `R3` (Low scatter, 1280) | 0.4978 (0.697 / **+28.6%**) | 0.3367 (0.492 / **+31.6%**) | 0.3385 (0.476 / **+28.9%**) | 0.2421 (0.381 / **+36.5%**) | 0.2087 (0.312 / **+33.1%**) | 0.2639 (0.346 / **+23.7%**) |
| `R4` (Standard, 1280) | 0.5193 (0.701 / **+25.9%**) | 0.3516 (0.497 / **+29.3%**) | 0.3813 (0.498 / **+23.4%**) | 0.3090 (0.410 / **+24.6%**) | 0.2174 (0.314 / **+30.8%**) | 0.2837 (0.358 / **+20.8%**) |
| `R5` (Standard, 2560) | 0.5428 (0.701 / **+22.6%**) | 0.3841 (0.497 / **+22.7%**) | 0.3814 (0.498 / **+23.4%**) | 0.3056 (0.410 / **+25.5%**) | 0.2341 (0.314 / **+25.5%**) | 0.2918 (0.358 / **+18.5%**) |
| **Pooled Mean** | **0.5340** (0.690 / **+22.6%**) | **0.3692** (0.485 / **+23.9%**) | **0.3680** (0.478 / **+23.0%**) | **0.2901** (0.389 / **+25.4%**) | **0.2266** (0.308 / **+26.4%**) | **0.2794** (0.349 / **+19.9%**) |

Every continuous SLA across all 6 regimes and pooled achieves `>= 18.5%` headroom, with binding pooled axes centered squarely in the `19.9%–26.4%` sweet spot.

---

## 4. Independent Wrong-Control Discrimination Matrix (`7/7` Failed `0.0`)

All control scripts are kept privately in `authoring/bme-176-iclr-autoregressive-visual-decodin/b-controls/r2_controls/` (zero controls placed inside `tasks/`).

| Control | Description | Reward | Pass / Total | Failed Families | Pooled (Init / Final / Brier / LL / Contrast / Loc) |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (Harbor `nop`) | **0.0** | 5 / 34 | 8 | N/A (`NotImplementedError`) |
| `ctrl2_standalone_bypass` | Oracle `infer` + bypass `render` emitting `calibration.screen` directly | **0.0** | 26 / 40 | 8 | Blocked by `F1_render_contract` & per-regime render hook checks |
| `ctrl3_decoupled_naive` | Valid `render` + decoupled attention/ridge `infer` (no adapt/foil/z/flip) | **0.0** | 39 / 81 | 7 (all 6 regimes + pooled) | `0.990 / 0.926 / 0.744 / 1.128 / 0.545 / 0.567` (fails 6/6 pooled) |
| `ctrl4_round1_winning_strategy` | **Round-1 winning strategy** (exact whitening/nuisance/adapt + 30-state target+foil tracking, ignoring `g[r]` flip & shared `z`) | **0.0** | 38 / 81 | 8 (`F2` gauge + all 6 regimes + pooled) | `1.111 / 1.149 / 0.950 / 2.302 / 0.701 / 0.604` (fails 6/6 pooled) |
| `ctrl5_strong_no_pickup_z` | Full 60-state `(Z,F,g)` exact-physics VI + marginalized diode, omitting cross-sensor `pickup`/`mixing` shared `z` coupling | **0.0** | 39 / 81 | 7 (all 6 regimes + pooled) | `0.981 / 0.861 / 0.775 / 1.464 / 0.513 / 0.476` (fails 6/6 pooled) |
| `ctrl6_strong_unimodal_vi` | **Strong competent baseline**: full `CONTRACT.md` physics (whitening, nuisance, adapt, foil, 60-state HMM, EEG-pickup `z` init, smoothing) via unimodal mean-field VI | **0.0** | 42 / 81 | 7 (all 6 regimes + pooled) | `0.826 / 0.629 / 0.688 / 1.147 / 0.370 / 0.397` (fails 6/6 pooled) |
| `ctrl7_strong_2step_no_foil` | **Strong competent baseline**: 2-step EEG-pickup `z` + 12-state `(Z,g)` HMM + exact adapt/whitening/nuisance + smoothing, omitting recurring foil `f` | **0.0** | 42 / 81 | 7 (all 6 regimes + pooled) | `0.855 / 0.671 / 0.711 / 1.255 / 0.395 / 0.412` (fails 6/6 pooled) |

---

## 5. Verdict

All blind verification, real-BME-systems authenticity, Day-1 anonymity, Harbor 0.28.0 `oracle=1.0` / `nop=0.0` baseline, fair headroom (`>= 18.5%` everywhere, pooled `19.9%–26.4%`), runtime (`69.50s` vs `600s` timeout), peak RSS (`1672.8 MiB <= 3072 MiB`), Docker cleanup, and 7/7 wrong-control discrimination requirements (including Round-1 winning strategy and two strong competent baselines) passed cleanly. Status: **`ready_for_c`**.
