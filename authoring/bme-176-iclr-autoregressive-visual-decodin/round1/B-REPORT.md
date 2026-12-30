# Role B Blind Independent Verification Report (Round 1)

- **Task ID**: `bme-176-iclr-autoregressive-visual-decodin` (Theme `T07_NRE`, Stack `neuro-signal`)
- **Platform**: DGX Spark (`linux/arm64`, Docker + Harbor `0.28.0`, CPU-only, `OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=1`)
- **Verdict**: `ready_for_c` — blind independent verifier passes Native Harbor `oracle = 1.0` (`93/93`, `59.25 s`, `1514.29 MiB` peak RSS, `16.6%–30.6%` pooled oracle headroom across all 6 continuous SLAs) and rejects Native Harbor `nop = 0.0` (`11/85`) plus all **6/6** independent wrong controls (including the generalized Round-0 winning strategy and an ultra-strong attention-initialized 30-state Pair-VB baseline).

---

## 1. Strict Blind Pre-Check & Authenticity Audit

- **Blind Independence**: `tasks/bme-176-iclr-autoregressive-visual-decodin/tests/verify.py` and `tests/test.sh` were designed, calibrated, and frozen strictly from the public files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 13 public files (matching all 13 SHA-256 digests in `PUBLIC-HANDOFF.md`) and `instrument.npy` (128-byte NumPy header + `76,049` float32 parameters) contain zero paper title/author/venue/DOI/arXiv/GitHub URL leaks and zero local usernames/hostnames/internal paths.
- **Dockerfile & Container Contract**: Uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default root user, sets single-threaded BLAS/OpenMP environment variables.
- **Real-BME-Systems Authenticity**: Genuine biomedical RSVP-EEG visual decoding task built directly on the upstream multi-scale autoregressive `VAREEG` transformer (`models/var_eeg.py`, `models/basic_var.py`, `models/quant.py`, `models/helpers.py`). Couples 200 Hz 12-lead scalp volume-conduction AR(1) noise, 29 physiological/environmental nuisance modes, overlapping VEP & P300 attention potentials, display polarity inversion, multi-flash neural adaptation (`depth`, `decay`), lead dropout (`live`), variable gains, dual recurring target+foil latents $(e, f)$, 30-state lumpable `pair_transition` Markov dynamics, two irrevocable release deadlines (`seen = 4` and `seen = 6`), and autoregressive expected-embedding rendering via `VAREEG.render`.
- **Contract Consistency**: `CONTRACT.md` has zero ambiguity, contradiction, or undocumented tie-breaks; all six error metrics, ceilings, lumpability invariants, and render consistency tolerances are unambiguously specified.

---

## 2. Independent Hidden Verifier Architecture (`tests/test.sh` + `tests/verify.py`)

Harbor 0.28.0 mounts `tests/` into `/tests/` inside the `main` container after agent exit and executes `/tests/test.sh`. The verifier performs fresh isolated evaluation with deterministic seeds, enforces single-thread execution, cleans temporary staging directories via `trap cleanup EXIT`, requires no network access, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`).

### 10 Hidden Verification Families (`93` Total Mandatory Cases)

1. **`submission_boundary` (9 cases)**: SHA-256 verification of all 6 frozen files (`calibration.py`, `instrument.npy`, `models/__init__.py`, `models/basic_var.py`, `models/helpers.py`, `models/quant.py`), byte-identical prefix verification of `models/var_eeg.py` through the extension marker (`6448` bytes), presence of `inverse.py`, and clean isolated staging + import from a temporary directory (excluding `/workspace` from `sys.path`).
2. **`render_contract` (8 cases)**: Single evaluation instance tested on `B=1`, `B=8` standard normal, `B=96`, zeros, and extreme signed `±12` inputs; enforces output finiteness, CPU `float32`, shape `[B,4,8,8]`, `|x| <= 10`, input immutability, masked `forward` consistency `<= 0.0002`, post-call eval mode + `prog_si == -1` + disabled/empty KV caches, parameter/buffer immutability, determinism `<= 1e-6`, **anti-bypass monitoring** (PyTorch forward hooks on every `AdaLNSelfAttn` block + method wrappers on `VectorQuantizer2.get_next_autoregressive_input`/`embed_to_fhat`), and a **perturbed `head.bias` (`+linspace(-15, 15, V)`)** second evaluation instance meeting the same consistency contract with `max_abs_delta > 0.1`.
3. **`interface_edge_probes` (14 cases)**: Separate boundary checks (both `seen=4` and `seen=6`, with input-hash immutability and `<= 1e-6` determinism) covering singleton batch (`N=1`), single live lead (`live` has 1 active lead/run), zero temporal correlation & zero adaptation (`rho=0, depth=0, decay=0`), exact-zero and `1e-12` initial probabilities + sparse zero transitions, `scatter=0.02`, and `scatter=0.92, depth=1.0, decay=0.95, isi=40`.
4. **`regime_0_short_isi_adapt` (9 cases, `N=1280`, `isi=20`)**: Boundary minimum 100 ms SOA with severe temporal response overlap, strong neural adaptation (`depth=0.82, decay=0.78`), rapid alternating polarity, `rho=0.68`, `scatter=0.36`, and target-foil swap coupling (`swap_couple`).
5. **`regime_1_heavy_nuis_dropout` (9 cases, `N=1280`, `isi=28`)**: Severe 29-mode nuisance contamination (`scale=3.5`: drift, DC offsets, frontal EOG blinks/saccades, alpha/theta/beta bursts, 50/60 Hz line pickup, EMG), rotating 4-lead dropout on early runs, strong volume conduction (`spatial_len=1.75`), `rho=0.78`, `cyclic_couple`.
6. **`regime_2_vivid_foil_swap` (9 cases, `N=1280`, `isi=32`)**: Low scatter (`0.31`) producing vivid recurring foil alongside target, diffuse marginal `transition` paired with strong target-foil swap `pair_transition`, block polarity inversions, `rho=0.62`, `depth=0.65, decay=0.70`.
7. **`regime_3_high_ar1_asym` (9 cases, `N=1280`, `isi=36`)**: High temporal autocorrelation (`rho=0.88`), heterogeneous posterior-to-anterior & early-to-late lead gains, `scatter=0.37`, `depth=0.50, decay=0.65`, `persist_couple`.
8. **`regime_4_sparse_high_adapt` (9 cases, `N=1280`, `isi=24`)**: Exact-zero and near-zero `initial` probabilities, sparse forbidden transitions in `pair_transition`, high-depth adaptation fatigue (`depth=0.88, decay=0.82`) with sustained same-sign polarity runs, `rho=0.72`.
9. **`regime_5_large_multistress` (9 cases, `N=2560`, `isi=40`)**: Full-scale 2560-group memory & throughput stress test at maximum `T=440` samples combining rotating lead dropout, `nuis_scale=2.0`, `rho=0.76`, `scatter=0.36`, `depth=0.70, decay=0.74`, and `swap_couple`.
10. **`pooled_sla_and_resources` (8 cases)**: Uniformly weighted arithmetic mean across the 6 regimes (after square roots) against all 6 pooled `CONTRACT.md` ceilings, final instrument state hygiene, and peak resident memory `<= 3072 MiB` (`max(VmHWM, ru_maxrss)`).

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

| Run | Reward | Harbor Exceptions | Cases Passed | Verifier Time | Timeout Margin (`600 s`) | Peak RSS (`<= 3072 MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **1.0** | **0** | **93 / 93** | **59.25 s** | **10.1×** (`>= 4×`) | **1514.29 MiB** |
| **Harbor `nop`** | **0.0** | **0** | **11 / 85** | **15.19 s** | — | **1405.98 MiB** |

### Oracle Per-Regime & Pooled Metrics vs `CONTRACT.md` Ceilings

| Metric | R0 (`1280`) | R1 (`1280`) | R2 (`1280`) | R3 (`1280`) | R4 (`1280`) | R5 (`2560`) | **Pooled Oracle** | **Pooled Max** | **Oracle Headroom** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial coordinates | 0.5626 | 0.6164 | 0.5872 | 0.5881 | 0.5654 | 0.6232 | **0.5905** | 0.768 | **23.1%** |
| Final coordinates | 0.4069 | 0.4545 | 0.4192 | 0.4260 | 0.3960 | 0.4434 | **0.4243** | 0.601 | **29.4%** |
| Root Brier | 0.4599 | 0.4556 | 0.4313 | 0.4609 | 0.4223 | 0.4813 | **0.4519** | 0.612 | **26.2%** |
| Event log loss | 0.4180 | 0.4204 | 0.3813 | 0.4258 | 0.3480 | 0.4723 | **0.4110** | 0.592 | **30.6%** |
| Contrast | 0.2597 | 0.2906 | 0.2691 | 0.2797 | 0.2562 | 0.2800 | **0.2726** | 0.367 | **25.7%** |
| Localized contrast | 0.3403 | 0.3529 | 0.3208 | 0.3391 | 0.2958 | 0.3522 | **0.3335** | 0.400 | **16.6%** |

Every pooled continuous SLA achieves **`>= 16.6%` fair oracle headroom** (binding axis `localized_contrast` at `16.6%`, `initial_coordinates` at `23.1%`), and every individual regime is well below all per-regime ceilings (`0.785, 0.615, 0.626, 0.607, 0.379, 0.412`).

---

## 4. Independent Wrong-Control Discrimination Matrix (`6 / 6` Failed `0.0`)

All controls were executed in isolated containers using `bmebench-b-bme-176-iclr-autoregressive-visual-decodin:verify` (subsequently removed) and stored privately under `authoring/bme-176-iclr-autoregressive-visual-decodin/b-controls/`.

| Control | Description | Reward | Pass / Total | Failed Families | Pooled `init / final / brier / ll / cont / loc` |
|---|---|---:|---:|---:|---|
| **`ctrl1_nop`** | Untouched starter stubs (`NotImplementedError`) | **0.0** | 11 / 85 | **9 / 10** | N/A |
| **`ctrl2_standalone_bypass`** | Direct `calibration.screen` render bypass (skips `VAREEG.blocks` & `VectorQuantizer2`) | **0.0** | 37 / 93 | **8 / 10** | Caught by block/quantizer hooks, masked consistency, & perturbed-head check |
| **`ctrl3_decoupled_attention_hmm`** | Valid `render` + decoupled attention-only HMM + GLS (ignores visual-to-slot coupling & foil) | **0.0** | 63 / 93 | **7 / 10** | `0.7438 / 0.6411* / 0.7307* / 1.0721* / 0.3708* / 0.4856*` (**5/6 SLAs fail**) |
| **`ctrl4_round0_target_only_vb`** | **Archived Round-0 winning strategy generalized to Round 1**: full run physics + target-only marginal `transition` VB, ignoring foil `f` & `pair_transition` | **0.0** | 71 / 93 | **7 / 10** | `0.7684* / 0.6007 / 0.6711* / 1.6555* / 0.3700* / 0.4208*` (**5/6 SLAs fail**) |
| **`ctrl5_strong_att_pair_vb`** | **Ultra-strong competent baseline**: full AR(1) + Woodbury nuisance + polarity + adaptation + attention + both `e` & foil `f` + 30-state `pair_transition` + variational uncertainty `tr(J Sigma)`, attention-initialized 1-mode VB | **0.0** | 85 / 93 | **7 / 10** (all 6 regimes + pooled) | `0.6787 / 0.4874 / 0.5802 / 1.1797* / 0.3104 / 0.3743` (fails `ll` in **all 6 regimes** + pooled, and `brier` in R5) |
| **`ctrl6_strong_no_adapt_pair_vb`** | Strong coupled 30-state Pair-VB ignoring neural adaptation (`depth`, `decay`) | **0.0** | 56 / 93 | **7 / 10** | `0.8250* / 0.6660* / 0.7260* / 2.1057* / 0.4093* / 0.5048*` (**6/6 SLAs fail**) |

`*` denotes violation of the `CONTRACT.md` pooled ceiling (`0.768 / 0.601 / 0.612 / 0.592 / 0.367 / 0.400`).

Every wrong control — including the Round-0 winning strategy (`ctrl4_round0_target_only_vb`, failing 5/6 pooled SLAs and 7/10 families) and an ultra-strong full-physics 30-state Pair-VB baseline lacking multi-mode posterior marginalization (`ctrl5_strong_att_pair_vb`, failing all 6 hidden regimes and pooled `event_log_loss` by `2.0×`) — fails `0.0` cleanly while the true coupled Bayesian oracle passes `1.0` (`93/93`) with generous, fair headroom.
