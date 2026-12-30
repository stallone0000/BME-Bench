# Role B Blind Verification Report — `bme-212-ieeetbme-automated-fetal-magnetoca`

## 1. Pre-Check & Authenticity Audit
- **Strict Blindness**: Designed and implemented the complete hidden verifier (`tests/test.sh` and `tests/verify.py`) and initial discrimination controls strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) before ever inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**` — zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, mirror URLs, symlinks, or archives. `COPYING` (GPLv3) and anonymous `NOTICE` preserved intact.
- **Docker Base & User**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64` with default `root` user and thread limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**: Verified genuine two-source fetal/maternal magnetocardiography (fMCG) Biot-Savart magnetic dipole inverse reconstruction rooted in the upstream `fmcg` codebase (`ForwardModel.forward_linear`, `InverseSolver`, `get_whitening_matrix`, `reconstruct.py`), requiring coupled moving-dipole localization, conditional-innovation transient channel rejection, and 3D vectorcardiogram moment recovery generalizing to withheld magnetometer axes.
- **Contract Clarity**: All coordinates, units (`mm`, `nA m²`, `pT`), shapes, box/moment bounds, `K=12` piecewise-constant block transitions, maternal event set `E` (half-to-even rounding, `±4` samples), forward-difference increments `D`, and all 6 pooled + 72 regime ceilings in `CONTRACT.md` are unambiguous and mutually consistent.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)
- `tests/test.sh` (executable Harbor 0.28.0 main-container entrypoint) + `tests/verify.py` (self-contained, deterministic, zero network dependency, temporary directory cleanup via `trap cleanup EXIT`, clean crash/timeout handling, writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- **Total Mandatory Hidden Checks**: **106** checks organized across 16 families:
  1. **`contract_integrity` (9 checks)**: Verifies exact SHA-256 of all 6 fixed source files (`reconstruct.py`, `fmcg/__init__.py`, `fmcg/fitting/__init__.py`, `fmcg/fitting/field_model.py`, `fmcg/signal/__init__.py`, `fmcg/signal/whitening.py`), verifies both editable modules (`inverse_solver.py`, `_inverse_utils.py`) are regular non-symlink files `<= 1 MiB`, verifies exact 1,793-byte prefix of `inverse_solver.py` before `    def solve(` is preserved verbatim, and copies only those 8 package files into a clean isolated `/tmp` working directory (ignoring all extra workspace files).
  2. **`anti_bypass_invariants` (6 checks)**: Verifies isolated import, zero runtime monkey-patching of `ForwardModel.forward_linear`/`InverseSolver.lead`/`InverseSolver.__init__`/`reconstruct`, spy-verified execution through the genuine upstream `ForwardModel.forward_linear` + `InverseSolver.lead` + `recover` path, zero in-place mutation of inputs (`sensors`, `mask`, `noise`, `field`) or stage tensors (`r`, `lead`), A-B-A stateless determinism (`<= 1e-10`), and a boundary edge-case probe with 2 whole-site losses (`C=26`), perturbed/permuted sensors, and channel transients.
  3. **12 Adversarial Physical Regimes × 40 Independent Recordings = 480 Fresh Recordings (84 checks: 12 validity + 72 regime SLA checks)**:
     - `R01_nominal_biaxial`: Baseline 4×4 biaxial fMCG (`C=32`), smooth respiratory + drift motion, multi-band spatially correlated colored background + heteroscedastic sensor noise + single-channel spikes/bursts.
     - `R02_deep_fetal`: Deep fetal dipole (`y_f ∈ [92, 107]` mm) with weak dipole sensitivity.
     - `R03_crossing_rates`: Approaching/crossing fetal and maternal heart rates (`98–124` bpm each).
     - `R04_rapid_motion`: Strong respiratory excursion, fast drift, and abrupt fetal shift (`10 mm` step between blocks).
     - `R05_strong_maternal`: Close, high-moment maternal dipole (`2000–2950 nA m²`, `z_m ∈ [150, 178]` mm) stressing maternal-to-fetal subspace decoupling on event set `E`.
     - `R06_heavy_colored_hum`: Intense low-frequency ambient fields + orthogonal mid-band colored interference + narrowband 50/60 Hz tonal magnetic hum.
     - `R07_severe_transients`: Frequent unflagged single-channel spikes (7) and damped multi-sample bursts (3) per recording.
     - `R08_channel_site_loss`: Whole-site loss + additional dropped channels (`C=28`), expanding withheld unobserved axes `B`.
     - `R09_perturbed_permuted`: Curved abdominal sensor surface + placement jitter + randomly permuted sensor row order.
     - `R10_fast_overlap_sharp`: Fast fetal tachycardia (`160–182` bpm) with overlapping P/T tails and sharp QRS deflections.
     - `R11_boundary_distant`: Distant maternal dipole (`z_m ∈ [198, 234]` mm, `y_m ∈ [115, 146]` mm) and lateral fetal/maternal positions approaching box boundaries.
     - `R12_combined_stress`: Simultaneous channel loss, perturbed/permuted geometry, moving dipoles, strong colored noise + hum, variable crossing/fast rates, and frequent transients.
  4. **`pooled_sla` (6 checks)**: Unrounded float64 `<=` comparison across the 12-regime pooled arithmetic mean on all 6 axes.
  5. **`resource_budget` (1 check)**: Peak RSS memory `<= 3072 MiB` (3 GiB).

---

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)

All 5 private wrong controls (stored under `authoring/bme-212-ieeetbme-automated-fetal-magnetoca/b-controls/`, never inside `tasks/`) were evaluated against the frozen verifier inside Docker (`--cpus=2`, thread caps `=2`):

| Control | Description | Reward | Checks (Pass / Fail / Total) | Pooled Location (mm) | Pooled Fetal Vec | Pooled Maternal Vec | Pooled Missing Field | Pooled Maternal Events | Pooled Fetal Inc |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Ceiling** | `CONTRACT.md` pooled SLA | — | — | `<= 0.879` | `<= 0.0546` | `<= 0.0263` | `<= 0.0470` | `<= 0.0468` | `<= 0.0756` |
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 12 / 2 / 14 | — | — | — | — | — | — |
| `ctrl2_standalone_bypass` | Runtime monkey-patch of `ForwardModel.forward_linear` + dummy zero moments | **0.0** | 27 / 79 / 106 | 27.685 | 1.0000 | 1.0000 | 1.0000 | 0.9761 | 1.0000 |
| `ctrl3_decoupled_static` | Single static dipole pair across all 12 blocks + raw static-W GLS | **0.0** | 28 / 78 / 106 | 4.403 | 0.1963 | 0.0805 | 0.1338 | 0.2278 | 0.3018 |
| `ctrl4_strong_competent_baseline` | Classical full pipeline: per-channel local median MAD despiking + static `W` + multi-start L-BFGS-B per-block VarPro + GLS + 4th-order Butterworth LP45 | **0.0** | 28 / 78 / 106 | 4.013 | 0.3063 | 0.1013 | 0.2447 | 0.2870 | 0.5276 |
| `ctrl5_ultra_strong_multiband_wiener` | Projected Gauss-Newton coupled trajectory + conditional-innovation channel rejection + 4-band noise-calibrated local Wiener on both sources (omits only fetal 3D VCG beat-template posterior) | **0.0** | 64 / 42 / 106 | 0.669 | **0.0640** | 0.0203 | **0.0583** | **0.0609** | **0.1235** |

All 5 wrong controls score `0.0`. Notably, even `ctrl5_ultra_strong_multiband_wiener` (which matches oracle localization and transient rejection!) fails **4 of 6 pooled axes** (`-17.3%` to `-63.3%` headroom) and **38 regime SLA checks across all 12 regimes**, proving that solving BOTH moving/transient-robust localization AND fetal 3D VCG morphology recovery is strictly necessary.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward.txt == 1.0`, **106 / 106 checks passed**, **0 Harbor exceptions**, verifier runtime **`25.754 s`** (40 s total Harbor job time; `verifier.timeout_sec = 600.0 s` provides **`23.3×`** runtime margin `>= 4×`), peak RSS **`586.8 MiB`** (`<= 3072 MiB`).
- **`nop`**: `reward.txt == 0.0`, **12 / 14 checks passed (2 failed)**, **0 Harbor exceptions**, verifier runtime **`0.763 s`** (15 s total Harbor job time).

### Oracle Pooled & Worst-Regime Headroom Table (480 Recordings)

| Axis | Oracle Pooled | Pooled Ceiling | Pooled Headroom | Oracle Worst Regime (Regime) | Regime Ceiling | Worst-Regime Headroom |
|---|---:|---:|---:|---|---:|---:|
| Location (mm) | `0.669201` | `0.8790` | **23.87%** | `0.881040` (`R11_boundary_distant`) | `1.1200` | **21.34%** |
| Fetal vector | `0.040647` | `0.0546` | **25.55%** | `0.049550` (`R02_deep_fetal`) | `0.0635` | **21.97%** |
| Maternal vector | `0.020292` | `0.0263` | **22.85%** | `0.028194` (`R11_boundary_distant`) | `0.0375` | **24.82%** |
| Missing field | `0.033736` | `0.0470` | **28.22%** | `0.040430` (`R02_deep_fetal`) | `0.0550` | **26.49%** |
| Maternal events | `0.035905` | `0.0468` | **23.28%** | `0.041711` (`R02_deep_fetal`) | `0.0549` | **24.02%** |
| Fetal increments | `0.054969` | `0.0756` | **27.29%** | `0.062180` (`R02_deep_fetal`) | `0.0836` | **25.62%** |

All 6 pooled ceilings and all 72 regime ceilings pass with **`21.3%–28.2%` fair oracle headroom** (`>= 15%` everywhere, with binding pooled axes tightly in the `22.9%–25.6%` sweet spot). Temporary verification Docker image `bmebench-b-bme-212-ieeetbme-automated-fetal-magnetoca:verify` was removed and zero stray containers remain.
