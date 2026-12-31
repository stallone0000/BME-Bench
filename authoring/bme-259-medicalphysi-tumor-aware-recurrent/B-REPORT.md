# Role B Blind Independent Grader & Verification Report

Task ID: `bme-259-medicalphysi-tumor-aware-recurrent` (`T03_MIC`, `imaging-gpu`, CPU-only evaluation per `CONTRACT.md`)

## 1. Pre-Check: Blind Independence, Day-1 Anonymity & BME Authenticity

1. **Strict Blind Workflow**: The hidden verifier (`tasks/bme-259-medicalphysi-tumor-aware-recurrent/tests/verify.py` and `tests/test.sh`) was designed, implemented, and tested against `nop`, four wrong controls, and native Harbor `oracle` **before** reading `tasks/.../solution/` or `authoring/.../A-REPORT.md`. On the initial completely blind run, Harbor `oracle` scored `1.0` (`115/115`) and `nop` scored `0.0`. Two minor realism adjustments (`R11` single-lung bilobed lesion to strictly match `instruction.md`'s "a mass in one lung", and `R08` thick-slice CT blur `sigma_z = 0.78` instead of `1.05` voxels) brought worst-regime oracle headroom above `>= 15%` across all 6 continuous axes.
2. **Day-1 Anonymity & Integrity**:
   - All 9 public files match `PUBLIC-HANDOFF.md` SHA-256 hashes identically.
   - Recursive text + binary (`strings`) scans across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed **zero** paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
   - `environment/Dockerfile` uses `FROM bmebench-base-imaging-gpu:arm64` and keeps the default root user required by Harbor.
3. **Real-BME-Systems Authenticity**: Verified authentic upstream 3D ConvLSTM-UNet recurrent diffeomorphic thoracic CT registration (`backbone.py`, `layers.py`, `networks.py`, `parameters.f32`, 7-squaring `VecInt` scaling-and-squaring, bidirectional `Registration.advance`). The contract is mathematically exact, unambiguous, and self-consistent.

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 copies `tests/` into `/tests/` inside the `main` container after the agent exits and executes `/tests/test.sh` offline (`allow_internet = false`). Temporary directories are cleaned via `trap cleanup EXIT`, CPU threads are capped at 2 (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and `/logs/verifier/results.json` + `/logs/verifier/reward.txt` are always written cleanly even if a candidate crashes.

### Verification Families (14 Families, 115 Total Hidden Checks)

| Family | Scope | Checks |
|---|---|---:|
| `F00_integrity_contract` | Exact SHA-256 immutability of `backbone.py`, `layers.py`, `parameters.f32`; exact 1767-byte prefix of `networks.py` before `def refine`; `networks.py` modified from starter; import check; anti-override verification of `Registration.forward` and `Registration.advance` against independent reference implementation | 7 |
| `F01_interface_and_invariants` | `16^3` smoke-shape compatibility; input & model parameter/buffer immutability; gradients enabled during `refine`; determinism & zero cross-case state leakage (re-evaluating `R01_pair0` after all 24 pairs on the same reused instance); CPU thread cap `<= 2`; peak RSS `<= 3 GiB`; runtime `<= 590 s` | 6 |
| `R01_baseline_contralateral` | Moderate rigid + smooth focal deformation; contralateral solid masses; mild gain/offset | 8 |
| `R02_projected_overlap` | Independent lesions in fixed & moving lungs whose projected extents overlap in common material coordinates | 8 |
| `R03_large_rigid_stretch` | Larger residual rotation (up to 6 deg), translation (up to 1.9 vox), asymmetric stretch (6.5%) & shear (3.5%) | 8 |
| `R04_strong_focal_warp` | Strong smooth focal deformations (3 Gaussian bumps + smooth harmonics) | 8 |
| `R05_juxtavascular_masses` | Masses positioned adjacent to major pulmonary vessels and central airways (`T > 0.25`) | 8 |
| `R06_pleural_masses` | Peripheral/subpleural masses abutting the lung boundary | 8 |
| `R07_gain_spatial_bias` | Strong global gain (18%) + offset (0.045) + 3D multiplicative/additive spatial bias field | 8 |
| `R08_anisotropic_blur_pv` | Anisotropic thick-slice CT blur along Z (`sigma_z = 0.78` vs `0.30`) & partial volume mismatch | 8 |
| `R09_low_dose_noise` | Low-dose CT quantum noise (`sigma = 0.028`, intensity-modulated) | 8 |
| `R10_streak_artifacts` | Directional axial CT beam-hardening/metal streak artifacts | 8 |
| `R11_irregular_hetero_lesion` | Contiguous bilobed irregular spiculated / heterogeneous necrotic mass per patient | 8 |
| `R12_combined_compound` | Compound stress combining stretch, focal warp, bias/gain, slice blur, noise, streaks & overlapping part-solid masses | 8 |
| `F13_pooled_slas` | Equal-weight 12-regime pooled SLAs across all 6 continuous metrics | 6 |
| **Total** | **14 families, 24 freshly generated thoracic CT pairs (12 regimes x 2)** | **115** |

Each of the 24 individual pairs checks valid output `(tuple of 2 finite float32 CPU tensors in [-10, 10])`, exact float32 replay via reference `advance`, `det(J) in [0.15, 3.2]` everywhere in both `pull` and `push`, separate native lesion distortion `<= 0.045` for both fixed and moving lesions, and full-volume binary lung Dice `>= 0.80`. Every regime additionally checks all 6 per-regime SLAs.

## 3. Discrimination Matrix: Wrong Controls vs. Harbor Oracle

All wrong-control implementations are stored privately under `authoring/bme-259-medicalphysi-tumor-aware-recurrent/b-controls/` (never inside `tasks/`).

| Candidate | Pass / Total | Failed Families | Normal (mm) `<=3.12` | Tubular (mm) `<=2.53` | Perilesional (mm) `<=4.75` | Lung `<=0.00335` | Lesion Dist `<=0.0142` | Bending `<=0.0596` | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | **115 / 115** | **0** | **1.951** | **1.771** | **2.520** | **0.00139** | **0.00835** | **0.03266** | **1.0** |
| Control 1: `nop` (Harbor & manual) | 4 / 5 | 1 (`F00`) | — | — | — | — | — | — | **0.0** |
| Control 2: `standalone_bypass` | 15 / 115 | 13 (`R01–R12, F13`) | 12.288 | 12.568 | 12.935 | 0.02653 | 0.25061 | 0.08594 | **0.0** |
| Control 3: `decoupled_static` (SSD SVF) | 28 / 115 | 13 (`R01–R12, F13`) | 5.932 | 5.251 | 6.579 | 0.00605 | 0.63674 | 0.16291 | **0.0** |
| Control 4: `strong_competent_baseline` (Role B tuned LNCC + masked + bending + fixed-lesion rigidity) | 81 / 115 | 12 (`R01, R03–R12, F13`) | 2.256 | 1.733 | 2.891 | 0.00156 | **0.08385** | **0.06100** | **0.0** |
| Cross-check: `a_strong_baseline` (Role A L-BFGS multi-scale + rigid core projection) | 84 / 115 | 12 (`R01, R03–R12, F13`) | 2.506 | 2.197 | 2.649 | 0.00220 | **0.03654** | **0.06212** | **0.0** |

Both genuinely competent strong baselines pass 4 of 6 pooled alignment axes (`normal`, `tubular`, `perilesional`, `lung`) yet fail decisively (`0.0`) across **12 families** and **2 competing pooled axes** (`lesion_dist` and `bending`) because they do not jointly neutralize bidirectional `push`-space moving-lesion distortion and smooth perilesional coupling under the recurrent SVF composition.

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

- **Harbor `oracle`**: `reward.txt = 1.0`, `0` exceptions, verifier runtime `23.323 s` (Harbor job total `39 s`), peak RSS `846.95 MB` (`<= 3072 MB`). Timeout headroom: `600.0 / 23.323 = 25.7x` (`>= 4x`).
- **Harbor `nop`**: `reward.txt = 0.0`, `0` exceptions, verifier runtime `0.003 s` (Harbor job total `16 s`).

### Oracle Headroom Table (Pooled & Worst Individual Regime)

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst Regime | Regime Limit | Worst-Regime Headroom | Binding Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| Normal anatomy (mm) | 1.9506 | 3.12 | **+37.5%** | 2.9916 | 3.70 | **+19.1%** | `R12_combined_compound` |
| Tubular (mm) | 1.7708 | 2.53 | **+30.0%** | 2.6965 | 3.18 | **+15.2%** | `R12_combined_compound` |
| Perilesional (mm) | 2.5195 | 4.75 | **+47.0%** | 3.2433 | 5.95 | **+45.5%** | `R09_low_dose_noise` |
| Lung error | 0.001391 | 0.00335 | **+58.5%** | 0.002208 | 0.00430 | **+48.7%** | `R10_streak_artifacts` |
| Lesion distortion | 0.008352 | 0.0142 | **+41.2%** | 0.012464 | 0.0220 | **+43.3%** | `R02_projected_overlap` |
| Bending | 0.032664 | 0.0596 | **+45.2%** | 0.046148 | 0.0810 | **+43.0%** | `R10_streak_artifacts` |

Every single pooled SLA (`+30.0%` to `+58.5%`) and every single worst-regime SLA (`+15.2%` to `+48.7%`) satisfies the `>= 15%` fair oracle headroom requirement.

## 5. Verdict

`ready_for_c` — All blind independence, anonymity, real-BME authenticity, discrimination (`>= 4` wrong controls + Role A strong baseline all `0.0`), Harbor double-baseline (`oracle = 1.0`, `nop = 0.0`, `0` exceptions), runtime (`23.3 s`), memory (`847 MB`), and headroom (`>= 15%` on all pooled and per-regime continuous SLAs) criteria are satisfied.
