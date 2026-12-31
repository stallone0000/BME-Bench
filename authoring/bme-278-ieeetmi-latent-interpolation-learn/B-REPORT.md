# Role B Independent Blind Verification Report — `bme-278-ieeetmi-latent-interpolation-learn` (Round 1)

**Verdict:** `ready_for_c`

---

## 1. Blind Pre-Check (Agent-Visible Surface Only)

- **Day-1 Anonymity & Zero Provenance Leaks:** Passed. Scanned `instruction.md`, `task.toml`, and all files under `environment/` (including raw `filters.bin` strings). Zero paper titles, authors, venues, DOIs, URLs, usernames, hostnames, internal paths, or mirror URLs found. All 11 SHA-256 hashes match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Docker & Base Image:** Passed. `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64`, keeps default root user, pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and runs completely offline on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`).
- **Real-BME-Systems Authenticity:** Passed. Genuine coupled segmented-Cartesian cardiac cine MRI reconstruction + upstream latent-diffusion slice interpolation codebase (`Volume`, `SpacedSampler`, `Score`, `Codec`, `CineInterpolator`).
- **Contract Clarity:** `environment/CONTRACT.md` specifies exact k-space forward physics, shot motion bounds, sparse interference, 16-regime evaluation protocol, bowed long-axis anatomy, frozen diffusion engine semantics, float64 scoring formulas, and execution/resource caps with zero ambiguity or contradiction.

---

## 2. Independent Blind Hidden Verifier (`tasks/bme-278-ieeetmi-latent-interpolation-learn/tests/`)

Designed and frozen independently from `CONTRACT.md` BEFORE viewing `solution/`:

- **Architecture (`test.sh`, `grade.py`, `worker.py`, `phantom_gen.py`, `_locked_engine/`):**
  - Parent grader holds all 32 hidden exams and its own pristine copy of the frozen diffusion engine (`_locked_engine/{prior.py, sampler.py, filters.bin, models.py, general.py}`, SHA-256 verified against `environment/`).
  - Candidate code runs in an isolated worker subprocess (`cwd=/workspace`, 2 CPU threads, `torch.no_grad()`, read-only NumPy inputs `k`/`shot`, non-contiguous strided `xt_1`/`xt_2` views matching `models.py` with in-place mutation detection, fresh `Volume().eval()` and `CineInterpolator()` per exam) exchanging only plain raw `float32` tensor bytes over dedicated pipes.
  - Parent executes the 4-step deterministic DDIM reverse diffusion engine (`SpacedSampler(BETAS)` + `Score` + `Codec`) on the candidate's `(pair, xt)` outputs at levels 0 and 1, completely blocking runtime monkey-patching or engine bypass.
  - Determinism and cross-exam isolation are verified in a brand-new worker (`WORKER_SEED=202` vs `101`, no per-exam RNG reset) replaying two distinct exams `(0, 0)` and `(13, 1)` in reverse order (`max_abs_diff <= 1e-6`).
- **Fresh Blind 16-Regime Workload (`phantom_gen.py`):**
  - Completely fresh Role-B RNG seed base (`519400 + regime_idx * 137 + exam_idx * 29 + {1,2}`) independent of any authoring seeds, with independent bowed centerline parameters across `R13–R16`.
  - **109 Total Hidden Checks across 19 Families:**
    1. `integrity` (4 checks): SHA-256 of frozen files (`prior.py`, `sampler.py`, `filters.bin`, `smoke.py`, `CONTRACT.md`, `LICENSE`), AST normalization outside `Volume.recover` (`models.py`) and `CineInterpolator.forward` (`general.py`), and ban on binary extensions / shadowed engine packages.
    2. `interface_and_invariants` (3 checks): strict tensor type/dtype/device/shape/finite/range/read-only/no-in-place-mutation/exact-anchor-preservation across all 32 exams; reverse-order fresh-worker determinism & zero cross-exam leakage (`max_abs_diff <= 1e-6`); combined peak RSS `<= 3072 MiB` and wall-clock `<= 570 s`.
    3. **16 Hidden Clinical/Physical Regimes × 2 Independent Exams = 32 Exams (96 regime-metric checks):**
       - `R01_nominal_normal`: balanced normal biventricular cine (`sigma=0.022`, `p_out=0.008`, `d0<=2.4`, `amp<=0.32`).
       - `R02_high_noise`: elevated receiver noise near upper contract bound (`sigma=0.043`).
       - `R03_heavy_interference`: dense strong complex interference (`p_out=0.0185`, `sigma_out=0.58`).
       - `R04_extreme_static_motion`: large static shot offsets (`|d0| in [3.0, 4.45]` px).
       - `R05_strong_cyclic_motion`: strong sinusoidal cardiac-phase shot variation (`|A| in [0.46, 0.59]` px).
       - `R06_strong_curvature_taper`: steep apical-basal taper (`3.6`), strong centerline curvature (`1.55`), twist (`0.62`).
       - `R07_hypertrophic_thick_wall`: asymmetric thick myocardium (`wall=5.6`, `wall_asym=0.28`), prominent papillary muscles.
       - `R08_dilated_thin_wall`: dilated LV (`r_endo=11.4`), thin wall (`2.9`), hypokinetic (`ef_rad=0.14`), lower-half blood intensity (`0.49/0.47`).
       - `R09_hyperdynamic_high_ef`: vigorous contraction (`ef_rad=0.44`, `sys_skew=0.34`, `twist_t=0.36`, `cardiac_shift=1.35`).
       - `R10_prominent_rv_eccentric`: enlarged eccentric RV (`rv_size=1.20`), off-center shift.
       - `R11_strong_shading_low_contrast`: strong B1 shading (`shade=0.16`, `gz=0.09`), richer background, lower-half blood intensity (`0.485/0.465`).
       - `R12_combined_adversarial`: simultaneous high noise (`0.039`), heavy interference (`0.017/0.55`), large static + cyclic motion (`4.25/0.56`), curvature & contraction.
       - `R13_bowed_normal`: substantial quadratic long-axis centerline bow (`bow=5.6`, `cx_shift=2.6`).
       - `R14_bowed_cyclic`: substantial bow (`bow=6.0`, `cx_shift=3.0`) + strong cyclic shot motion.
       - `R15_bowed_hypertrophy`: substantial bow (`bow=5.4`, `cx_shift=2.8`) + asymmetric thick wall & papillary muscles.
       - `R16_bowed_hyperdynamic`: substantial bow (`bow=5.9`, `cx_shift=2.5`) + hyperdynamic contraction & twist.
    4. `pooled_sla` (6 checks): exact float64 pooled arithmetic means across the 16 regimes vs `CONTRACT.md` pooled caps.

---

## 3. Native Harbor 0.28.0 Double Baseline & Wrong-Control Discrimination Matrix

### A. Native Harbor 0.28.0 Runs
- **`harbor run -a oracle`**: **`reward = 1.0`**, `0` exceptions, **`109/109` pass**, total job runtime `1m 32s`, verifier runtime **`71.05 s`** (`8.44×` headroom vs `600 s` `verifier.timeout_sec`), combined peak RSS **`1432.94 MiB`** (`<= 3072 MiB`).
- **`harbor run -a nop`**: **`reward = 0.0`**, `0` exceptions, **`5/109` pass** (`104/109` fail), total job runtime `23s`, verifier runtime `5.71 s`.

### B. Wrong-Control & Oracle Comparison Matrix (All 7 Wrong Controls Fail `0.0`)

| Candidate | Anchor (`0.01055`) | Missing (`0.0072`) | Edge (`0.00836`) | Cine (`0.00982`) | Blood (`0.024`) | Area (`5.12`) | Failing Families | Checks Pass | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` (Harbor `nop`) | — | — | — | — | — | — | 18/19 | 5/109 | **0.0** |
| `ctrl2_bypass` (AST tamper of `models.py`) | — | — | — | — | — | — | 19/19 (integrity fail) | 4/109 | **0.0** |
| `ctrl2b_monkeypatch` (runtime patch of `Score`/`SpacedSampler`) | `0.05640` | `0.04750` | `0.03470` | `0.04190` | `0.13300` | `56.01` | 17/19 | 7/109 | **0.0** |
| `ctrl3_naive` (repeat-avg IFFT + raw prior) | `0.05640` | `0.04370` | `0.03360` | `0.04120` | `0.12410` | `43.97` | 17/19 | 7/109 | **0.0** |
| `ctrl4_strong` (static shot + outlier screen + 3D Wiener + Demons + raw prior) | `0.02730` | `0.02790` | `0.01540` | `0.02220` | `0.08550` | `39.80` | 17/19 | 7/109 | **0.0** |
| `ctrl5_round0_winner` (**Archived Round 0 winning strategy**: oracle acq + pairwise Farneback + 5-step FixedPoint) | `0.00842` | **`0.00882` FAIL** | **`0.00882` FAIL** | **`0.00989` FAIL** | **`0.03010` FAIL** | **`6.69` FAIL** | **10/19** (9 regimes + pooled) | 81/109 | **0.0** |
| `ctrl6_pairwise_ablation` (oracle acq + refined flow + temporal SVD + engine steering, `curve=0, time=0`) | `0.00842` | `0.00718` | `0.00729` | `0.00812` | **`0.02766` FAIL** | **`5.82` FAIL** | **5/19** (`R13–R16` + pooled) | 99/109 | **0.0** |
| **Harbor `oracle` (Role A repaired solution)** | **`0.00842` (+20.21%)** | **`0.00580` (+19.46%)** | **`0.00678` (+18.87%)** | **`0.00787` (+19.84%)** | **`0.01912` (+20.33%)** | **`3.99` (+22.05%)** | **0/19** | **109/109** | **1.0** |

### C. Oracle Headroom Summary (Pooled & Worst-Regime)

| Metric | Pooled Oracle | Pooled Cap | Pooled Headroom | Worst-Regime Oracle | Regime Cap | Worst-Regime Headroom | Binding Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| `anchor` | `0.008417` | `0.01055` | **+20.21%** | `0.011948` | `0.0145` | **+17.60%** | `R02_high_noise` |
| `missing` | `0.005799` | `0.0072` | **+19.46%** | `0.006702` | `0.00825` | **+18.76%** | `R02_high_noise` |
| `edge` | `0.006783` | `0.00836` | **+18.87%** | `0.007248` | `0.0089` | **+18.56%** | `R15_bowed_hypertrophy` |
| `cine` | `0.007872` | `0.00982` | **+19.84%** | `0.010374` | `0.0129` | **+19.58%** | `R02_high_noise` |
| `blood` | `0.019120` | `0.024` | **+20.33%** | `0.021884` | `0.0275` | **+20.42%** | `R02_high_noise` |
| `area` (mm²) | `3.990838` | `5.12` | **+22.05%** | `8.260479` | `11.55` | **+28.48%** | `R11_strong_shading_low_contrast` |

### D. Oracle Per-Regime Breakdown (All 16/16 Pass)

| Regime | Anchor (`0.0145`) | Missing (`0.00825`) | Edge (`0.0089`) | Cine (`0.0129`) | Blood (`0.0275`) | Area (`11.55`) |
|---|---:|---:|---:|---:|---:|---:|
| `R01_nominal_normal` | 0.00682 | 0.00518 | 0.00633 | 0.00657 | 0.01712 | 2.78 |
| `R02_high_noise` | 0.01195 | 0.00670 | 0.00716 | 0.01037 | 0.02188 | 5.32 |
| `R03_heavy_interference` | 0.00926 | 0.00601 | 0.00699 | 0.00855 | 0.01922 | 2.86 |
| `R04_extreme_static_motion` | 0.00761 | 0.00543 | 0.00649 | 0.00719 | 0.01744 | 3.09 |
| `R05_strong_cyclic_motion` | 0.00794 | 0.00551 | 0.00656 | 0.00746 | 0.01755 | 2.74 |
| `R06_strong_curvature_taper` | 0.00745 | 0.00594 | 0.00702 | 0.00745 | 0.02053 | 3.95 |
| `R07_hypertrophic_thick_wall` | 0.00819 | 0.00598 | 0.00700 | 0.00776 | 0.01944 | 3.90 |
| `R08_dilated_thin_wall` | 0.00792 | 0.00523 | 0.00636 | 0.00674 | 0.01891 | 4.78 |
| `R09_hyperdynamic_high_ef` | 0.00766 | 0.00575 | 0.00695 | 0.00785 | 0.01839 | 3.53 |
| `R10_prominent_rv_eccentric` | 0.00841 | 0.00605 | 0.00723 | 0.00784 | 0.01959 | 4.24 |
| `R11_strong_shading_low_contrast` | 0.00937 | 0.00564 | 0.00620 | 0.00831 | 0.02122 | 8.26 |
| `R12_combined_adversarial` | 0.01133 | 0.00652 | 0.00714 | 0.01023 | 0.02058 | 3.83 |
| `R13_bowed_normal` | 0.00679 | 0.00530 | 0.00638 | 0.00647 | 0.01734 | 3.16 |
| `R14_bowed_cyclic` | 0.00794 | 0.00556 | 0.00656 | 0.00751 | 0.01785 | 3.34 |
| `R15_bowed_hypertrophy` | 0.00836 | 0.00623 | 0.00725 | 0.00788 | 0.02053 | 4.65 |
| `R16_bowed_hyperdynamic` | 0.00766 | 0.00575 | 0.00689 | 0.00777 | 0.01833 | 3.40 |

---

## 4. Post-Freeze Solution Audit & Hygiene Confirmation

- Audited `solution/{solve.sh, acquisition.py, conditioning.py}` after freezing `tests/` and completing Harbor runs:
  - Both Round 0 defects are completely resolved.
  - `acquisition.py` implements half-plane circular-regression shot synchronization across all 6 moving shots + Hermitian 4-way outlier-robust combination + overlap-add DCT Wiener denoising.
  - `conditioning.py` implements temporal patch-SVD denoising + template-shifted symmetric Farneback/Sobel optical flow + Lagrangian curved-trajectory through-plane acceleration across all 5 anchors with FOV visibility weighting + 3-step linearized steering of the frozen diffusion `Score` model (zero hardcoded intensity hacks).
- Manual verification image `bmebench-b-bme-278-ieeetmi-latent-interpolation-learn:verify` removed; zero orphaned containers; all wrong-control scripts remain privately inside `authoring/bme-278-ieeetmi-latent-interpolation-learn/b-controls/`.
