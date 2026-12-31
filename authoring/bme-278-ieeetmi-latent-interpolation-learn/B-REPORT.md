# Role B Independent Blind Verification Report — `bme-278-ieeetmi-latent-interpolation-learn`

**Verdict:** `needs_a_repair`

---

## 1. Blind Pre-Check (Agent-Visible Surface Only)

- **Day-1 Anonymity & Zero Provenance Leaks:** Passed. Scanned `instruction.md`, `task.toml`, and all files under `environment/` (including raw `filters.bin` strings). Zero paper titles, authors, venues, DOIs, URLs, usernames, hostnames, internal paths, or mirror URLs found. All 11 SHA-256 hashes match `PUBLIC-HANDOFF.md`.
- **Docker & Base Image:** Passed. `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64`, keeps default root user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, runs offline on CPU (`gpus = 0`, `cpus = 2`, `memory_mb = 4096`).
- **Real-BME-Systems Authenticity:** Passed. Genuine coupled MRI physics + upstream latent-diffusion cardiac cine slice interpolation codebase (`Volume`, `SpacedSampler`, `Score`, `Codec`, `CineInterpolator`).
- **Contract Clarity:** `environment/CONTRACT.md` has exact mathematical specifications for the k-space forward model, shot motion bounds, outlier interference, frozen diffusion engine, and float64 scoring formulas with no contradictions.

---

## 2. Independent Hidden Verifier Design (`tasks/bme-278-ieeetmi-latent-interpolation-learn/tests/`)

Designed strictly from `CONTRACT.md` before viewing `solution/`:

- **Architecture (`test.sh`, `grade.py`, `worker.py`, `phantom_gen.py`, `_locked_engine/`):**
  - Parent grader holds all hidden exams and its own pristine copy of the frozen diffusion engine (`_locked_engine/{prior.py, sampler.py, filters.bin, models.py, general.py}`).
  - Candidate code runs in an isolated worker subprocess (`cwd=/workspace`, 2 threads, `torch.no_grad()`, read-only NumPy inputs `k`/`shot`, fresh `Volume().eval()` and `CineInterpolator()` per exam) exchanging only plain raw `float32` tensor bytes over dedicated pipe FDs.
  - Parent executes the 4-step deterministic DDIM reverse diffusion engine (`SpacedSampler(BETAS)` + `Score` + `Codec`) on the candidate's `(pair, xt)` outputs at levels 0 and 1, defeating any in-worker monkey-patching or engine bypass.
- **85 Total Hidden Checks across 15 Families:**
  1. `integrity` (4 checks): SHA-256 of frozen files (`prior.py`, `sampler.py`, `filters.bin`, `smoke.py`, `CONTRACT.md`, `LICENSE`), AST normalization outside `Volume.recover` (`models.py`) and `CineInterpolator.forward` (`general.py`), and ban on binary extensions / shadowed engine packages.
  2. `interface_and_invariants` (3 checks): strict tensor type/dtype/device/shape/finite/range/read-only/exact-anchor-preservation across all 24 exams; reverse-order isolated fresh-worker determinism & zero cross-exam leakage (`max_abs_diff <= 1e-6`); combined RSS `<= 3072 MiB` and wall-clock `<= 570 s`.
  3. **12 Hidden Clinical/Physical Regimes × 2 Independent Exams = 24 Exams (72 regime-metric checks):**
     - `R01_nominal_normal`: balanced normal biventricular anatomy, `sigma=0.022`, `p_out=0.008`, `d0<=2.4`, `amp<=0.32`, `I_lv=0.58`, `I_rv=0.52`, `shade=0.08`.
     - `R02_high_noise`: elevated receiver noise `sigma=0.043` (near `0.045` cap), `I_lv=0.57`, `I_rv=0.51`.
     - `R03_heavy_interference`: `p_out=0.0185` (`<0.02`), `sigma_out=0.58` (`<=0.60`), `sigma=0.029`.
     - `R04_extreme_static_motion`: large static shot offsets `|d0| in [3.0, 4.45]` px + cyclic `<=0.45` px.
     - `R05_strong_cyclic_motion`: strong sinusoidal cardiac-phase shot motion `|A| in [0.46, 0.59]` px + offsets `<=3.2` px.
     - `R06_strong_curvature_taper`: steep apical-basal taper (`3.6`), strong nonlinear centerline curvature (`curv=1.55`), twist (`0.62`).
     - `R07_hypertrophic_thick_wall`: asymmetric thick myocardium (`wall=5.6`, `wall_asym=0.28`), prominent papillary muscles, `I_lv=0.63`, `I_rv=0.55`.
     - `R08_dilated_thin_wall`: dilated LV (`r_endo=11.4`), thin wall (`2.9`), hypokinetic (`ef_rad=0.14`), lower-half contract blood intensity (`I_lv=0.49`, `I_rv=0.47`), `shade=0.12`.
     - `R09_hyperdynamic_high_ef`: vigorous contraction (`ef_rad=0.44`, `sys_skew=0.34`, `twist_t=0.36`, `cardiac_shift=1.35`).
     - `R10_prominent_rv_eccentric`: enlarged eccentric RV (`rv_size=1.20`), off-center shift, `I_lv=0.57`, `I_rv=0.56`.
     - `R11_strong_shading_low_contrast`: strong B1 shading (`shade=0.16`, `gz=0.09`), richer background anatomy, lower-half contract blood intensity (`I_lv=0.485`, `I_rv=0.465`), `sigma=0.032`.
     - `R12_combined_adversarial`: simultaneous `sigma=0.039`, `p_out=0.017`, `sigma_out=0.55`, `|d0|<=4.25`, `|A|<=0.56`, `curv=1.35`, `ef_rad=0.35`.
  4. `pooled_sla` (6 checks): exact pooled arithmetic means over the 12 regimes vs `CONTRACT.md` pooled caps.

All 12 regimes strictly obey every `CONTRACT.md` bound (`sigma in [0.022, 0.043]`, `|d0| <= 4.45`, `|A| <= 0.59`, `p_out <= 0.0185`, `sigma_out <= 0.58`, blood `0.465–0.63`, myocardium `~0.20`, background `0.05–0.12`, 4× supersampled + `0.68–0.70` px partial-volume PSF).

---

## 3. Native Harbor 0.28.0 Baseline & Wrong-Control Matrix

### A. Native Harbor 0.28.0 Runs
- **`harbor run -a nop`**: `reward = 0.0`, `0` exceptions, `5/85` pass (`80/85` fail), runtime `27 s` (`9.6 s` verify).
- **`harbor run -a oracle`**: **`reward = 0.0`**, `0` exceptions, `71/85` pass (**`14/85` fail**), runtime `54 s` (`38.2 s` verify, peak RSS `1501 MiB`).

### B. Full Quantitative Comparison: Oracle vs Wrong Controls vs Engine-Inversion Ceiling

| Candidate / Ablation | Anchor (`0.01125`) | Missing (`0.02135`) | Edge (`0.0164`) | Cine (`0.0169`) | Blood (`0.0683`) | Area (`17.6`) | Regime Fails | Checks Pass | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` (Harbor `nop`) | — | — | — | — | — | — | 12/12 | 5/85 | **0.0** |
| `ctrl2_bypass` (AST tamper of `upsample`) | — | — | — | — | — | — | 12/12 (integrity fail) | 4/85 | **0.0** |
| `ctrl2b_monkeypatch` (runtime patch of `Score`/`SpacedSampler`) | `0.0576` | `0.0472` | `0.0351` | `0.0425` | `0.1348` | `63.65` | 12/12 | 7/85 | **0.0** |
| `ctrl3_naive` (repeat-avg IFFT + raw prior) | `0.0576` | `0.0438` | `0.0341` | `0.0419` | `0.1252` | `52.10` | 12/12 | 7/85 | **0.0** |
| `ctrl4_strong` (static shot + outlier screen + 3D Wiener + Demons + raw prior) | `0.0269` | `0.0273` | `0.0152` | `0.0213` | `0.0846` | `41.45` | 12/12 | 30/85 | **0.0** |
| **Role A `oracle` (Harbor `oracle`, as shipped)** | **`0.00867` (+23.0%)** | **`0.01757` (+17.7%)** | **`0.01149` (+29.9%)** | **`0.01087` (+35.7%)** | **`0.06962` (-1.9% FAIL)** | **`47.90` (-172.1% FAIL)** | **9/12** | **71/85** | **0.0** |
| Ablation A: `oracle_acq` + Linear blend + 4-step FixedPoint engine inversion | `0.00867` | `0.02067` | `0.01523` | `0.01292` | `0.07187` | `37.18` | 12/12 | — | **0.0** |
| Ablation B: `oracle_acq` + Pairwise Demons + 4-step FixedPoint engine inversion | `0.00867` | `0.01278` (+40.2%) | `0.01098` (+33.1%) | `0.01076` (+36.4%) | `0.04306` (+36.9%) | `18.18` (-3.3%) | 2/12 (`R08, R11`) | — | **0.0** |
| **Ablation C: `oracle_acq` + Role A landmark warp + 5-step FixedPoint (only lines 55–56 replaced)** | **`0.00867` (+23.0%)** | **`0.00878` (+58.9%)** | **`0.00896` (+45.4%)** | **`0.01031` (+39.0%)** | **`0.02603` (+61.9%)** | **`7.50` (+57.4%)** | **0/12** | **85/85** | **1.0** |
| **Ablation D (Strong Generic Baseline): `oracle_acq` + 10-line OpenCV Farneback(`x255`) + 5-step FixedPoint** | **`0.00867` (+23.0%)** | **`0.00788` (+63.1%)** | **`0.00848` (+48.3%)** | **`0.00990` (+41.4%)** | **`0.02417` (+64.6%)** | **`6.17` (+65.0%)** | **0/12** | **85/85** | **1.0** |

### C. Role A Oracle Per-Regime Breakdown (Shipped vs Fixed-Point Ablation C)

| Regime | Shipped Oracle Area (cap `20.5`) | Shipped Oracle Blood (cap `0.075`) | Shipped Oracle Missing (cap `0.0235`) | Ablation C Area (FixedPoint) | Ablation C Blood | Ablation C Missing |
|---|---:|---:|---:|---:|---:|---:|
| `R01_nominal_normal` | **27.07 FAIL** | 0.0596 | 0.0161 | 5.30 PASS | 0.0218 | 0.0068 |
| `R02_high_noise` | **46.11 FAIL** | 0.0686 | 0.0185 | 8.32 PASS | 0.0274 | 0.0096 |
| `R03_heavy_interference` | **30.84 FAIL** | 0.0615 | 0.0169 | 5.89 PASS | 0.0230 | 0.0079 |
| `R04_extreme_static_motion` | **20.81 FAIL** | 0.0548 | 0.0156 | 3.36 PASS | 0.0207 | 0.0077 |
| `R05_strong_cyclic_motion` | **24.98 FAIL** | 0.0584 | 0.0161 | 4.36 PASS | 0.0236 | 0.0079 |
| `R06_strong_curvature_taper` | **22.82 FAIL** | 0.0663 | 0.0203 | 11.26 PASS | 0.0339 | 0.0114 |
| `R07_hypertrophic_thick_wall` | 14.54 PASS | 0.0537 | 0.0163 | 5.17 PASS | 0.0284 | 0.0099 |
| `R08_dilated_thin_wall` | **195.83 FAIL** | **0.1285 FAIL** | **0.0240 FAIL** | 14.73 PASS | 0.0285 | 0.0089 |
| `R09_hyperdynamic_high_ef` | 17.57 PASS | 0.0538 | 0.0159 | 4.64 PASS | 0.0234 | 0.0081 |
| `R10_prominent_rv_eccentric` | 15.56 PASS | 0.0574 | 0.0170 | 5.75 PASS | 0.0260 | 0.0089 |
| `R11_strong_shading_low_contrast` | **126.85 FAIL** | **0.1112 FAIL** | 0.0188 | 14.33 PASS | 0.0297 | 0.0087 |
| `R12_combined_adversarial` | **31.72 FAIL** | 0.0616 | 0.0174 | 6.86 PASS | 0.0259 | 0.0095 |

---

## 4. Root-Cause Defects Requiring Role A Repair

Note first that **`solution/acquisition.py` is rock-solid**: it passed all 12/12 blind regimes cleanly with `+23.0%` pooled headroom (`0.00867 / 0.01125`) and needs no structural overhaul. The defects are strictly in `solution/conditioning.py` and the `CONTRACT.md` interpolation cap calibration:

### Defect 1 (`ORACLE_HARDCODED_INTENSITY_OVERFIT`): Brittle hardcoded intensity subtraction in `solution/conditioning.py`
- **Location:** `tasks/bme-278-ieeetmi-latent-interpolation-learn/solution/conditioning.py` lines 55–56:
  ```python
  pair -= .062*np.exp(-((pair-.37)/.13)**2)
  pair -= .017*np.clip((pair-.45)*10,0,1)
  ```
- **Reproducible Counterexample:** `CONTRACT.md` explicitly states: *"Blood is bright (typically 0.45–0.7), myocardium intermediate (around 0.2) and background darker. Expect partial volume, intensity shading..."*.
  - On flat interior intensities, the frozen `Score` model (`filters.bin`) has near-zero bias (`0.40 -> 0.3962`, `0.50 -> 0.4998`, `0.60 -> 0.6026`); its `+25 mm²` bright-blood area inflation occurs only at blood–myocardium boundaries.
  - Subtracting `0.062*exp(-((pair-0.37)/0.13)^2) + 0.017*clip((pair-0.45)*10, 0, 1)` reduces EVERY interior blood pixel in `[0.45, 0.52]` by `0.040–0.052`, pushing it **below `0.44`** (the upper saturation point of `B(I) = clip((I-0.31)/0.13, 0, 1)`).
  - Even on clean ground-truth anchors (`Q[::4]`), this single hack blows up `R08` (`I_lv=0.49, I_rv=0.47, shade=0.12`) to `D_mean = -0.0408, area = 211.76 mm²`, `R11` (`I_lv=0.485, I_rv=0.465, shade=0.16`) to `area = 88.58 mm²`, `R02` (`I_lv=0.57, I_rv=0.51, shade=0.08`) to `area = 35.61 mm²`, and `R01` (`I_lv=0.58, I_rv=0.52, shade=0.08`) to `area = 21.28 mm²`.
  - Additionally, line 9 (`im > .365`) is a fixed threshold that can fail if low-contrast shaded blood dips near `0.365`; adaptive/non-thresholded warping or Otsu/percentile landmarking is safer.
- **Proof of Fix:** Replacing ONLY lines 55–56 in `solution/conditioning.py` with 5-step fixed-point pre-compensation of the frozen engine (`u <- clip(u + 0.85*(target - Engine(u, u, 0)), 0, 1)`) immediately drops oracle Regional Area from `47.90` to `7.50 mm²`, Blood from `0.0696` to `0.0260`, Missing from `0.01757` to `0.00878`, and passes all 12/12 blind regimes (`85/85` checks).

### Defect 2 (`INTERPOLATION_CAPS_TOO_LOOSE_VS_ENGINE_INVERSION`): `CONTRACT.md` interpolation caps allow a 10-line generic pairwise optical flow + engine-inversion baseline to pass with +41% to +65% headroom
- Because `prior.py` (`Score`: `clean = codec.encode(pair.mean(1)) + m(...)`) and `sampler.py` (`SpacedSampler`, 4 deterministic DDIM steps) are agent-visible and lightweight on CPU, any competent agent can invert the frozen diffusion engine in 4–5 fixed-point iterations (`~1.5 s`/exam).
- Once engine bias is inverted, **a 10-line generic OpenCV Farneback pairwise optical-flow baseline (`Farneback(x255) + 5-step FixedPoint`)** — using ZERO cardiac landmarks, ZERO multi-slice curved `z`-trajectory, and ZERO temporal cine modeling — beats Role A's shipped `conditioning.py` by 2×–8× on every interpolation metric and clears ALL 12 regimes with **`+41.4%` to `+65.0%` headroom**:
  - `missing`: `0.00788` vs cap `0.02135` (`+63.1%`)
  - `edge`: `0.00848` vs cap `0.0164` (`+48.3%`)
  - `cine`: `0.00990` vs cap `0.0169` (`+41.4%`)
  - `blood`: `0.02417` vs cap `0.0683` (`+64.6%`)
  - `area`: `6.17` vs cap `17.6` (`+65.0%`)
- **Actionable Recommendation for Role A (single-pass resolution):**
  1. Upgrade `solution/conditioning.py` to remove the hardcoded intensity-subtraction hack (lines 55–56) and use principled frozen-engine inversion/steering (e.g., fixed-point or gradient-based compensation of `Score`/`SpacedSampler` using both `pair` and `xt`) coupled with genuine multi-slice 3D+t nonrigid/curved-trajectory interpolation across all `N` intervals and 8 cardiac frames (not just 2-circle rigid landmark warping).
  2. Re-calibrate the `CONTRACT.md` interpolation caps (`Missing`, `Edge`, `Cine`, `Blood`, `Regional area`) against the repaired engine-inverting oracle vs a strong pairwise-only optical-flow + fixed-point baseline (targeting the `15%–24%` oracle headroom sweet spot on the binding axes, while keeping `Anchor` at `0.01125 / 0.0145`, which is already well-calibrated at `+23.0%` headroom). Note: if you want the frozen diffusion prior to remain genuinely non-trivial to invert/bypass via `pair`, or if you want multi-slice 3D+t curved-trajectory interpolation to be the binding discriminator over pairwise Farneback+FixedPoint, tightening `Missing`/`Edge`/`Blood`/`Area` caps around the multi-slice 3D+t engine-inverting oracle's true ceiling (where pairwise Farneback fails nonlinear curvature/taper/papillary regimes!) will make the benchmark rock-solid.
