# Role B Blind Independent Verification Report — `bme-311-scienceadvan-myogestic-emg-interfa`

## Verdict: `needs_a_repair`

The task passes all Day-1 anonymity, upstream-authenticity, and Docker/Harbor structural checks, and all four independent wrong controls fail (`reward = 0.0`) on the blind verifier. However, **Role A's `solution/` (`oracle`) fails catastrophically (`reward = 0.0`, `9/27` checks passed, failing all 12 regimes and all 5 pooled ceilings)** on an independent, physically identifiable HD-sEMG verifier built strictly from `CONTRACT.md` (before reading `solution/` or `authoring/`).

Post-freeze root-cause diagnosis and controlled ablation prove this is caused by **hardcoded private-phantom overfitting and bugs in `solution/filters.py` + `solution/features.py`**, together with **undocumented physical assumptions and over-coupled ceilings in `CONTRACT.md`**.

---

## 0. Pre-Check Summary (Passed)

- **Day-1 Anonymity & Provenance**: Zero paper title, author, venue, DOI, arXiv, GitHub URL, username, hostname, shared path, or mirror leaks found in `instruction.md`, `task.toml`, or `environment/**`. All 14 public file SHA-256 digests match `PUBLIC-HANDOFF.md`. Zero symlinks.
- **Dockerfile & Base Image**: Uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Authentic headless HD-sEMG proportional hand controller integrated through real upstream `acquisition.py` (`decode_be_int16`, 38-ch `>i2` at `0.000286 mV/count`), `conditioning.py` (causal stateful 5-harmonic `NotchFilter`), `pipeline.py` (2×16 circular spatial smoother + 360-sample buffer + `Session`), `recipes/features.py`, and `outputs/filters.py` (`GaussianFilter(3, 1.)`).

---

## 1. Independent Blind Hidden Verifier (`tasks/bme-311-scienceadvan-myogestic-emg-interfa/tests/`)

Designed and implemented strictly from `CONTRACT.md` prior to inspecting `solution/` or any private authoring files:

- **Files**: `tests/test.sh`, `tests/run_verifier.py`, `tests/phantom_sim.py` (27 total hidden test cases across 6 verification families).
- **6 Verification Families**:
  1. `integrity_and_antibypass` (4 checks): Exact SHA-256 of all 9 immutable shipped files, exact protected-prefix SHA-256 up to `# Extension point\n` in `recipes/features.py` and `outputs/filters.py`, anti-monkey-patch module/qualname verification, and zero workspace file mutation during evaluation.
  2. `interface_purity_causality` (2 checks): `describe(emg, envelope)` purity/determinism/immutability/length `0..1100`; strict causal prefix invariance (diverging suffix after tick 80 produces `<= 1e-9` difference on prefix), cross-wearer state isolation in a reused Python interpreter, and `Controller` input immutability.
  3. `boundary_stability_and_budget` (2 checks): 300-tick silent + near-rail (`±30000` int16 counts) numerical stability & safety compliance; peak RSS memory `< 3 GiB`.
  4. `actuation_and_servo_invariants` (1 aggregate check across all 48 wearers, ~25,300 live ticks): Exact `[0, 1]` bounds, `sum(u) <= 2.6`, `|Δu| <= 0.20` (tol `1e-9`), and independent `exp(-k²/2)` servo pose reconstruction to `1e-9`.
  5. `pooled_clinical_slas` (5 checks): Exact `CONTRACT.md` pooled RMSE ceilings over all 48 wearers (`hold_error <= 0.0665`, `open_fine <= 0.064`, `closing_error <= 0.115`, `release_error <= 0.091`, `hold_motion <= 0.026`).
  6. `per_regime_adversarial_slas` (13 checks): All 12 regimes (4 independently calibrated wearers each, alternating 50/60 Hz mains, 480–560 ticks per stream, 3 spatially coherent bipolar/monopolar motor pools per digit, up to 3 simultaneous digits with `sum(y) <= 2.53`, physiological ramp speeds `<= 0.105/tick`) checked against `CONTRACT.md` regime maxima plus the `>= 11/12` rule (`hold_motion <= 0.02785`):
     - `r01_baseline_simultaneous`, `r02_fast_transitions_fine`, `r03_shift_static` (`+2.0, -2.0, +1.5, -1.75` rows), `r04_shift_dynamic` (smooth mid-trial slip in `[-2, +2]` rows), `r05_motion_transients` (`0.8–10 Hz`, `1.2–2.5 mV`), `r06_poor_contact` (2–3 electrodes: attenuation + impedance noise/hum), `r07_line_pickup` (50/60 Hz + harmonics + moderate amplitude steps + `±0.04–0.09 Hz` drift), `r08_fatigue_spectral` (downward spectral compression + mild pool/amplitude drift), `r09_electrode_gain_drift` (identifiable independent per-electrode log-normal gain drift `0.55x–1.55x`), `r10_elevated_noise` (`2.0x–2.6x` live noise floor + fine holds), `r11_involuntary_activity` (non-target dorsal/antagonist muscle bursts + brief localized fasciculations), `r12_compound_clinical`.

---

## 2. Wrong-Control & Harbor Baseline Matrix

All 4 independent wrong controls (stored privately in `authoring/.../b-controls/`) and native Harbor 0.28.0 `oracle` and `nop` were executed against the frozen blind verifier (`cpus=2`, `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`):

| Candidate | Reward | Cases Passed | Elapsed (s) | Pooled Hold (`<=0.0665`) | Pooled Open/Fine (`<=0.0640`) | Pooled Closing (`<=0.1150`) | Pooled Release (`<=0.0910`) | Pooled Motion (`<=0.0260`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle` (`solution/`)** | **0.0** | **9 / 27** | **29.42** | **0.21934** | **0.29579** | **0.23175** | **0.22489** | **0.02704** |
| **Harbor `oracle` (Rank-2 ablation)** | **0.0** | **—** | **26.0** | **0.16221** | **0.23941** | **0.19338** | **0.19218** | **0.02643** |
| Harbor `nop` | 0.0 | 11 / 27 | 24.22 | 0.68432 | 0.11457 | 0.45306 | 0.39945 | 0.00000 |
| Control 1: `control1_nop` | 0.0 | 11 / 27 | 29.82 | 0.68432 | 0.11457 | 0.45306 | 0.39945 | 0.00000 |
| Control 2: `control2_standalone_bypass` | 0.0 | 11 / 27 | 29.66 | 0.68432 | 0.11457 | 0.45306 | 0.39945 | 0.00000 |
| Control 3: `control3_decoupled_static` | 0.0 | 9 / 27 | 28.41 | 0.26290 | 0.18224 | 0.28509 | 0.21816 | 0.02213 |
| Control 4: `control4_strong_competent_baseline` | 0.0 | 10 / 27 | 72.50 | 0.11053 | 0.11284 | 0.11380 | 0.10140 | 0.04138 |

### Per-Regime Breakdown: `oracle` (Full) vs `oracle` (Rank-2 Ablation) vs `control4_strong_competent_baseline` vs Ceilings

Regime ceilings: `hold <= 0.0796`, `fine <= 0.0710`, `close <= 0.1330`, `rel <= 0.1040`, `mot <= 0.0299` (`>=11/12 <= 0.02785`).

| Regime | Oracle Full (`hold / fine / close / rel / mot`) | Oracle Rank-2 Ablation (`hold / fine / close / rel / mot`) | Control 4 Strong Baseline (`hold / fine / close / rel / mot`) |
|---|---|---|---|
| `r01_baseline_simultaneous` | `0.1690 / 0.2170 / 0.1768 / 0.1654 / 0.0210` (FAIL) | `0.0517 / 0.0476 / 0.0885 / 0.0993 / 0.0159` (PASS) | `0.0578 / 0.0585 / 0.0832 / 0.0589 / 0.0473` (FAIL mot) |
| `r02_fast_transitions_fine` | `0.1634 / 0.1772 / 0.1677 / 0.1460 / 0.0276` (FAIL) | `0.0493 / 0.0452 / 0.0905 / 0.1042 / 0.0178` (FAIL rel) | `0.0473 / 0.0502 / 0.0871 / 0.0682 / 0.0370` (FAIL mot) |
| `r03_shift_static` | `0.2024 / 0.1888 / 0.1722 / 0.1689 / 0.0278` (FAIL) | `0.0921 / 0.0667 / 0.1102 / 0.0964 / 0.0268` (FAIL hold) | `0.2262 / 0.1774 / 0.1917 / 0.1277 / 0.0373` (FAIL all) |
| `r04_shift_dynamic` | `0.2264 / 0.2083 / 0.1860 / 0.1913 / 0.0262` (FAIL) | `0.1666 / 0.0924 / 0.1385 / 0.1093 / 0.0342` (FAIL all) | `0.1907 / 0.1273 / 0.1546 / 0.1099 / 0.0404` (FAIL all) |
| `r05_motion_transients` | `0.1617 / 0.2028 / 0.1658 / 0.1513 / 0.0228` (FAIL) | `0.0493 / 0.0464 / 0.0864 / 0.0952 / 0.0155` (PASS) | `0.0527 / 0.0539 / 0.0821 / 0.0620 / 0.0398` (FAIL mot) |
| `r06_poor_contact` | `0.3397 / 0.5999 / 0.4220 / 0.3998 / 0.0183` (FAIL) | `0.3375 / 0.6035 / 0.4055 / 0.4117 / 0.0231` (FAIL 4/5) | `0.0712 / 0.1636 / 0.1047 / 0.1303 / 0.0394` (FAIL 3/5) |
| `r07_line_pickup` | `0.1956 / 0.1971 / 0.1762 / 0.1591 / 0.0219` (FAIL) | `0.1762 / 0.2244 / 0.1917 / 0.1919 / 0.0331` (FAIL all)* | `0.0576 / 0.0911 / 0.0751 / 0.0864 / 0.0439` (FAIL 2/5) |
| `r08_fatigue_spectral` | `0.1740 / 0.1688 / 0.1648 / 0.1452 / 0.0303` (FAIL) | `0.0774 / 0.0602 / 0.1314 / 0.0615 / 0.0204` (PASS) | `0.0608 / 0.0552 / 0.0858 / 0.0737 / 0.0473` (FAIL mot) |
| `r09_electrode_gain_drift` | `0.1749 / 0.2073 / 0.1705 / 0.1756 / 0.0233` (FAIL) | `0.1319 / 0.0530 / 0.1020 / 0.1445 / 0.0157` (FAIL 2/5)* | `0.0967 / 0.0654 / 0.1029 / 0.0929 / 0.0424` (FAIL 2/5) |
| `r10_elevated_noise` | `0.1751 / 0.1759 / 0.1640 / 0.1477 / 0.0226` (FAIL) | `0.1122 / 0.1072 / 0.1344 / 0.0933 / 0.0176` (FAIL 3/5) | `0.0454 / 0.0629 / 0.0716 / 0.0804 / 0.0381` (FAIL mot) |
| `r11_involuntary_activity` | `0.2323 / 0.2629 / 0.2283 / 0.2226 / 0.0396` (FAIL) | `0.1343 / 0.1934 / 0.1817 / 0.1787 / 0.0405` (FAIL all) | `0.0644 / 0.0858 / 0.0888 / 0.0956 / 0.0446` (FAIL 2/5) |
| `r12_compound_clinical` | `0.3226 / 0.5392 / 0.3763 / 0.3865 / 0.0349` (FAIL) | `0.2696 / 0.4595 / 0.3284 / 0.3309 / 0.0380` (FAIL all) | `0.1548 / 0.2092 / 0.1517 / 0.1636 / 0.0375` (FAIL all) |

*\*Note: Rank-2 ablation column was measured prior to the `r07`/`r09` refinement; on the refined `r07`/`r09`, `control4_strong_competent_baseline` improved to `hold=0.0576` on `r07` and `hold=0.0967` on `r09`, while full `oracle` still scored `hold=0.1956` on `r07` and `hold=0.1749` on `r09`.*

---

## 3. Exact Defects Requiring Role A Repair (Actionable One-Pass Checklist)

1. **`ORACLE_HARDCODED_RANK2_OVERFIT` (`solution/filters.py:13-17, 46-54`)**:
   - `CONTRACT.md` says *"Several spatially coherent contributions can have different polarities"* without restricting each digit to rank 2.
   - `solution/filters.py` hardcodes `vectors[:, :, -2:]` (exact rank 2 per digit) and assumes 100% of true channel variance is explained by those 2 eigenvectors (`self.fields`).
   - **Reproducible counterexample**: On `r01_baseline_simultaneous` wearer 0 (zero shift, zero faults, 3 pools/digit with 3rd eigenvalue `7–15%` of total), `solution/filters.py` triggers `noisy = diag > 6*expected + 6*self.noise` on **17/32 healthy electrodes**, driving `hold_error` from `0.0517` (at rank-2) to `0.1690` (at rank-3) and causing wrong shift voting (`k = -2` at `t=30` when true shift is `0`).
   - **Fix**: Select per-digit basis rank adaptively from calibration template eigenvalues (e.g., retaining all positive modes above noise floor / covering `>= 97%` variance, or using full covariance templates) rather than hardcoding `-2:`.

2. **`ORACLE_NOISY_POOR_CONTACT_CASCADE` (`solution/filters.py:40-54`)**:
   - Real poor electrode contact exhibits high-impedance broadband/mains noise in addition to signal attenuation (`fresh/phantom.py` only simulated silent `*= 0.02` attenuation).
   - `solution/filters.py` computes `strength`, `vote`, `raw`, and `expected` *before* rejecting noisy channels. When 2–3 electrodes carry realistic impedance noise (`0.14–0.32 mV`), `raw` and `expected` explode globally, triggering `silent` on up to **30/32 healthy electrodes** (`r06_poor_contact`: `hold=0.3397, fine=0.5999`; `r12_compound_clinical`: `hold=0.3226, fine=0.5392`).
   - **Fix**: Pre-screen/downweight extreme-variance outlier channels against calibration per-channel variance bounds (or robust Huber/trimmed covariance) *before* computing `strength`, `vote`, `raw`, and `expected`, and cap simultaneously masked channels so the spatial inverse never becomes degenerate.

3. **`ORACLE_OPEN_LOOP_CLOCK_GAIN_CHEAT` (`solution/filters.py:65`)**:
   - Line 65 hardcodes `gain = 1.035 + .00013 * self.t`, a blind open-loop clock ramp tuned specifically to invert `fresh/phantom.py`'s private `env *= 1 - loss * phase` (`loss ~ 0.08..0.17` over ~500 ticks).
   - This fails on non-decaying streams, long 900–1000 tick streams (`+15%..+16.5%` bias), and physiologically authentic spectral-compression fatigue (`r02_fast_transitions_fine` already failed `release_error = 0.1042 > 0.104` at rank-2 due to this gain inflation).
   - **Fix**: Remove the open-loop `0.00013 * self.t` ramp. Also note `np.diff` in `solution/features.py` has `|H(f)|^2 ∝ f^2`, making it unnecessarily sensitive to fatigue spectral compression; use a flat-passband high-pass/bandpass filter (e.g., 25–420 Hz Butterworth) and/or causal signal-driven adaptation.

4. **`ORACLE_INTEGER_ONLY_SHIFT_AND_UNION_ALIASING` (`solution/filters.py:16-18, 41-43` & `CONTRACT.md:80`)**:
   - `CONTRACT.md` specifies *"circumferential displacement up to two rows in either direction"* without restricting shifts to integers.
   - `solution/filters.py` only tests integer `np.roll` shifts `{-2, -1, 0, +1, +2}` and votes with an unconstrained 8-D union projector `self.match[k] @ q` (which aliases neighboring overlapping digits). On fractional static (`±1.5`, `±1.75` rows) and smooth dynamic slips (`r03`, `r04`), even rank-2 oracle fails (`r03 hold=0.0921 > 0.0796`; `r04 hold=0.1666, fine=0.0924, close=0.1385, rel=0.1093, mot=0.0342`).
   - **Fix**: Evaluate a finer circularly interpolated shift grid (e.g., 0.5-row or 0.25-row steps across `[-2, +2]` via trigonometric/Fourier circular shift of the 16-row ring) and score shifts using nonnegative per-digit template reconstruction rather than unconstrained union projection (or explicitly document integer-row displacement in `CONTRACT.md` if discrete steps are intended — continuous shift support in `solution/` is strongly preferred).

5. **`ORACLE_STATIC_NOISE_FLOOR` (`solution/filters.py:4-8, 39`)**:
   - `solution/filters.py` permanently freezes `self.background` and `self.noise` from calibration and never adapts to elevated live background noise (`CONTRACT.md`: *"Live conditions can change during a movement. Expect ... background noise"*).
   - On `r10_elevated_noise` (`2.0x–2.6x` live noise floor), even rank-2 oracle fails 3/5 metrics (`hold=0.1122`, `fine=0.1072`, `close=0.1344`), while `control4_strong_competent_baseline` (which updates its noise estimate during low-activity ticks) achieves `hold=0.0454, fine=0.0629, close=0.0716`.
   - **Fix**: Update background noise covariance/variance causally online during low-activity/rest ticks (or via residual/minimum-eigenvalue floor tracking).

6. **`ORACLE_INVOLUNTARY_NON_TARGET_FAILURE` (`solution/filters.py:56-63`)**:
   - `fresh/phantom.py` only injected weak `3–9 uV` diffuse Gaussian spasms, whereas realistic involuntary forearm activity (antagonist/dorsal muscle bursts `0.28–0.42 mV` + localized fasciculations) in `r11_involuntary_activity` causes `solution/filters.py` to mask healthy channels and fail all 5 metrics even at rank-2 (`hold=0.1343`, `fine=0.1934`, `close=0.1817`, `rel=0.1787`, `mot=0.0405`).
   - **Fix**: Distinguish multi-channel spatially coherent out-of-subspace involuntary muscle bursts from single-electrode contact faults so healthy electrodes are not masked, and use spatially selective oblique/orthogonal subspace unmixing or residual-gated attenuation without corrupting `self.bad`.

7. **`ORACLE_FINE_CONTROL_DEADZONE_EXPLOIT_AND_CONTRACT_OVERCOUPLING` (`solution/filters.py:74` & `CONTRACT.md:105-121`)**:
   - Line 74 applies a cliff deadzone `goal = np.where(estimate > .115, estimate, estimate * .24)`, exploiting the fact that `fresh/phantom.py` never generates steady targets below `0.36` — directly contradicting `CONTRACT.md`'s `Open and fine control` metric (`w = 8` on `0 < y <= 0.25`).
   - Furthermore, `CONTRACT.md`'s 11 tight ceilings (`0.0665`, `0.0796`, `0.064`, `0.071`, `0.115`, `0.133`, `0.091`, `0.104`, `0.026`, `0.0299`, `11/12 <= 0.02785`) were calibrated strictly to `fresh/phantom.py` (`15.06%–23.90%` margin only with the open-loop clock ramp and deadzone cliff) while omitting key signal/disturbance bounds from `CONTRACT.md`. Role A should remove the deadzone cliff, fix defects 1–6 in `solution/`, and verify that `solution/` achieves `>= 15%` headroom across both Role A's suites AND general `CONTRACT.md`-compliant HD-sEMG regimes (adjusting `CONTRACT.md` clarifications/ceilings only if genuinely needed after fixing the oracle).
